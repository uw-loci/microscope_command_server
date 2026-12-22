"""System and alignment command handlers.

Handles connection management, configuration, and alignment commands:
CONFIG, RECONFG, DISCONNECT, SHUTDOWN, SIFTAL, SIFTIM
"""

import contextlib
import struct
import socket
import logging

import yaml

from microscope_command_server.server.handlers.utils import read_message_string
from microscope_command_server.server.log_scrubber import scrub_paths

logger = logging.getLogger(__name__)


def handle_disconnect(conn, client, hardware, settings, **kwargs):
    """Handle client disconnect request.

    Returns 'DISCONNECT' sentinel so the caller can break the
    command loop.

    Returns:
        str: 'DISCONNECT' to signal the caller to close the connection.
    """
    addr = kwargs.get(
        "addr", client if isinstance(client, tuple) else getattr(client, "addr", client)
    )
    logger.info("Client %s requested to disconnect", addr)
    return "DISCONNECT"


def handle_shutdown(conn, client, hardware, settings, **kwargs):
    """Handle server shutdown request.

    Sets the shutdown_event so the main server loop exits after
    all clients disconnect.

    Returns 'SHUTDOWN' sentinel so the caller can break the command loop.

    Required kwargs:
        shutdown_event: threading.Event to signal shutdown.

    Returns:
        str: 'SHUTDOWN' to signal the caller to close the connection.
    """
    addr = kwargs.get(
        "addr", client if isinstance(client, tuple) else getattr(client, "addr", client)
    )
    shutdown_event = kwargs.get("shutdown_event")
    logger.warning("Client %s requested server shutdown", addr)
    if shutdown_event is not None:
        shutdown_event.set()
    return "SHUTDOWN"


# The detector whose bit depth the saturation reference holds, so a repeated CONFIG for the
# same camera does not list the camera's properties again.
_saturation_detector = {"id": None}


def _update_saturation(hardware, settings) -> None:
    """Refresh the saturation reference after the configuration changed; never fatal.

    The camera is asked for its bit depth only when the active detector changed or no bit
    depth is on record; otherwise the recorded one is kept and only the configured fractions
    are re-read.
    """
    try:
        from microscope_imageprocessing.saturation import significant_bits

        from microscope_command_server.calibration.camera_checks import (
            update_saturation_reference,
        )

        detector = getattr(hardware, "_active_detector_id", None)
        recorded = significant_bits()
        same_camera = recorded is not None and _saturation_detector["id"] == detector
        update_saturation_reference(
            hardware, settings, logger, known_bits=recorded if same_camera else None
        )
        _saturation_detector["id"] = detector
    except Exception as exc:
        logger.warning("Could not set the saturation reference: %s", exc)


def handle_config(conn, client, hardware, settings, **kwargs):
    """Handle CONFIG command -- connection setup and config loading.

    This is the most complex system command. It:
    1. Reads the config file path from the socket
    2. Validates connection locking (single active client)
    3. Loads and validates the YAML config
    4. Reinitializes hardware components from the new config
    5. Starts session logging
    6. Sends version info back to the client

    Modifies global server state via kwargs:
        server_configured, active_connection_addr, active_connection_config_path

    Required kwargs:
        addr: Client address tuple
        config_manager: ConfigManager instance
        connection_state_lock: Lock protecting connection state
        server_configured: bool (current state, returned modified)
        active_connection_addr: tuple or None (current, returned modified)
        active_connection_config_path: str or None (current, returned modified)
        start_session_logging: callable(config_path)

    Returns:
        dict with updated global state keys:
            server_configured, active_connection_addr, active_connection_config_path
        or None if the command was handled without state changes (e.g., blocked).
    """
    addr = kwargs["addr"]
    config_manager = kwargs["config_manager"]
    connection_state_lock = kwargs["connection_state_lock"]
    kwargs.get("server_configured", False)
    current_active_addr = kwargs.get("active_connection_addr")
    current_active_config_path = kwargs.get("active_connection_config_path")
    start_session_logging = kwargs.get("start_session_logging")

    logger.info("Client %s sent CONFIG command", addr)

    try:
        # Read config file path: 4 bytes length + path string
        path_length_bytes = conn.recv(4)
        if not path_length_bytes:
            logger.error("CONFIG: No path length received")
            conn.sendall(b"CFG_FAIL")
            return None

        path_length = struct.unpack("!I", path_length_bytes)[0]
        logger.debug("CONFIG: Expecting config path of %d bytes", path_length)

        config_path_bytes = conn.recv(path_length)
        config_path = config_path_bytes.decode("utf-8")
        logger.info("CONFIG: Received config path: %s", config_path)

        # Check connection locking
        with connection_state_lock:
            if current_active_addr is not None and current_active_addr != addr:
                # Another connection exists - check if same IP (likely reconnect)
                # addr is (ip, port) tuple - compare IP only
                active_ip = current_active_addr[0]
                new_ip = addr[0]

                if active_ip == new_ip:
                    # Same IP reconnecting - usually the previous connection
                    # crashed and we should let the new one take over.
                    # CRITICAL EXCEPTION: if the previous addr is currently
                    # running an acquisition workflow, taking over kills it
                    # mid-flight. This was observed 2026-04-25 on PPM:
                    # during a multi-annotation existing-image workflow, a
                    # transient status-query timeout on the Java side caused
                    # MicroscopeSocketClient to auto-reconnect. The reconnect
                    # opened a new socket and re-sent CONFIG. Without this
                    # guard the takeover closed the still-acquiring primary
                    # socket, aborted the workflow with WinError 10053, and
                    # drained 5 pending writes. The Java side then surfaced
                    # this as "Read timed out" -> "Acquisition failed".
                    #
                    # Reject the new CONFIG (CFG_BLCK) when an acquisition
                    # is active for the existing addr -- the original
                    # connection keeps running, the spurious reconnect dies
                    # cleanly. The Java client will see a CFG_BLCK response
                    # rather than a hijacked socket; future change should
                    # have it not auto-reconnect during acquisitions, but
                    # this server-side guard is the load-bearing fix.
                    # Check ALL connections from the same IP for an active
                    # acquisition, not just `current_active_addr`. The Java
                    # client uses two sockets (primary + auxiliary). Whichever
                    # sent CONFIG most recently becomes `current_active_addr`,
                    # but the acquisition may be running on the OTHER socket.
                    # Observed on PPM 2026-04-26: aux socket sent CONFIG after
                    # primary started ACQUIRE; a later primary reconnect
                    # checked aux's state (IDLE), missed the live acquisition
                    # on the primary, and the takeover killed it mid-tile.
                    acquisition_states = kwargs.get("acquisition_states", {})
                    AcquisitionState = kwargs.get("AcquisitionState")
                    acquiring_addr = None
                    active_state = None
                    if AcquisitionState is not None:
                        running_states = (
                            AcquisitionState.RUNNING,
                            AcquisitionState.CANCELLING,
                        )
                        for other_addr, other_state in list(acquisition_states.items()):
                            if other_addr[0] != new_ip:
                                continue
                            if other_addr == addr:
                                continue
                            if other_state in running_states:
                                acquiring_addr = other_addr
                                active_state = other_state
                                break
                    if acquiring_addr is not None:
                        logger.warning(
                            "CONFIG: Refusing same-IP takeover from %s -- "
                            "connection %s is actively running acquisition "
                            "(state=%s). New connection %s will be rejected "
                            "to protect the in-flight workflow.",
                            current_active_addr,
                            acquiring_addr,
                            active_state,
                            addr,
                        )
                        error_msg = (
                            f"BLOCKED: Active acquisition on {acquiring_addr}; "
                            f"refusing to take over."
                        ).encode("utf-8")
                        error_length = struct.pack("!I", len(error_msg))
                        conn.sendall(b"CFG_BLCK" + error_length + error_msg)
                        return None

                    logger.warning(
                        "CONFIG: Same IP reconnecting - taking over from %s", current_active_addr
                    )
                    logger.warning("CONFIG: Previous connection may have been improperly closed")
                    # Stop any orphaned sequence acquisition left running by
                    # the dead client. Without this the camera can stay
                    # streaming into MM's circular buffer and eventually
                    # hard-lock the Hamamatsu sCMOS driver + MicroManager
                    # itself (observed on OWS3 2026-04-09).
                    #
                    # MM core is not safe for concurrent sequence-state
                    # mutations. If the dying client's STOPSEQ handler is
                    # mid-call when we get here, calling stop_sequence_acquisition
                    # again deadlocks the dispatch thread (witnessed
                    # 2026-05-02 OWS3 -- after the deadlock the server
                    # accepted new connections but never read CONFIG bytes
                    # off them, hanging every subsequent client). Try to
                    # acquire ``sequence_op_lock`` non-blockingly with a
                    # short timeout; if we can't, the in-flight STOPSEQ
                    # will finish on its own and there's nothing to clean
                    # up here.
                    sequence_op_lock = kwargs.get("sequence_op_lock")
                    acquired = False
                    if sequence_op_lock is not None:
                        acquired = sequence_op_lock.acquire(timeout=2.0)
                        if not acquired:
                            logger.warning(
                                "CONFIG: Skipping orphaned-stop -- another sequence op is in "
                                "progress (likely the dying client's STOPSEQ); it will complete "
                                "on its own."
                            )
                    try:
                        if sequence_op_lock is None or acquired:
                            try:
                                if hardware.core.is_sequence_running():
                                    logger.warning(
                                        "CONFIG: Stopping orphaned sequence acquisition from dead client"
                                    )
                                    hardware.core.stop_sequence_acquisition()
                            except Exception as stop_err:
                                logger.error(
                                    "CONFIG: Failed to stop orphaned sequence acquisition: %s",
                                    stop_err,
                                )
                    finally:
                        if acquired:
                            sequence_op_lock.release()
                    # Clear the old addr (will be set to new addr below).
                    # KEEP current_active_config_path so the downstream
                    # path_changed check can skip rebuilding hardware when
                    # the reconnecting client is using the same config.
                    # Rebuilding during live acquisition hangs on
                    # _detect_camera_name() core calls (see OWS3 incident
                    # 2026-04-09).
                    current_active_addr = None
                else:
                    # Different IP - reject this CONFIG
                    logger.warning(
                        "CONFIG: Rejected - connection %s already active", current_active_addr
                    )
                    error_msg = f"BLOCKED: Active connection from {current_active_addr}".encode(
                        "utf-8"
                    )
                    error_length = struct.pack("!I", len(error_msg))
                    conn.sendall(b"CFG_BLCK" + error_length + error_msg)
                    return None

        # Load the config file as written. Its per_detector values are merged in below,
        # once the active camera is known (one config serves every camera of a scope).
        new_settings = config_manager.load_config_file(config_path, apply_detector_values=False)

        # Validate essential config sections exist
        # Note: id_detector specs come from resources file, not main config
        # Main config has hardware.detectors which lists detector IDs
        required_sections = ["microscope", "stage"]
        missing = [s for s in required_sections if s not in new_settings or not new_settings[s]]
        if missing:
            error_msg = f"Config missing required sections: {', '.join(missing)}"
            logger.error("CONFIG: %s", error_msg)
            error_bytes = error_msg.encode("utf-8")
            error_length = struct.pack("!I", len(error_bytes))
            conn.sendall(b"CFG_FAIL" + error_length + error_bytes)
            return None

        # Update hardware with new configuration. Always refresh the
        # settings dict (cheap). Only rebuild composed components when
        # the config path actually changes -- aux connections re-send
        # CONFIG on every reconnect with the same path, and
        # re-enumerating all MM device properties via
        # _detect_camera_name() while a sequence acquisition is running
        # can exceed the client's 5s read timeout and corrupt both
        # connections (see OWS3 incident 2026-04-09).
        hardware.settings = new_settings
        path_changed = current_active_config_path != config_path
        if path_changed:
            logger.info(
                "CONFIG: Config path changed (%s -> %s), rebuilding hardware",
                current_active_config_path,
                config_path,
            )
            hardware._camera_name = hardware._detect_camera_name()
            hardware._camera_registry = hardware._build_camera_registry()
            hardware._active_detector_id = hardware._find_detector_id(hardware._camera_name)
        else:
            # Same file, but the camera may not be: a two-camera scope keeps one config.
            # One Core call, safe while a sequence acquisition streams.
            hardware.refresh_active_detector()

        new_settings = apply_active_detector(config_manager, hardware, new_settings)

        if path_changed:
            # Built from the merged settings: the camera's own values are in place.
            hardware._stage = hardware._create_stage()
            hardware._rotation_stage = hardware._create_rotation_stage()
            hardware._illumination = hardware._create_illumination()
            hardware._detector = hardware._create_detector()
        else:
            logger.debug(
                "CONFIG: Same config path (%s), skipping hardware rebuild",
                config_path,
            )

        # Build updated state to return
        updated_state = {
            "server_configured": True,
            "active_connection_addr": addr,
            "active_connection_config_path": config_path,
            "settings": new_settings,
        }

        microscope_name = new_settings.get("microscope", {}).get("name", "Unknown")
        logger.info("CONFIG: Successfully loaded config for microscope: %s", microscope_name)
        logger.info("CONFIG: Server now configured and ready for operations")

        # Start session logging to <config_dir>/logs/
        if start_session_logging:
            start_session_logging(config_path)

        # Send success response with version info payload
        import json
        from microscope_command_server.version_info import collect_versions

        version_json = json.dumps(collect_versions()).encode("utf-8")
        version_length = struct.pack("!I", len(version_json))
        conn.sendall(b"CFG___OK" + version_length + version_json)

        return updated_state

    except FileNotFoundError:
        error_msg = f"Config file not found: {config_path}"
        logger.error("CONFIG: %s", error_msg)
        error_bytes = error_msg.encode("utf-8")
        error_length = struct.pack("!I", len(error_bytes))
        conn.sendall(b"CFG_FAIL" + error_length + error_bytes)
        return None
    except Exception as e:
        error_msg = f"Failed to load config: {str(e)}"
        logger.error("CONFIG: %s", error_msg, exc_info=True)
        error_bytes = error_msg.encode("utf-8")
        error_length = struct.pack("!I", len(error_bytes))
        conn.sendall(b"CFG_FAIL" + error_length + error_bytes)
        return None


def apply_active_detector(config_manager, hardware, raw_settings):
    """Merge the active camera's per_detector values into a freshly loaded config.

    Records the active detector on ``config_manager`` (so every later
    ``load_config_file`` applies the same camera's values), sets ``hardware.settings``
    and returns the merged settings. Logs the camera and whether the config had values
    for it, once per CONFIG.
    """
    from microscope_control.config import apply_detector_overlay

    detector = getattr(hardware, "_active_detector_id", None)
    config_manager.active_detector = detector
    merged = apply_detector_overlay(raw_settings, detector)
    hardware.settings = merged
    _update_saturation(hardware, merged)
    overlaid = merged != raw_settings
    logger.info(
        "CONFIG: active camera %s (detector %s); %s",
        getattr(hardware, "_camera_name", None),
        detector,
        (
            "per_detector values applied"
            if overlaid
            else "no per_detector values for it (shared values only)"
        ),
    )
    if detector is None:
        logger.warning(
            "CONFIG: Micro-Manager's camera matches no detector's 'device' in the config; "
            "per_detector values are not applied"
        )
    return merged


def handle_reconfig(conn, client, hardware, settings, **kwargs):
    """Re-read YAML config files from disk after a calibration write.

    Java sends this after WB calibration, polarizer calibration, or
    background collection writes new values to the YAML.  Without it
    the Python server keeps stale cached values until restart.

    No payload.  Response: ACK_____ on success, FAILED:<reason> on error.

    Does NOT rebuild hardware objects (camera, stage, etc.) -- only the
    cached settings dict and any derived config caches are refreshed.
    """
    addr = kwargs.get(
        "addr",
        client if isinstance(client, tuple) else getattr(client, "addr", client),
    )
    config_path = kwargs.get("active_connection_config_path")
    config_manager = kwargs.get("config_manager")

    logger.info("Client %s requested RECONFIG", addr)

    if not config_path:
        msg = "No config path set -- send CONFIG first"
        logger.error("RECONFIG: %s", msg)
        conn.sendall(f"FAILED:{msg}".encode())
        return None

    try:
        from pathlib import Path

        config_dir = Path(config_path).parent
        microscope_name = Path(config_path).stem.replace("config_", "")

        # 1. Re-read the main config YAML
        new_settings = config_manager.load_config_file(config_path)
        hardware.settings = new_settings
        _update_saturation(hardware, new_settings)
        logger.info("RECONFIG: Reloaded %s", config_path)

        # 2. Re-read imageprocessing YAML (calibration results live here)
        imgproc_path = config_dir / f"imageprocessing_{microscope_name}.yml"
        if imgproc_path.exists():
            with open(imgproc_path) as f:
                imgproc_data = yaml.safe_load(f) or {}
            # Store for workflow.py's load_jai_calibration_from_imageprocessing()
            # which re-reads from disk anyway, but update the settings cache
            # in case anything caches the old values.
            new_settings["_imageprocessing_data"] = imgproc_data
            logger.info("RECONFIG: Reloaded %s", imgproc_path)
        else:
            logger.debug("RECONFIG: No imageprocessing file at %s", imgproc_path)

        # 3. Re-read autofocus YAML
        af_path = config_dir / f"autofocus_{microscope_name}.yml"
        if af_path.exists():
            with open(af_path) as f:
                af_data = yaml.safe_load(f) or {}
            new_settings["_autofocus_data"] = af_data
            logger.info("RECONFIG: Reloaded %s", af_path)
        else:
            logger.debug("RECONFIG: No autofocus file at %s", af_path)

        conn.sendall(b"ACK_____")
        logger.info("RECONFIG: Complete -- server now using latest YAML values")

        # Return updated settings for the server to store
        return {"settings": new_settings}

    except Exception as e:
        msg = str(e)
        logger.error("RECONFIG failed: %s", msg, exc_info=True)
        conn.sendall(f"FAILED:{msg}".encode())
        return None


def handle_siftal(conn, client, hardware, settings, **kwargs):
    """SIFT auto-alignment: snap microscope image and match against WSI region.

    Reads --wsi-region, --micro-px, --wsi-px, --min-px, --flip-x,
    --flip-y flags. Snaps a microscope image, runs SIFT feature
    matching against the provided WSI region file, and returns
    the offset in micrometers.

    Response: SUCCESS:<offset_x>,<offset_y>|inliers:<n>|confidence:<f>
              or FAILED:<reason>
    """
    addr = kwargs.get(
        "addr", client if isinstance(client, tuple) else getattr(client, "addr", client)
    )
    logger.info("Client %s requested SIFT auto-alignment", addr)

    try:
        message = read_message_string(conn, chunk_size=4096)
    except (socket.timeout, ConnectionError, ValueError) as e:
        logger.error("Failed to read SIFTAL message from %s: %s", addr, e)
        conn.sendall(f"FAILED:{str(e)}".encode())
        return

    logger.info("SIFTAL message: %s", message)

    # Parse SIFT parameters from message
    params = {}
    parts = message.split()
    i = 0
    while i < len(parts):
        if parts[i] == "--wsi-region" and i + 1 < len(parts):
            params["wsi_region_path"] = parts[i + 1]
            i += 2
        elif parts[i] == "--micro-px" and i + 1 < len(parts):
            params["micro_px"] = float(parts[i + 1])
            i += 2
        elif parts[i] == "--wsi-px" and i + 1 < len(parts):
            params["wsi_px"] = float(parts[i + 1])
            i += 2
        elif parts[i] == "--min-px" and i + 1 < len(parts):
            params["min_px"] = float(parts[i + 1])
            i += 2
        elif parts[i] == "--ratio" and i + 1 < len(parts):
            params["ratio_threshold"] = float(parts[i + 1])
            i += 2
        elif parts[i] == "--min-matches" and i + 1 < len(parts):
            params["min_match_count"] = int(parts[i + 1])
            i += 2
        elif parts[i] == "--contrast" and i + 1 < len(parts):
            params["contrast_threshold"] = float(parts[i + 1])
            i += 2
        elif parts[i] == "--nfeatures" and i + 1 < len(parts):
            params["nfeatures"] = int(parts[i + 1])
            i += 2
        elif parts[i] == "--mono-norm" and i + 1 < len(parts):
            params["mono_normalization"] = parts[i + 1]
            i += 2
        elif parts[i] == "--pct-low" and i + 1 < len(parts):
            params["percentile_low"] = float(parts[i + 1])
            i += 2
        elif parts[i] == "--pct-high" and i + 1 < len(parts):
            params["percentile_high"] = float(parts[i + 1])
            i += 2
        elif parts[i] == "--clahe" and i + 1 < len(parts):
            params["clahe_enabled"] = parts[i + 1].lower() in ("1", "true", "yes")
            i += 2
        elif parts[i] == "--clahe-clip" and i + 1 < len(parts):
            params["clahe_clip_limit"] = float(parts[i + 1])
            i += 2
        elif parts[i] == "--coarse-px" and i + 1 < len(parts):
            params["coarse_pixel_size_um"] = float(parts[i + 1])
            i += 2
        elif parts[i] == "--coarse-to-fine" and i + 1 < len(parts):
            params["coarse_to_fine_enabled"] = parts[i + 1].lower() in ("1", "true", "yes")
            i += 2
        elif parts[i] == "--rgb-conv" and i + 1 < len(parts):
            params["rgb_conversion"] = parts[i + 1]
            i += 2
        elif parts[i] == "--flip-x":
            params["flip_x"] = True
            i += 1
        elif parts[i] == "--flip-y":
            params["flip_y"] = True
            i += 1
        else:
            i += 1

    if "wsi_region_path" not in params:
        conn.sendall(b"FAILED:Missing --wsi-region")
        return

    try:
        import cv2
        from microscope_command_server.alignment.sift_matcher import match_sift

        # Read WSI region from file
        wsi_path = params["wsi_region_path"]
        wsi_region = cv2.imread(wsi_path)
        if wsi_region is None:
            conn.sendall(f"FAILED:Could not read WSI region: {wsi_path}".encode())
            return

        # Snap microscope image
        image, metadata = hardware.snap_image()
        if image is None:
            conn.sendall(b"FAILED:Could not snap microscope image")
            return

        # Convert RGB to BGR for OpenCV if needed
        if image.ndim == 3 and image.shape[2] == 3:
            micro_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        else:
            micro_bgr = image

        # Pixel sizes are measured properties of the two images. Their RATIO
        # is the scale prior for the match, so a wrong pair yields a
        # confident wrong affine and therefore wrong stage coordinates --
        # silently, with a plausible inlier count. There is no default that
        # is right for an arbitrary pair of images, so refuse instead.
        micro_px = params.get("micro_px")
        wsi_px = params.get("wsi_px")
        min_px = params.get("min_px")
        if micro_px is None or wsi_px is None or min_px is None:
            missing = ", ".join(
                n
                for n, v in (("--micro-px", micro_px), ("--wsi-px", wsi_px), ("--min-px", min_px))
                if v is None
            )
            logger.error("SIFTAL missing required pixel size(s): %s", missing)
            conn.sendall(f"FAILED:Missing required pixel size argument(s): {missing}".encode())
            return
        flip_x = params.get("flip_x", False)
        flip_y = params.get("flip_y", False)
        ratio_threshold = params.get("ratio_threshold", 0.7)
        min_match_count = params.get("min_match_count", 10)
        contrast_threshold = params.get("contrast_threshold", 0.04)
        nfeatures = params.get("nfeatures", 0)
        mono_normalization = params.get("mono_normalization", "PERCENTILE")
        percentile_low = params.get("percentile_low", 2.0)
        percentile_high = params.get("percentile_high", 98.0)
        clahe_enabled = params.get("clahe_enabled", True)
        clahe_clip_limit = params.get("clahe_clip_limit", 2.0)
        coarse_pixel_size_um = params.get("coarse_pixel_size_um", 0.0)
        coarse_to_fine_enabled = params.get("coarse_to_fine_enabled", False)
        rgb_conversion = params.get("rgb_conversion", "GREEN")

        logger.info(
            "SIFT: micro_px=%s, wsi_px=%s, min_px=%s, flip=(%s,%s), "
            "ratio=%s, min_matches=%s, contrast=%s, nfeatures=%s, "
            "mono_norm=%s, pct=(%s,%s), clahe=%s clip=%s, "
            "coarse_to_fine=%s coarse_px=%s, rgb_conv=%s",
            micro_px,
            wsi_px,
            min_px,
            flip_x,
            flip_y,
            ratio_threshold,
            min_match_count,
            contrast_threshold,
            nfeatures,
            mono_normalization,
            percentile_low,
            percentile_high,
            clahe_enabled,
            clahe_clip_limit,
            coarse_to_fine_enabled,
            coarse_pixel_size_um,
            rgb_conversion,
        )

        result = match_sift(
            microscope_image=micro_bgr,
            wsi_region=wsi_region,
            microscope_pixel_size_um=micro_px,
            wsi_pixel_size_um=wsi_px,
            flip_x=flip_x,
            flip_y=flip_y,
            min_match_count=min_match_count,
            ratio_threshold=ratio_threshold,
            min_pixel_size_um=min_px,
            contrast_threshold=contrast_threshold,
            nfeatures=nfeatures,
            mono_normalization=mono_normalization,
            percentile_low=percentile_low,
            percentile_high=percentile_high,
            clahe_enabled=clahe_enabled,
            clahe_clip_limit=clahe_clip_limit,
            coarse_pixel_size_um=coarse_pixel_size_um,
            coarse_to_fine_enabled=coarse_to_fine_enabled,
            rgb_conversion=rgb_conversion,
        )

        if result is None:
            conn.sendall(b"FAILED:SIFT matching failed - insufficient features or matches")
        else:
            offset_x, offset_y, n_inliers, confidence = result
            response = (
                f"SUCCESS:{offset_x:.2f},{offset_y:.2f}|"
                f"inliers:{n_inliers}|confidence:{confidence:.3f}"
            )
            conn.sendall(response.encode())
            logger.info(
                "SIFTAL complete: offset=(%.1f, %.1f) um, inliers=%d, confidence=%.2f",
                offset_x,
                offset_y,
                n_inliers,
                confidence,
            )

    except ImportError as e:
        conn.sendall(f"FAILED:OpenCV not available: {e}".encode())
    except Exception as e:
        logger.error("SIFTAL failed: %s", e, exc_info=True)
        conn.sendall(f"FAILED:{str(e)}".encode())


def handle_siftim(conn, client, hardware, settings, **kwargs):
    """SIFT image-vs-image: match two on-disk image files (no camera snap).

    Mirrors handle_siftal but reads both sides from disk. Used by the QPSC
    propagation refinement workflow to remove residuals from 3-point alignment
    fits.

    Reads --image-a, --image-b, --pixel-size-a, --pixel-size-b, --min-px,
    --ratio, --min-matches, --contrast, --nfeatures, --mono-norm,
    --pct-low, --pct-high, --clahe, --clahe-clip, --flip-x, --flip-y.

    Image A is the reference (e.g. base WSI region); image B is matched
    against it. Offsets are returned in um in image-A's frame: positive X/Y
    means image B's content is shifted right/down relative to image A.

    Response: SUCCESS:<offset_x>,<offset_y>|inliers:<n>|confidence:<f>
              or FAILED:<reason>
    """
    addr = kwargs.get(
        "addr", client if isinstance(client, tuple) else getattr(client, "addr", client)
    )
    logger.info("Client %s requested SIFT image-vs-image match", addr)

    try:
        message = read_message_string(conn, chunk_size=4096)
    except (socket.timeout, ConnectionError, ValueError) as e:
        logger.error("Failed to read SIFTIM message from %s: %s", addr, e)
        conn.sendall(f"FAILED:{str(e)}".encode())
        return

    logger.info("SIFTIM message: %s", message)

    params = {}
    parts = message.split()
    i = 0
    while i < len(parts):
        if parts[i] == "--image-a" and i + 1 < len(parts):
            params["image_a_path"] = parts[i + 1]
            i += 2
        elif parts[i] == "--image-b" and i + 1 < len(parts):
            params["image_b_path"] = parts[i + 1]
            i += 2
        elif parts[i] == "--pixel-size-a" and i + 1 < len(parts):
            params["pixel_size_a"] = float(parts[i + 1])
            i += 2
        elif parts[i] == "--pixel-size-b" and i + 1 < len(parts):
            params["pixel_size_b"] = float(parts[i + 1])
            i += 2
        elif parts[i] == "--min-px" and i + 1 < len(parts):
            params["min_px"] = float(parts[i + 1])
            i += 2
        elif parts[i] == "--ratio" and i + 1 < len(parts):
            params["ratio_threshold"] = float(parts[i + 1])
            i += 2
        elif parts[i] == "--min-matches" and i + 1 < len(parts):
            params["min_match_count"] = int(parts[i + 1])
            i += 2
        elif parts[i] == "--contrast" and i + 1 < len(parts):
            params["contrast_threshold"] = float(parts[i + 1])
            i += 2
        elif parts[i] == "--nfeatures" and i + 1 < len(parts):
            params["nfeatures"] = int(parts[i + 1])
            i += 2
        elif parts[i] == "--mono-norm" and i + 1 < len(parts):
            params["mono_normalization"] = parts[i + 1]
            i += 2
        elif parts[i] == "--pct-low" and i + 1 < len(parts):
            params["percentile_low"] = float(parts[i + 1])
            i += 2
        elif parts[i] == "--pct-high" and i + 1 < len(parts):
            params["percentile_high"] = float(parts[i + 1])
            i += 2
        elif parts[i] == "--clahe" and i + 1 < len(parts):
            params["clahe_enabled"] = parts[i + 1].lower() in ("1", "true", "yes")
            i += 2
        elif parts[i] == "--clahe-clip" and i + 1 < len(parts):
            params["clahe_clip_limit"] = float(parts[i + 1])
            i += 2
        elif parts[i] == "--flip-x":
            params["flip_x"] = True
            i += 1
        elif parts[i] == "--flip-y":
            params["flip_y"] = True
            i += 1
        else:
            i += 1

    if "image_a_path" not in params or "image_b_path" not in params:
        conn.sendall(b"FAILED:Missing --image-a or --image-b")
        return

    try:
        import cv2
        from microscope_command_server.alignment.sift_matcher import match_sift

        image_a = cv2.imread(params["image_a_path"], cv2.IMREAD_UNCHANGED)
        if image_a is None:
            conn.sendall(f"FAILED:Could not read image-a: {params['image_a_path']}".encode())
            return
        image_b = cv2.imread(params["image_b_path"], cv2.IMREAD_UNCHANGED)
        if image_b is None:
            conn.sendall(f"FAILED:Could not read image-b: {params['image_b_path']}".encode())
            return

        # As in SIFTAL: the ratio of these two is the scale prior, and a
        # wrong pair produces a confident wrong affine rather than an error.
        pixel_size_a = params.get("pixel_size_a")
        pixel_size_b = params.get("pixel_size_b")
        min_px = params.get("min_px")
        if pixel_size_a is None or pixel_size_b is None or min_px is None:
            missing = ", ".join(
                n
                for n, v in (
                    ("--pixel-size-a", pixel_size_a),
                    ("--pixel-size-b", pixel_size_b),
                    ("--min-px", min_px),
                )
                if v is None
            )
            logger.error("SIFTIM missing required pixel size(s): %s", missing)
            conn.sendall(f"FAILED:Missing required pixel size argument(s): {missing}".encode())
            return
        flip_x = params.get("flip_x", False)
        flip_y = params.get("flip_y", False)
        ratio_threshold = params.get("ratio_threshold", 0.7)
        min_match_count = params.get("min_match_count", 10)
        contrast_threshold = params.get("contrast_threshold", 0.04)
        nfeatures = params.get("nfeatures", 0)
        mono_normalization = params.get("mono_normalization", "PERCENTILE")
        percentile_low = params.get("percentile_low", 2.0)
        percentile_high = params.get("percentile_high", 98.0)
        clahe_enabled = params.get("clahe_enabled", True)
        clahe_clip_limit = params.get("clahe_clip_limit", 2.0)

        logger.info(
            "SIFTIM: image-a=%s (px=%s), image-b=%s (px=%s), min_px=%s, flip=(%s,%s), "
            "ratio=%s, min_matches=%s, contrast=%s, nfeatures=%s, mono_norm=%s, "
            "pct=(%s,%s), clahe=%s clip=%s",
            params["image_a_path"],
            pixel_size_a,
            params["image_b_path"],
            pixel_size_b,
            min_px,
            flip_x,
            flip_y,
            ratio_threshold,
            min_match_count,
            contrast_threshold,
            nfeatures,
            mono_normalization,
            percentile_low,
            percentile_high,
            clahe_enabled,
            clahe_clip_limit,
        )

        # match_sift signature treats microscope_image as the snap (image B in
        # our framing) and wsi_region as the reference (image A). The function
        # returns the offset that, applied to the camera position, would land
        # the camera content on the WSI reference. For the SIFTIM use case we
        # interpret this as: how far image-B is offset from image-A in image-A
        # micrometers. Same sign convention.
        result = match_sift(
            microscope_image=image_b,
            wsi_region=image_a,
            microscope_pixel_size_um=pixel_size_b,
            wsi_pixel_size_um=pixel_size_a,
            flip_x=flip_x,
            flip_y=flip_y,
            min_match_count=min_match_count,
            ratio_threshold=ratio_threshold,
            min_pixel_size_um=min_px,
            contrast_threshold=contrast_threshold,
            nfeatures=nfeatures,
            mono_normalization=mono_normalization,
            percentile_low=percentile_low,
            percentile_high=percentile_high,
            clahe_enabled=clahe_enabled,
            clahe_clip_limit=clahe_clip_limit,
        )

        if result is None:
            conn.sendall(b"FAILED:SIFT matching failed - insufficient features or matches")
        else:
            offset_x, offset_y, n_inliers, confidence = result
            response = (
                f"SUCCESS:{offset_x:.2f},{offset_y:.2f}|"
                f"inliers:{n_inliers}|confidence:{confidence:.3f}"
            )
            conn.sendall(response.encode())
            logger.info(
                "SIFTIM complete: offset=(%.1f, %.1f) um, inliers=%d, confidence=%.2f",
                offset_x,
                offset_y,
                n_inliers,
                confidence,
            )

    except ImportError as e:
        conn.sendall(f"FAILED:OpenCV not available: {e}".encode())
    except Exception as e:
        logger.error("SIFTIM failed: %s", e, exc_info=True)
        conn.sendall(f"FAILED:{str(e)}".encode())


# Banner markers used to keep the version block as the "head" of a trimmed log.
# The closing marker matches a run of '=' (the banner rule) without matching the
# short "=== X ===" header lines.
_LOG_BANNER_START = "=== Python Server Version Info ==="
_LOG_BANNER_CLOSE = "========="
_LOG_MAX_CHARS = 20000


def _read_log_head_tail(path, max_chars=_LOG_MAX_CHARS):
    """Read a log file and trim it to max_chars as head (version banner) + tail.

    The head keeps everything through the startup version banner so provenance
    is always present; the tail keeps the most recent lines (where errors are).
    The result is scrubbed of the server's home directory before it is returned.
    Returns "" if the file cannot be read.
    """
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            text = f.read()
    except OSError:
        return ""

    if len(text) <= max_chars:
        return scrub_paths(text)

    head = ""
    start = text.find(_LOG_BANNER_START)
    if start != -1:
        close = text.find(_LOG_BANNER_CLOSE, start + len(_LOG_BANNER_START))
        if close != -1:
            line_end = text.find("\n", close)
            head_end = (
                line_end + 1 if line_end != -1 else min(len(text), close + len(_LOG_BANNER_CLOSE))
            )
        else:
            head_end = min(len(text), start + 2000)
        # Never let the head consume more than a third of the budget.
        head = text[: min(head_end, max(0, max_chars // 3))]

    sep_reserve = 48
    tail_chars = max(0, max_chars - len(head) - sep_reserve)
    tail_start = max(len(head), len(text) - tail_chars)
    tail = text[tail_start:]
    omitted = len(text) - len(head) - len(tail)
    return scrub_paths(f"{head}\n... [{omitted} chars omitted] ...\n{tail}")


def handle_get_log(conn, client, hardware, settings, **kwargs):
    """Send the tail of the current session log for the in-app bug reporter.

    Wire format: 4-byte big-endian length, then that many UTF-8 bytes. A length
    of 0 means there is no active session log. Errors also reply with length 0
    so the client never blocks waiting for a body.
    """
    # Imported lazily to avoid a circular import (qp_server imports this package).
    from microscope_command_server.server import qp_server

    try:
        path = qp_server.get_session_log_path()
        body = _read_log_head_tail(path) if path else ""
        data = body.encode("utf-8")
        conn.sendall(struct.pack("!I", len(data)))
        if data:
            conn.sendall(data)
        logger.debug(
            "Sent session log tail (%d bytes) to %s", len(data), getattr(client, "addr", client)
        )
    except Exception as e:
        logger.error("GETLOG failed: %s", e, exc_info=True)
        with contextlib.suppress(Exception):
            conn.sendall(struct.pack("!I", 0))
