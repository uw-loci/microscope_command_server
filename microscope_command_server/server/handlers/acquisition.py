"""Acquisition command handlers.

Handles image acquisition commands:
ACQUIRE, BGACQUIRE, ZSTACK, TLAPSE

CRITICAL: The ACQUIRE handler spawns a background acquisition_thread that
references global acquisition state dicts (acquisition_states, acquisition_progress,
etc.). These are passed via **kwargs for now.
TODO: Migrate to a proper AcquisitionManager class that encapsulates this state.
"""

import contextlib
import socket
import pathlib
import threading
import time
import logging

from microscope_command_server.server.protocol import END_MARKER

from microscope_command_server.server.handlers.utils import (
    read_message_string,
    split_flag_message,
)

logger = logging.getLogger(__name__)

#: Largest ACQUIRE message accepted. The autofocus allow-list (--af-tissue-tiles) names
#: every tissue tile, so a large region's message runs to tens of kilobytes: 2,377 tiles
#: overflowed the old 10 KB cap on the PPM rig on 2026-11-06. 1 MB holds ~150,000 tiles.
MAX_ACQUIRE_MESSAGE_BYTES = 1_000_000

#: Seconds allowed to read the whole ACQUIRE message.
ACQUIRE_READ_TIMEOUT_S = 10.0


def handle_acquire(conn, client, hardware, settings, **kwargs):
    """Main acquisition workflow (spawns background thread).

    Reads the acquisition message, clears cancellation event, and
    spawns a daemon thread running acquisitionWorkflow. Sends a
    STARTED acknowledgment immediately.

    CRITICAL: This handler spawns an acquisition_thread. The thread
    function (acquisitionWorkflow) references global state dicts passed
    via kwargs. The caller must store the returned thread reference
    for cleanup on disconnect.

    Required kwargs:
        addr: Client address tuple
        acquisition_locks: Dict[addr -> Lock]
        acquisition_states: Dict[addr -> AcquisitionState]
        acquisition_progress: Dict[addr -> (current, total)]
        acquisition_cancel_events: Dict[addr -> Event]
        AcquisitionState: The AcquisitionState enum class
        acquisitionWorkflow: The workflow function to run in the thread

    Returns:
        The started acquisition Thread, or None if startup failed.
        The caller should store this for cleanup.
    """
    addr = kwargs["addr"]
    acquisition_locks = kwargs["acquisition_locks"]
    acquisition_states = kwargs["acquisition_states"]
    acquisition_progress = kwargs["acquisition_progress"]
    acquisition_cancel_events = kwargs["acquisition_cancel_events"]
    AcquisitionState = kwargs["AcquisitionState"]
    acquisitionWorkflow = kwargs["acquisitionWorkflow"]

    logger.info("Client %s requested acquisition workflow", addr)

    # Admission control. The check MUST span every client, not just this one:
    # there is one stage, and two acquisitions driving it interleave their moves,
    # so each loop's snap lands wherever the other loop just went. That produces a
    # scrambled mosaic and no error at all -- the acquisition "succeeds", the
    # stitch "succeeds", and only the pixels are wrong.
    #
    # Keying the guard by addr made it per-CONNECTION, which is not the same
    # thing: one QuPath opens a main and an auxiliary socket, each with its own
    # source port and therefore its own addr, so each could admit an acquisition
    # while the other was mid-run.
    admission_lock = kwargs.get("acquisition_admission_lock")
    busy_addr = None
    in_flight = (AcquisitionState.RUNNING, AcquisitionState.CANCELLING)
    if admission_lock is not None:
        with admission_lock:
            # This connection's own state counts too: a run that was canceled is still
            # driving the stage until its thread notices, and starting another one here
            # clears the cancel flag the two would share.
            for other_addr, other_state in acquisition_states.items():
                if other_state in in_flight:
                    busy_addr = other_addr
                    break
            if busy_addr is None:
                acquisition_states[addr] = AcquisitionState.RUNNING
                acquisition_progress[addr] = (0, 0)
    else:
        # No admission lock supplied (older caller). Fall back to the per-client
        # check rather than failing outright, but say so -- this is the state in
        # which two acquisitions can overlap.
        logger.warning(
            "No acquisition_admission_lock supplied; falling back to a per-connection "
            "guard, which cannot prevent two clients from acquiring at once"
        )
        with acquisition_locks[addr]:
            if acquisition_states[addr] in in_flight:
                busy_addr = addr
            else:
                acquisition_states[addr] = AcquisitionState.RUNNING
                acquisition_progress[addr] = (0, 0)

    if busy_addr is not None:
        stopping = acquisition_states[busy_addr] == AcquisitionState.CANCELLING
        logger.error(
            "REJECTED acquisition from %s: an acquisition is %s for %s. "
            "The microscope serves one acquisition at a time.",
            addr,
            "still stopping after a cancel" if stopping else "already running",
            busy_addr,
        )
        # Answer explicitly. The client requires an ack beginning with "STARTED",
        # so this makes it fail loudly and immediately; returning silently would
        # leave it waiting on a socket read for an acquisition that will never run.
        try:
            reply = "BUSY:CANCELLING" if stopping else "BUSY:ACQUIRING"
            conn.sendall(reply.ljust(16)[:16].encode())
        except OSError as e:
            logger.warning("Could not send BUSY response to %s: %s", addr, e)
        _drain_rejected_message(conn, addr)
        return None

    # Read the full message immediately
    received = bytearray()
    marker = END_MARKER.encode("utf-8")
    start_time = time.time()

    # Set a timeout for reading
    conn.settimeout(5.0)

    acquisition_thread = None

    try:
        while True:
            # Read in chunks
            chunk = conn.recv(65536)
            if not chunk:
                logger.error(
                    "Connection closed while reading acquisition message from %s",
                    addr,
                )
                with acquisition_locks[addr]:
                    acquisition_states[addr] = AcquisitionState.FAILED
                break

            # Look for the end marker only in the new bytes (plus a marker's length before
            # them, in case it straddles two chunks), so a long message is not rescanned.
            search_from = max(0, len(received) - len(marker))
            received += chunk
            total_bytes = len(received)

            # Check if we have the end marker
            if received.find(marker, search_from) >= 0:
                full_message = received.decode("utf-8")
                # Remove the end marker
                message = full_message.replace("," + END_MARKER, "").replace(END_MARKER, "")
                logger.debug(
                    "Received complete acquisition message (%d bytes) " "in %.2fs",
                    total_bytes,
                    time.time() - start_time,
                )

                # Clear cancellation event
                acquisition_cancel_events[addr].clear()

                # Start acquisition in separate thread
                acquisition_thread = threading.Thread(
                    target=acquisitionWorkflow,
                    args=(message, addr),
                    daemon=True,
                    name=f"Acquisition-{addr}",
                )
                acquisition_thread.start()

                logger.info("Acquisition thread started for %s", addr)

                # Send acknowledgment to prevent client timeout
                # Format matches BGACQUIRE pattern for consistency
                ack_response = "STARTED:ACQUIRE".ljust(16)[:16].encode()
                conn.sendall(ack_response)
                logger.debug("Sent ACQUIRE acknowledgment to %s", addr)
                break

            # Safety check for message size
            if total_bytes > MAX_ACQUIRE_MESSAGE_BYTES:
                logger.error(
                    "Acquisition message too large from %s: %d bytes without its end marker "
                    "(limit %d). Not starting; the rest of the message is discarded.",
                    addr,
                    total_bytes,
                    MAX_ACQUIRE_MESSAGE_BYTES,
                )
                with acquisition_locks[addr]:
                    acquisition_states[addr] = AcquisitionState.FAILED
                # Answer, then read the rest away: left in the socket, the dispatch loop
                # took it 8 bytes at a time as commands (2026-11-06).
                with contextlib.suppress(OSError):
                    conn.sendall("FAILED:TOOLARGE".ljust(16)[:16].encode())
                _drain_rejected_message(conn, addr, max_bytes=10 * MAX_ACQUIRE_MESSAGE_BYTES)
                break

            # Timeout check
            if time.time() - start_time > ACQUIRE_READ_TIMEOUT_S:
                logger.error("Timeout reading acquisition message from %s", addr)
                with acquisition_locks[addr]:
                    acquisition_states[addr] = AcquisitionState.FAILED
                break

    except socket.timeout:
        logger.error("Socket timeout reading acquisition message from %s", addr)
        with acquisition_locks[addr]:
            acquisition_states[addr] = AcquisitionState.FAILED
    except Exception as e:
        logger.error("Error reading acquisition message from %s: %s", addr, e)
        with acquisition_locks[addr]:
            acquisition_states[addr] = AcquisitionState.FAILED
    finally:
        # Reset socket to blocking mode
        conn.settimeout(None)

    return acquisition_thread


def _drain_rejected_message(conn, addr, timeout_s: float = 2.0, max_bytes: int = 10000) -> int:
    """Consume the acquisition message that follows a refused ACQUIRE.

    The client writes the 8-byte command and then the message body without waiting for
    the acknowledgement, so by the time BUSY has been sent the body is already on the
    wire. Left unread, the dispatch loop takes it 8 bytes at a time as commands: 82
    "Unknown command" lines per refusal on 2026-10-12, and had any 8-byte slice matched
    a real command the server would have executed it. Reads until END_MARKER, the size
    cap, a closed socket or the timeout, and returns how many bytes were swallowed.
    """
    swallowed = 0
    seen = ""
    try:
        conn.settimeout(timeout_s)
        while swallowed < max_bytes:
            chunk = conn.recv(1024)
            if not chunk:
                break
            swallowed += len(chunk)
            seen += chunk.decode("utf-8", errors="replace")
            if END_MARKER in seen:
                break
    except (socket.timeout, OSError) as e:
        logger.debug("Stopped draining the refused message from %s: %s", addr, e)
    finally:
        with contextlib.suppress(OSError):
            conn.settimeout(None)
    if swallowed:
        logger.info(
            "Discarded %d byte(s) of the refused acquisition message from %s", swallowed, addr
        )
    return swallowed


def handle_bgacquire(conn, client, hardware, settings, **kwargs):
    """Background acquisition (synchronous, blocking).

    Reads the background acquisition message with flags for --yaml,
    --output, --modality, --angles, --exposures, --wb-mode,
    --objective, --detector, and optional --use_per_angle_wb boolean.

    Executes simple_background_collection synchronously and returns
    the final exposures.

    Response: STARTED:<output_path> then SUCCESS:<output_path>|<exposures>
              or FAILED:<reason>
    """
    addr = kwargs.get(
        "addr", client if isinstance(client, tuple) else getattr(client, "addr", client)
    )
    config_manager = kwargs.get("config_manager")
    acquisition_locks = kwargs.get("acquisition_locks", {})
    acquisition_progress = kwargs.get("acquisition_progress", {})
    active_connection_config_path = kwargs.get("active_connection_config_path")

    logger.info("Client %s requested background acquisition", addr)

    # Read the message using the same pattern as ACQUIRE command
    message_parts = []
    total_bytes = 0
    start_time = time.time()

    conn.settimeout(5.0)

    try:
        while True:
            chunk = conn.recv(1024)
            if not chunk:
                logger.error("Connection closed while reading background acquisition message")
                conn.sendall(b"FAILED:Connection closed")
                break

            message_parts.append(chunk.decode("utf-8"))
            total_bytes += len(chunk)

            full_message = "".join(message_parts)

            if END_MARKER in full_message:
                message = full_message.replace(END_MARKER, "").strip()

                # Parse the message
                params = {}

                # Check for boolean flags first (no value)
                use_per_angle_wb = "--use_per_angle_wb" in message

                # Split by known flags to avoid issues with spaces in paths
                # Include --wb-mode as a valued flag
                flags = [
                    "--yaml",
                    "--output",
                    "--modality",
                    "--angles",
                    "--exposures",
                    "--wb-mode",
                    "--objective",
                    "--detector",
                    "--target-intensity",
                    "--profile",
                    "--channels",
                    "--positions",
                    "--spacing-um",
                    # Last: QPSC sends it last, and each value ends at a later flag.
                    "--wb-folder",
                ]

                for i, flag in enumerate(flags):
                    if flag in message:
                        # Find where this flag starts
                        start_idx = message.index(flag) + len(flag)

                        # Find where the next flag starts (or use end of string)
                        end_idx = len(message)
                        for next_flag in flags[i + 1 :]:
                            if next_flag in message[start_idx:]:
                                next_pos = message.index(next_flag, start_idx)
                                if next_pos < end_idx:
                                    end_idx = next_pos
                                    break
                        # Also check for boolean flag --use_per_angle_wb
                        if "--use_per_angle_wb" in message[start_idx:]:
                            wb_pos = message.index("--use_per_angle_wb", start_idx)
                            if wb_pos < end_idx:
                                end_idx = wb_pos

                        # Extract the value and clean it up
                        value = message[start_idx:end_idx].strip()

                        # Map to the parameter name
                        if flag == "--yaml":
                            params["yaml_file_path"] = value
                        elif flag == "--output":
                            params["output_folder_path"] = value
                        elif flag == "--modality":
                            params["modality"] = value
                        elif flag == "--angles":
                            params["angles_str"] = value
                        elif flag == "--exposures":
                            params["exposures_str"] = value
                        elif flag == "--wb-mode":
                            params["wb_mode"] = value.lower()
                        elif flag == "--objective":
                            params["objective"] = value
                        elif flag == "--detector":
                            params["detector"] = value
                        elif flag == "--target-intensity":
                            try:
                                params["target_intensity"] = float(value)
                            except ValueError:
                                logger.warning("Invalid --target-intensity value: %s", value)
                        elif flag == "--profile":
                            params["profile"] = value
                        elif flag == "--channels":
                            params["channels"] = [c.strip() for c in value.split(",") if c.strip()]
                        elif flag == "--wb-folder":
                            params["wb_folder"] = value
                        elif flag == "--positions":
                            params["positions"] = int(value)
                        elif flag == "--spacing-um":
                            params["spacing_um"] = float(value)

                # Resolve wb_mode: prefer explicit --wb-mode, fall back to boolean flag
                if "wb_mode" in params:
                    logger.info("WB mode for background acquisition: %s", params["wb_mode"])
                elif use_per_angle_wb:
                    params["wb_mode"] = "per_angle"
                    logger.info(
                        "Per-angle white balance enabled for background acquisition (legacy flag)"
                    )
                # If neither --wb-mode nor --use_per_angle_wb, leave wb_mode unset
                # and let simple_background_collection use its default

                # Keep legacy flag for backward compat
                params["use_per_angle_wb"] = use_per_angle_wb

                # Validate required parameters
                required = ["yaml_file_path", "output_folder_path", "modality"]
                missing = [key for key in required if key not in params]
                if missing:
                    error_msg = f"Missing required parameters: {missing}"
                    logger.error(error_msg)
                    conn.sendall(f"FAILED:{error_msg}".encode())
                    break

                # SAFETY WARNING: Check if ACQUIRE yaml differs from CONFIG
                if active_connection_config_path:
                    acquire_yaml = pathlib.Path(params["yaml_file_path"]).resolve()
                    connection_yaml = pathlib.Path(active_connection_config_path).resolve()
                    if acquire_yaml != connection_yaml:
                        logger.warning("=" * 80)
                        logger.warning("CONFIG MISMATCH WARNING")
                        logger.warning("Connection CONFIG:  %s", connection_yaml)
                        logger.warning("ACQUIRE --yaml:     %s", acquire_yaml)
                        logger.warning(
                            "ACQUIRE yaml will override connection config for this acquisition"
                        )
                        logger.warning(
                            "This may cause unexpected behavior or hardware misconfiguration!"
                        )
                        logger.warning("=" * 80)

                # Send immediate acknowledgment to prevent client timeout
                try:
                    ack_response = f"STARTED:{params['output_folder_path']}".encode()
                    conn.sendall(ack_response)
                    logger.info("Sent STARTED acknowledgment for background acquisition")

                    # Execute background acquisition using simplified collection
                    from microscope_command_server.acquisition.workflow import (
                        simple_background_collection,
                    )

                    # Create progress update function for this client
                    def update_progress(current, total):
                        if addr in acquisition_locks:
                            with acquisition_locks[addr]:
                                acquisition_progress[addr] = (current, total)

                    from microscope_command_server.acquisition.consensus_background import (
                        collect_consensus_background,
                    )

                    def collect(folder):
                        return simple_background_collection(
                            yaml_file_path=params["yaml_file_path"],
                            output_folder_path=folder,
                            modality=params["modality"],
                            angles_str=params.get("angles_str", "()"),
                            exposures_str=params.get("exposures_str", "()"),
                            hardware=hardware,
                            config_manager=config_manager,
                            logger=logger,
                            update_progress=update_progress,
                            use_per_angle_wb=params.get("use_per_angle_wb", False),
                            wb_mode=params.get("wb_mode"),
                            objective=params.get("objective"),
                            detector=params.get("detector"),
                            target_intensity_override=params.get("target_intensity"),
                            profile=params.get("profile"),
                            channels=params.get("channels"),
                            wb_folder=params.get("wb_folder"),
                        )

                    bg_result = collect_consensus_background(
                        positions=params.get("positions", 1),
                        spacing_um=params.get("spacing_um", 0.0),
                        output_folder=params["output_folder_path"],
                        hardware=hardware,
                        collect=collect,
                        logger=logger,
                    )
                    final_exposures = bg_result.get("final_exposures", {})
                    applied_lamp = bg_result.get("applied_lamp_intensity")
                    lamp_device = bg_result.get("lamp_device_label")
                    resolved_profile = bg_result.get("resolved_profile")
                    channel_intensities = bg_result.get("channel_intensities") or {}

                    # Format exposures as angle:exposure pairs over the wire
                    # (e.g. "90:137.1,7:245.8,-7:155.2"). Wire format is fixed
                    # because the Java client parses it; only the diagnostic
                    # log line varies between rotation and non-rotation.
                    exposures_formatted = ",".join(
                        f"{angle}:{exposure:.2f}"
                        for angle, exposure in sorted(final_exposures.items())
                    )

                    # Third pipe-field: lamp/device/profile metadata. Java tolerates
                    # its absence (old server), so new clients always get it.
                    lamp_str = f"{applied_lamp:.2f}" if applied_lamp is not None else "none"
                    device_str = lamp_device if lamp_device else "none"
                    profile_str = resolved_profile if resolved_profile else "none"
                    meta = f"lamp={lamp_str};device={device_str};profile={profile_str}"
                    consensus = bg_result.get("consensus")
                    if consensus:
                        # positions=<used>/<requested>; dropped=<x>:<y> pairs joined by '+'
                        meta += (
                            f";positions={len(consensus['positions_um'])}"
                            f"/{consensus['positions_requested']}"
                        )
                        if consensus["dropped_um"]:
                            meta += ";dropped=" + "+".join(
                                f"{x:.0f}:{y:.0f}" for x, y in consensus["dropped_um"]
                            )
                    if channel_intensities:
                        chint = ",".join(
                            f"{cid}:{val:.2f}" for cid, val in channel_intensities.items()
                        )
                        meta += f";chint={chint}"

                    # Send success response with output path, exposures, and metadata
                    response = (
                        f"SUCCESS:{params['output_folder_path']}"
                        f"|{exposures_formatted}|{meta}".encode()
                    )
                    conn.sendall(response)
                    requested_angles = params.get("angles_str", "").strip()
                    is_non_rotation = not requested_angles or requested_angles in (
                        "()",
                        "(0)",
                        "(0.0)",
                    )
                    if is_non_rotation and len(final_exposures) == 1:
                        only_exposure = next(iter(final_exposures.values()))
                        logger.info(
                            "Background acquisition completed successfully (exposure=%.2fms)",
                            only_exposure,
                        )
                    else:
                        logger.info(
                            "Background acquisition completed successfully with exposures: %s",
                            exposures_formatted,
                        )

                except Exception as e:
                    logger.error("Background acquisition failed: %s", str(e), exc_info=True)
                    response = f"FAILED:{str(e)}".encode()
                    conn.sendall(response)

                # We found and processed the END_MARKER, so break the while loop
                break

            # Safety checks for the while loop
            if total_bytes > 10000:  # 10KB max
                logger.error(
                    "Background acquisition message too large: %d bytes",
                    total_bytes,
                )
                conn.sendall(b"FAILED:Message too large")
                break

            if time.time() - start_time > 10:
                logger.error("Timeout reading background acquisition message")
                conn.sendall(b"FAILED:Timeout waiting for complete message")
                break

    except socket.timeout:
        logger.error("Timeout reading background acquisition message from %s", addr)
        conn.sendall(b"FAILED:Timeout reading message")
    except Exception as e:
        logger.error("Error in background acquisition: %s", str(e), exc_info=True)
        conn.sendall(f"FAILED:{str(e)}".encode())
    finally:
        conn.settimeout(None)  # Reset to blocking mode


def handle_zstack(conn, client, hardware, settings, **kwargs):
    """Z-stack acquisition at current XY position.

    Reads --output, --z-start, --z-end, --z-step, --modality,
    --angles, --wb-mode, --yaml, --objective, --detector flags.

    Response: SUCCESS:<output>|planes:<n>|files:<n>|elapsed:<s>
              or FAILED:<reason>
    """
    config_manager = kwargs.get("config_manager")
    addr = kwargs.get(
        "addr", client if isinstance(client, tuple) else getattr(client, "addr", client)
    )
    logger.info("Client %s requested Z-stack acquisition", addr)

    try:
        message = read_message_string(conn, chunk_size=4096)
    except (socket.timeout, ConnectionError, ValueError) as e:
        logger.error("Failed to read ZSTACK message from %s: %s", addr, e)
        conn.sendall(f"FAILED:{str(e)}".encode())
        return

    logger.info("ZSTACK message: %s", message)

    # Parse parameters: --output --z-start --z-end --z-step
    #   --modality --angles --wb-mode --yaml --objective --detector
    params = {}
    parts = split_flag_message(message)
    i = 0
    while i < len(parts):
        if parts[i] == "--output" and i + 1 < len(parts):
            params["output"] = parts[i + 1]
            i += 2
        elif parts[i] == "--z-start" and i + 1 < len(parts):
            params["z_start"] = float(parts[i + 1])
            i += 2
        elif parts[i] == "--z-end" and i + 1 < len(parts):
            params["z_end"] = float(parts[i + 1])
            i += 2
        elif parts[i] == "--z-step" and i + 1 < len(parts):
            params["z_step"] = float(parts[i + 1])
            i += 2
        elif parts[i] == "--modality" and i + 1 < len(parts):
            params["modality"] = parts[i + 1]
            i += 2
        elif parts[i] == "--angles" and i + 1 < len(parts):
            params["angles"] = parts[i + 1]
            i += 2
        elif parts[i] == "--wb-mode" and i + 1 < len(parts):
            params["wb_mode"] = parts[i + 1]
            i += 2
        elif parts[i] == "--wb-folder" and i + 1 < len(parts):
            params["wb_folder"] = parts[i + 1]
            i += 2
        elif parts[i] == "--yaml" and i + 1 < len(parts):
            params["yaml"] = parts[i + 1]
            i += 2
        elif parts[i] == "--objective" and i + 1 < len(parts):
            params["objective"] = parts[i + 1]
            i += 2
        elif parts[i] == "--detector" and i + 1 < len(parts):
            params["detector"] = parts[i + 1]
            i += 2
        elif parts[i] == "--projection" and i + 1 < len(parts):
            params["projection"] = parts[i + 1]
            i += 2
        elif parts[i] == "--bg-correction" and i + 1 < len(parts):
            params["bg_correction"] = parts[i + 1].lower() == "true"
            i += 2
        elif parts[i] == "--bg-folder" and i + 1 < len(parts):
            params["bg_folder"] = parts[i + 1]
            i += 2
        elif parts[i] == "--bg-method" and i + 1 < len(parts):
            params["bg_method"] = parts[i + 1]
            i += 2
        elif parts[i] == "--flatfield-folder" and i + 1 < len(parts):
            params["flatfield_folder"] = parts[i + 1]
            i += 2
        elif parts[i] == "--timepoints" and i + 1 < len(parts):
            params["timepoints"] = int(parts[i + 1])
            i += 2
        elif parts[i] == "--interval" and i + 1 < len(parts):
            params["interval"] = float(parts[i + 1])
            i += 2
        elif parts[i] == "--t-order" and i + 1 < len(parts):
            # "plane": each Z plane takes all its timepoints; else the stack per timepoint.
            params["t_order"] = parts[i + 1].lower()
            i += 2
        else:
            i += 1

    # Validate required params
    for req in ["output", "z_start", "z_end", "z_step"]:
        if req not in params:
            conn.sendall(f"FAILED:Missing --{req.replace('_', '-')}".encode())
            return

    conn.sendall(f"STARTED:{params['output']}".encode())
    try:
        from microscope_command_server.acquisition.stack_timelapse import acquire_z_stack

        result = acquire_z_stack(
            hardware=hardware,
            output_folder=params["output"],
            z_start=params["z_start"],
            z_end=params["z_end"],
            z_step=params["z_step"],
            modality=params.get("modality", "brightfield"),
            angles_str=params.get("angles", "(0)"),
            config_manager=config_manager,
            wb_mode=params.get("wb_mode", "off"),
            wb_folder=params.get("wb_folder"),
            objective=params.get("objective"),
            detector=params.get("detector"),
            yaml_file_path=params.get("yaml"),
            projection=params.get("projection", "none"),
            background_correction_enabled=params.get("bg_correction", False),
            background_folder=params.get("bg_folder"),
            background_correction_method=params.get("bg_method", "divide"),
            flatfield_folder=params.get("flatfield_folder"),
            n_timepoints=params.get("timepoints", 1),
            interval_seconds=params.get("interval", 0.0),
            t_order=params.get("t_order", "region"),
        )
        response = (
            f"SUCCESS:{params['output']}|"
            f"planes:{result['n_planes']}|"
            f"timepoints:{result.get('n_timepoints', 1)}|"
            f"files:{len(result['files'])}|"
            f"elapsed:{result['elapsed_seconds']:.1f}s"
        )
        conn.sendall(response.encode())
        logger.info(
            "ZSTACK complete: T=%d, Z=%d",
            result.get("n_timepoints", 1),
            result["n_planes"],
        )
    except Exception as e:
        logger.error("ZSTACK failed: %s", e, exc_info=True)
        conn.sendall(f"FAILED:{str(e)}".encode())


def handle_tlapse(conn, client, hardware, settings, **kwargs):
    """Time-lapse acquisition at current position.

    Reads --output, --timepoints, --interval, --modality, --angles,
    --wb-mode, --yaml, --objective, --detector flags.

    Response: SUCCESS:<output>|timepoints:<n>|files:<n>|elapsed:<s>
              or FAILED:<reason>
    """
    config_manager = kwargs.get("config_manager")
    addr = kwargs.get(
        "addr", client if isinstance(client, tuple) else getattr(client, "addr", client)
    )
    logger.info("Client %s requested time-lapse acquisition", addr)

    try:
        message = read_message_string(conn, chunk_size=4096)
    except (socket.timeout, ConnectionError, ValueError) as e:
        logger.error("Failed to read TLAPSE message from %s: %s", addr, e)
        conn.sendall(f"FAILED:{str(e)}".encode())
        return

    logger.info("TLAPSE message: %s", message)

    # Parse parameters: --output --timepoints --interval
    #   --modality --angles --wb-mode --yaml --objective --detector
    params = {}
    parts = split_flag_message(message)
    i = 0
    while i < len(parts):
        if parts[i] == "--output" and i + 1 < len(parts):
            params["output"] = parts[i + 1]
            i += 2
        elif parts[i] == "--timepoints" and i + 1 < len(parts):
            params["timepoints"] = int(parts[i + 1])
            i += 2
        elif parts[i] == "--interval" and i + 1 < len(parts):
            params["interval"] = float(parts[i + 1])
            i += 2
        elif parts[i] == "--modality" and i + 1 < len(parts):
            params["modality"] = parts[i + 1]
            i += 2
        elif parts[i] == "--angles" and i + 1 < len(parts):
            params["angles"] = parts[i + 1]
            i += 2
        elif parts[i] == "--wb-mode" and i + 1 < len(parts):
            params["wb_mode"] = parts[i + 1]
            i += 2
        elif parts[i] == "--wb-folder" and i + 1 < len(parts):
            params["wb_folder"] = parts[i + 1]
            i += 2
        elif parts[i] == "--yaml" and i + 1 < len(parts):
            params["yaml"] = parts[i + 1]
            i += 2
        elif parts[i] == "--objective" and i + 1 < len(parts):
            params["objective"] = parts[i + 1]
            i += 2
        elif parts[i] == "--detector" and i + 1 < len(parts):
            params["detector"] = parts[i + 1]
            i += 2
        elif parts[i] == "--bg-correction" and i + 1 < len(parts):
            params["bg_correction"] = parts[i + 1].lower() == "true"
            i += 2
        elif parts[i] == "--bg-folder" and i + 1 < len(parts):
            params["bg_folder"] = parts[i + 1]
            i += 2
        elif parts[i] == "--bg-method" and i + 1 < len(parts):
            params["bg_method"] = parts[i + 1]
            i += 2
        elif parts[i] == "--flatfield-folder" and i + 1 < len(parts):
            params["flatfield_folder"] = parts[i + 1]
            i += 2
        else:
            i += 1

    for req in ["output", "timepoints", "interval"]:
        if req not in params:
            conn.sendall(f"FAILED:Missing --{req}".encode())
            return

    conn.sendall(f"STARTED:{params['output']}".encode())
    try:
        from microscope_command_server.acquisition.stack_timelapse import acquire_time_lapse

        result = acquire_time_lapse(
            hardware=hardware,
            output_folder=params["output"],
            n_timepoints=params["timepoints"],
            interval_seconds=params["interval"],
            modality=params.get("modality", "brightfield"),
            angles_str=params.get("angles", "(0)"),
            config_manager=config_manager,
            wb_mode=params.get("wb_mode", "off"),
            wb_folder=params.get("wb_folder"),
            objective=params.get("objective"),
            detector=params.get("detector"),
            yaml_file_path=params.get("yaml"),
            background_correction_enabled=params.get("bg_correction", False),
            background_folder=params.get("bg_folder"),
            background_correction_method=params.get("bg_method", "divide"),
            flatfield_folder=params.get("flatfield_folder"),
        )
        response = (
            f"SUCCESS:{params['output']}|"
            f"timepoints:{result['n_timepoints']}|"
            f"files:{len(result['files'])}|"
            f"elapsed:{result['elapsed_seconds']:.1f}s"
        )
        conn.sendall(response.encode())
        logger.info("TLAPSE complete: %d timepoints", result["n_timepoints"])
    except Exception as e:
        logger.error("TLAPSE failed: %s", e, exc_info=True)
        conn.sendall(f"FAILED:{str(e)}".encode())
