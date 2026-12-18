"""Acquisition workflow and microscope-side operations for the command server.

This module contains the acquisition logic and helpers that interact with the
microscope hardware, separated from the socket server/transport logic.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Callable, List, Tuple, Optional, Dict, Any
from pathlib import Path
import re
import shutil
import statistics
import logging
import yaml

import numpy as np
from scipy.spatial.distance import cdist as _cdist_scipy

from microscope_control.hardware import Position

from microscope_command_server.acquisition.frame_guard import (
    operator_pause,
    raise_if_frame_suspect,
    set_frame_check_armed,
)
from microscope_command_server.acquisition.retract import (
    resolve_retract_sign,
    retract_to_safe_z,
)
from microscope_command_server.acquisition.z_reference import (
    ZBand,
    ZBandSettings,
    ZReference,
    parse_z_reference,
    stage_z_limits,
)
from microscope_control.hardware.pycromanager import PycromanagerHardware
from microscope_control.autofocus.core import AutofocusUtils
from microscope_command_server.acquisition.flatfield import (
    FlatfieldCorrector,
    RAW_TILES_WARNING,
    flatfield_folder_for_run,
    raw_tiles_requested,
    refuse_unavailable_background_method,
)
from microscope_command_server.acquisition.tiles import TileConfigUtils
from microscope_command_server.calibration.camera_checks import confirm_exposure
from microscope_command_server.modality import get_config as get_modality_config
from microscope_command_server.server.af_events import AF_EVENTS
from microscope_command_server.server.protocol import END_MARKER
from microscope_imageprocessing.io.writer import ome_tiff_writer
from microscope_imageprocessing.correction.background import BackgroundCorrectionUtils
from microscope_command_server.acquisition.timepoint_scheduler import TimepointScheduler
import shlex
from concurrent.futures import ThreadPoolExecutor, Future

logger = logging.getLogger(__name__)


# Modalities where every tile is expected to fill the detector's dynamic range.
# Under-exposure on these is a calibration symptom (stale WB, wrong detector
# profile, lamp moved); on other modalities (fluorescence, laser scanning)
# dim tiles are normal/desired and warning would be noise. Mirrors the Java
# ModalityHandler.expectsUniformBrightness() default-false contract.
_UNIFORM_BRIGHT_MODALITY_PREFIXES = ("ppm", "brightfield", "bf")


def _modality_expects_uniform_brightness(modality: str) -> bool:
    """Return True iff the modality expects every tile to fill the dynamic range.

    The match is prefix-based (case-insensitive) so config-side variants like
    ``ppm_10x``, ``ppm_20x``, ``Brightfield_20x``, ``bf_40x`` all resolve.
    Fluorescence, multiphoton, SHG, and laser-scanning modalities return
    False -- a dim tile on those is normal (rare cell types, sparse signal).
    """
    if not modality:
        return False
    lowered = modality.strip().lower()
    return any(lowered.startswith(prefix) for prefix in _UNIFORM_BRIGHT_MODALITY_PREFIXES)


# Saturation role classification: which angles in a multi-angle modality are
# expected to be bright (saturation OK) vs faint (saturation is a real defect).
# Mirrors qupath.ext.qpsc.modality.ModalityHandler.classifyAngleSaturation()
# on the Java side -- both must use the same |angle-90|<2 tolerance for PPM
# uncrossed detection so the role labels agree.
SATURATION_ROLE_LOW = "signal_low"  # faint signal expected; saturation is bad
SATURATION_ROLE_HIGH = "signal_high"  # bright by design (PPM uncrossed); saturation OK
SATURATION_ROLE_NORMAL = "signal_normal"  # ordinary tile; saturation is bad

_PPM_UNCROSSED_TOLERANCE_DEG = 2.0


def _saturation_role_for(modality: str, angle_deg: float) -> str:
    """Classify how to interpret saturation on a tile captured at this angle.

    For PPM (and prefix variants), the uncrossed angle (~90 deg) is intentionally
    bright and saturation there is normal/expected; the crossed (0) and small
    polarisation angles (+/-7) are low-signal and saturation there is a real
    calibration defect. Other modalities return SATURATION_ROLE_NORMAL.

    Stays in lock-step with Java PPMModalityHandler.classifyAngleSaturation().
    """
    if not modality:
        return SATURATION_ROLE_NORMAL
    lowered = modality.strip().lower()
    if lowered.startswith("ppm"):
        if abs(abs(angle_deg) - 90.0) < _PPM_UNCROSSED_TOLERANCE_DEG:
            return SATURATION_ROLE_HIGH
        return SATURATION_ROLE_LOW
    return SATURATION_ROLE_NORMAL


# Underexposure thresholds (p99 below these flags the tile as underexposed).
# uint8 / 255 ratio, applied to whichever dtype max is in use. Uniform-bright
# modalities (PPM, brightfield) use a stricter threshold because every tile
# is supposed to fill the dynamic range; sparse modalities (fluorescence,
# laser scanning) tolerate dim tiles.
_UNDEREXPOSED_P99_RATIO_UNIFORM = 60.0 / 255.0  # PPM, brightfield: <p99=60/255
_UNDEREXPOSED_P99_RATIO_SPARSE = 30.0 / 255.0  # fluorescence, LSM: <p99=30/255


def _compute_tile_stats(image) -> dict:
    """Per-channel percentile + mean + std stats for a tile image.

    Returns a flat dict with keys like ``p1_R``, ``p99_R``, ``mean_R``,
    ``std_R``, ``dynamic_range_R`` (and similarly for G/B; or ``_gray`` for
    monochrome). Empty dict on None or unexpected shape. Computed once per
    snapped image and accumulated across angles by the caller.
    """
    if image is None:
        return {}
    out = {}
    try:
        if image.ndim == 2:
            ch_keys = [("gray", image)]
        elif image.ndim == 3 and image.shape[2] >= 3:
            ch_keys = [
                ("R", image[:, :, 0]),
                ("G", image[:, :, 1]),
                ("B", image[:, :, 2]),
            ]
        else:
            return {}
        for label, ch in ch_keys:
            p1 = float(np.percentile(ch, 1))
            p99 = float(np.percentile(ch, 99))
            out[f"p1_{label}"] = round(p1, 1)
            out[f"p99_{label}"] = round(p99, 1)
            out[f"mean_{label}"] = round(float(ch.mean()), 1)
            out[f"std_{label}"] = round(float(ch.std()), 1)
            out[f"dynamic_range_{label}"] = round(p99 - p1, 1)
    except Exception:
        return {}
    return out


def _accumulate_tile_stats(accum: dict, sample: dict) -> None:
    """Aggregate per-image stats into a per-tile worst/best/mean accumulator.

    For p1 keep the smallest seen, for p99 keep the largest, for mean and
    std keep a running average across angles. Accumulator dict is mutated
    in place.
    """
    if not sample:
        return
    counts = accum.setdefault("__counts__", {})
    for key, val in sample.items():
        if key.startswith("p1_"):
            accum[key] = min(accum.get(key, val), val) if key in accum else val
        elif key.startswith("p99_") or key.startswith("dynamic_range_"):
            accum[key] = max(accum.get(key, val), val) if key in accum else val
        elif key.startswith("mean_") or key.startswith("std_"):
            n = counts.get(key, 0)
            prev = accum.get(key, 0.0)
            accum[key] = round((prev * n + val) / (n + 1), 1)
            counts[key] = n + 1


def _stats_underexposed(stats: dict, modality: str) -> bool:
    """Return True when the tile's p99 sits below the modality's underexposure threshold.

    Uses the strict 60/255 threshold for modalities that expect every tile
    to fill the dynamic range (PPM, brightfield) and the relaxed 30/255
    threshold otherwise. Detects the data range from p99 magnitude (>4096
    = uint16, scaled to 16-bit max).
    """
    if not stats:
        return False
    # Pick the worst (lowest) p99 across channels as the canonical brightness signal.
    p99_keys = [k for k in stats if k.startswith("p99_")]
    if not p99_keys:
        return False
    p99_min = min(stats[k] for k in p99_keys)
    # Scale threshold to data range
    is_uint16 = p99_min > 4096 or any(stats[k] > 4096 for k in p99_keys)
    if _modality_expects_uniform_brightness(modality):
        ratio = _UNDEREXPOSED_P99_RATIO_UNIFORM
    else:
        ratio = _UNDEREXPOSED_P99_RATIO_SPARSE
    threshold = ratio * (65535 if is_uint16 else 255)
    return p99_min < threshold


def _saturation_threshold(image) -> int:
    """Derive near-saturation threshold from image dtype.

    Returns a value just below the dtype maximum to catch near-saturation
    where the channel mean is pulled down by a few non-clipped pixels.
    """
    if image.dtype == np.uint16:
        return 64000
    return 250  # uint8


def _get_worst_channel_saturation(image) -> float:
    """Return the worst per-channel saturation percentage.

    Works for both RGB (H,W,3) and monochrome (H,W) images.
    Uses dtype-aware saturation threshold.
    Returns 0.0 for None images.
    """
    if image is None:
        return 0.0
    sat_thresh = _saturation_threshold(image)
    total_px = image.shape[0] * image.shape[1]
    worst = 0.0
    if image.ndim == 2:
        # Monochrome
        sat_pct = 100.0 * int(np.sum(image >= sat_thresh)) / total_px
        worst = sat_pct
    elif image.ndim == 3 and image.shape[2] >= 3:
        # RGB
        for c in range(min(3, image.shape[2])):
            sat_pct = 100.0 * int(np.sum(image[:, :, c] >= sat_thresh)) / total_px
            worst = max(worst, sat_pct)
    return worst


def _check_saturation(image, angle_name, log, threshold_pct=1.0):
    """Check per-channel saturation and warn if above threshold.

    Supports both RGB (H,W,3) and monochrome (H,W) images with
    dtype-aware saturation thresholds (250 for uint8, 64000 for uint16).

    Args:
        image: Image array (H,W) for monochrome or (H,W,3) for RGB, or None
        angle_name: Label for the image (e.g., angle or "background")
        log: Logger instance
        threshold_pct: Saturation warning threshold as percentage (default 1.0%)

    Returns:
        Dict with per-channel saturation percentages.
        RGB: {'R': float, 'G': float, 'B': float}
        Mono: {'Gray': float}
        None if the image is invalid.
    """
    if image is None:
        return None
    sat_thresh = _saturation_threshold(image)
    total_px = image.shape[0] * image.shape[1]
    result = {}

    if image.ndim == 2:
        # Monochrome image
        sat_count = int(np.sum(image >= sat_thresh))
        sat_pct = 100.0 * sat_count / total_px
        result["Gray"] = sat_pct
        if sat_pct > threshold_pct:
            log.warning(
                f"SATURATION WARNING [{angle_name}]: {sat_pct:.1f}% saturated "
                f"pixels ({sat_count}/{total_px}, threshold >= {sat_thresh})"
            )
    elif image.ndim == 3 and image.shape[2] >= 3:
        # RGB image
        for i, ch in enumerate(["R", "G", "B"]):
            sat_count = int(np.sum(image[:, :, i] >= sat_thresh))
            sat_pct = 100.0 * sat_count / total_px
            result[ch] = sat_pct
            if sat_pct > threshold_pct:
                log.warning(
                    f"SATURATION WARNING [{angle_name}]: {ch} channel has "
                    f"{sat_pct:.1f}% saturated pixels ({sat_count}/{total_px}, "
                    f"threshold >= {sat_thresh})"
                )
    else:
        return None

    return result


class SaturationMonitor:
    """Tracks per-angle saturation across tiles and enforces limits.

    Birefringence angles (small off-crossed angles like +/-7 deg) should have
    zero saturation -- saturated tissue images cannot be corrected and produce
    tiling artifacts. If saturation is detected on the initial tiles, the
    acquisition should abort early rather than waste hours producing unusable data.

    The uncrossed angle (90 deg) inherently has high brightness and some
    background saturation is acceptable. Warnings at this angle are rate-limited
    to avoid flooding the log.
    """

    # Angles within this range of 90 are considered uncrossed
    UNCROSSED_TOLERANCE = 2.0
    # Default: abort if worst channel exceeds this on birefringence angles.
    # Configurable via acquisition_settings.saturation_abort_threshold_pct in YAML.
    BIREF_ABORT_THRESHOLD_PCT = 10.0
    # Number of initial tiles to monitor before deciding to abort
    MONITORING_WINDOW = 3
    # For uncrossed angle, only log every Nth saturated tile
    UNCROSSED_LOG_INTERVAL = 50

    def __init__(
        self,
        angles,
        logger=None,
        biref_abort_threshold_pct=None,
        monitoring_window=None,
    ):
        """Initialize the saturation monitor.

        Args:
            angles: List of acquisition angles in degrees
            logger: Logger instance
            biref_abort_threshold_pct: Override default abort threshold for
                birefringence angles (percentage of pixels saturated)
            monitoring_window: Override default number of initial tiles to check
        """
        self._log = logger or logging.getLogger(__name__)
        self._angles = list(angles)

        self._biref_threshold = (
            biref_abort_threshold_pct
            if biref_abort_threshold_pct is not None
            else self.BIREF_ABORT_THRESHOLD_PCT
        )
        self._window = (
            monitoring_window if monitoring_window is not None else self.MONITORING_WINDOW
        )

        # Per-angle tracking
        self._tile_count = dict.fromkeys(self._angles, 0)
        self._saturated_tile_count = dict.fromkeys(self._angles, 0)
        self._worst_seen = dict.fromkeys(self._angles, 0.0)
        self._total_warnings_suppressed = dict.fromkeys(self._angles, 0)
        self._aborted = False
        self._abort_reason = ""
        # Set True once the user chooses to acquire anyway past a saturation
        # abort; suppresses further birefringence aborts for the rest of the
        # run while still recording per-tile saturation stats.
        self._overridden = False

        # Per-tile detail records for saturated tiles
        # Each entry: {filename, angle, pos_idx, r_pct, g_pct, b_pct, stage_x, stage_y, stage_z}
        self._saturated_tiles = []
        # Channel and single-image frames: {channel: [images, saturated images, worst pct]}
        self._channel_frames = {}

    def record_channel(self, sat_result, channel) -> None:
        """Count one channel (or single-image) frame for the end-of-run summary.

        ``sat_result`` is what ``_check_saturation`` returned for the frame. Never aborts:
        only angle acquisitions have an abort rule.
        """
        if not sat_result:
            return
        worst = max(sat_result.values())
        counts = self._channel_frames.setdefault(str(channel), [0, 0, 0.0])
        counts[0] += 1
        if worst > 1.0:
            counts[1] += 1
        counts[2] = max(counts[2], worst)

    def _is_uncrossed(self, angle: float) -> bool:
        """Check if angle is the uncrossed position (near 90 deg)."""
        return abs(abs(angle) - 90.0) < self.UNCROSSED_TOLERANCE

    def check_tile(
        self,
        sat_result,
        angle,
        tile_idx,
        filename,
        stage_x=None,
        stage_y=None,
        stage_z=None,
    ):
        """Record saturation for a tile and determine if acquisition should abort.

        Args:
            sat_result: Dict from _check_saturation ({'R': pct, 'G': pct, 'B': pct})
                       or None if image was invalid
            angle: Acquisition angle in degrees
            tile_idx: Position index (0-based)
            filename: Tile filename for logging
            stage_x: Optional stage X position in microns (for saturation report)
            stage_y: Optional stage Y position in microns (for saturation report)
            stage_z: Optional stage Z position in microns (for saturation report)

        Returns:
            True if acquisition should abort due to excessive saturation,
            False to continue.
        """
        if sat_result is None or self._aborted:
            return self._aborted

        worst = max(sat_result.values())
        self._tile_count[angle] = self._tile_count.get(angle, 0) + 1
        if worst > 1.0:
            self._saturated_tile_count[angle] = self._saturated_tile_count.get(angle, 0) + 1
            # Record detail for saturated tile
            self._saturated_tiles.append(
                {
                    "filename": filename,
                    "angle": angle,
                    "pos_idx": tile_idx,
                    "r_pct": round(sat_result.get("R", 0.0), 1),
                    "g_pct": round(sat_result.get("G", 0.0), 1),
                    "b_pct": round(sat_result.get("B", 0.0), 1),
                    "worst_pct": round(worst, 1),
                    "stage_x": round(stage_x, 2) if stage_x is not None else None,
                    "stage_y": round(stage_y, 2) if stage_y is not None else None,
                    "stage_z": round(stage_z, 2) if stage_z is not None else None,
                }
            )
        self._worst_seen[angle] = max(self._worst_seen.get(angle, 0.0), worst)

        if self._is_uncrossed(angle):
            return self._handle_uncrossed(sat_result, angle, tile_idx, filename)
        else:
            return self._handle_birefringence(sat_result, angle, tile_idx, filename)

    def _handle_birefringence(self, sat_result, angle, tile_idx, filename):
        """Handle saturation for birefringence angles -- abort on excessive saturation."""
        worst = max(sat_result.values())
        tile_num = self._tile_count[angle]

        if worst > self._biref_threshold and tile_num <= self._window and not self._overridden:
            self._log.error(
                f"SATURATION ABORT: tile {filename} at {angle} deg has "
                f"{worst:.1f}% saturation (threshold: {self._biref_threshold:.1f}%). "
                f"Tile {tile_num}/{self._window} in monitoring window. "
                f"Per-channel: R={sat_result['R']:.1f}%, "
                f"G={sat_result['G']:.1f}%, B={sat_result['B']:.1f}%"
            )
            # Check if ALL tiles in the window so far have exceeded threshold
            if self._saturated_tile_count[angle] >= tile_num:
                if tile_num >= self._window:
                    self._aborted = True
                    self._abort_reason = (
                        f"All {self._window} initial tiles at {angle} deg exceeded "
                        f"{self._biref_threshold:.1f}% saturation. "
                        f"Worst: {self._worst_seen[angle]:.1f}%. "
                        f"The white balance target intensity is too high for this tissue. "
                        f"To fix: open White Balance Calibration and lower the Target "
                        f"Intensity setting, then recalibrate. "
                        f"Collect new background images before re-acquiring."
                    )
                    self._log.error(f"=== ACQUISITION ABORTED: {self._abort_reason} ===")
                    return True
                else:
                    self._log.warning(
                        f"Saturation at {angle} deg: {tile_num}/{self._window} "
                        f"monitoring tiles saturated -- will abort if all "
                        f"{self._window} initial tiles are saturated"
                    )
        return False

    def _handle_uncrossed(self, sat_result, angle, tile_idx, filename):
        """Handle saturation for uncrossed angle -- rate-limit warnings."""
        worst = max(sat_result.values())
        if worst <= 1.0:
            return False

        count = self._saturated_tile_count[angle]
        # Log first occurrence, then every Nth
        if count == 1:
            self._log.info(
                f"Saturation at {angle} deg (uncrossed) is expected for bright "
                f"backgrounds. Further warnings will be logged every "
                f"{self.UNCROSSED_LOG_INTERVAL} tiles."
            )
        elif count % self.UNCROSSED_LOG_INTERVAL != 0:
            self._total_warnings_suppressed[angle] = (
                self._total_warnings_suppressed.get(angle, 0) + 1
            )
            return False
        # Log periodic update
        self._log.warning(
            f"Saturation at {angle} deg (uncrossed): {count} of "
            f"{self._tile_count[angle]} tiles saturated so far "
            f"(worst: {self._worst_seen[angle]:.1f}%, "
            f"current: R={sat_result['R']:.1f}%, "
            f"G={sat_result['G']:.1f}%, B={sat_result['B']:.1f}%)"
        )
        return False

    def log_summary(self):
        """Log a final summary of saturation across all angles."""
        any_saturation = False
        for angle in self._angles:
            total = self._tile_count.get(angle, 0)
            saturated = self._saturated_tile_count.get(angle, 0)
            if saturated > 0:
                any_saturation = True
                suppressed = self._total_warnings_suppressed.get(angle, 0)
                label = "uncrossed" if self._is_uncrossed(angle) else "birefringence"
                msg = (
                    f"Saturation summary for {angle} deg ({label}): "
                    f"{saturated}/{total} tiles had saturation >1%, "
                    f"worst channel: {self._worst_seen[angle]:.1f}%"
                )
                if suppressed > 0:
                    msg += f" ({suppressed} warnings suppressed)"
                self._log.info(msg)
        for channel, (images, saturated, worst) in self._channel_frames.items():
            if saturated > 0:
                any_saturation = True
                self._log.info(
                    f"Saturation summary for {channel}: {saturated}/{images} images had "
                    f"saturation >1%, worst: {worst:.1f}%"
                )
        if not any_saturation:
            self._log.info("Saturation summary: no saturation detected at any angle or channel")

    def should_suppress_warnings(self, angle: float) -> bool:
        """Return True if per-tile SATURATION WARNING logs should be suppressed.

        For uncrossed angles: suppress after the first tile (monitor handles
        rate-limited logging instead). For birefringence angles: never suppress.
        """
        if not self._is_uncrossed(angle):
            return False
        return self._tile_count.get(angle, 0) >= 1

    def write_saturation_report(self, output_path) -> str:
        """Write per-tile saturation details to a JSON file.

        Args:
            output_path: Acquisition output directory (Path or str)

        Returns:
            Path to the written report file, or None if no saturated tiles
        """
        import json

        if not self._saturated_tiles:
            return None

        output_path = Path(output_path) if isinstance(output_path, str) else output_path
        report_path = output_path / "saturation_report.json"

        report = {
            "summary": {
                angle: {
                    "total_tiles": self._tile_count.get(angle, 0),
                    "saturated_tiles": self._saturated_tile_count.get(angle, 0),
                    "worst_pct": round(self._worst_seen.get(angle, 0.0), 1),
                    "is_uncrossed": self._is_uncrossed(angle),
                }
                for angle in self._angles
            },
            "saturated_tiles": self._saturated_tiles,
        }

        try:
            with open(report_path, "w") as f:
                json.dump(report, f, indent=2)
            self._log.info(
                f"Wrote saturation report with {len(self._saturated_tiles)} "
                f"saturated tile entries to {report_path}"
            )
            return str(report_path)
        except Exception as e:
            self._log.error(f"Failed to write saturation report: {e}")
            return None

    def get_summary_string(self) -> str:
        """Return a compact saturation summary for protocol transmission.

        Format: semicolon-separated entries per angle:
          angle:saturated/total:worst_pct;angle:saturated/total:worst_pct
        Example: "7.0:3/2404:21.6;-7.0:108/2404:49.6;90.0:0/2404:0.0"

        Returns empty string if no saturation data available.
        """
        if not self._angles:
            return ""
        parts = []
        for angle in self._angles:
            total = self._tile_count.get(angle, 0)
            saturated = self._saturated_tile_count.get(angle, 0)
            worst = self._worst_seen.get(angle, 0.0)
            parts.append(f"{angle}:{saturated}/{total}:{worst:.1f}")
        return ";".join(parts)

    @property
    def has_saturation(self) -> bool:
        """Return True if any angle had saturation >1%."""
        return any(self._saturated_tile_count.get(a, 0) > 0 for a in self._angles)

    @property
    def aborted(self) -> bool:
        return self._aborted

    @property
    def abort_reason(self) -> str:
        return self._abort_reason

    def override_and_continue(self):
        """Clear a pending abort after the user chose to acquire anyway.

        Stops the monitor from re-triggering for the rest of the run: the
        birefringence abort check is skipped while overridden. Per-tile
        saturation stats are still recorded so the saturation report is
        complete even on an overridden run.
        """
        self._aborted = False
        self._abort_reason = ""
        self._overridden = True
        self._log.warning(
            "Saturation abort overridden by user -- continuing acquisition "
            "despite saturated initial tiles"
        )


PROFILE_WB_FILE = "white_balance.yml"


def _now_iso() -> str:
    from datetime import datetime

    return datetime.now().isoformat()


def imageprocessing_path_for(config_path) -> Path:
    """``imageprocessing_<X>.yml`` beside ``config_<X>.yml``."""
    config_path = Path(config_path)
    name = config_path.stem
    stem = name[7:] if name.startswith("config_") else name
    return config_path.parent / f"imageprocessing_{stem}.yml"


def read_profile_white_balance(wb_folder, logger=None) -> Optional[Dict[str, Any]]:
    """The white balance stored with a background profile, or None.

    A background profile keeps one ``white_balance.yml`` in each white-balance-mode
    folder (``<profile>/<detector>/<family>/<mag>/<per_angle|simple>/``), beside the
    backgrounds collected with it. Its ``white_balance`` block has the same keys as
    ``imaging_profiles.<modality>.<objective>.<detector>`` in the imageprocessing YAML
    (``exposures_ms``, ``gains``, ``wb_last_modified``, and for simple ``simple_wb``),
    so every reader takes it in place of that block.
    """
    if not wb_folder:
        return None
    path = Path(wb_folder) / PROFILE_WB_FILE
    if not path.is_file():
        return None
    try:
        with open(path, "r") as f:
            data = yaml.safe_load(f) or {}
    except Exception as e:
        if logger:
            logger.warning("Could not read %s: %s", path, e)
        return None
    block = data.get("white_balance")
    return block if isinstance(block, dict) and block else None


def write_profile_white_balance(
    wb_folder, white_balance: Dict[str, Any], mode: str, modality, objective, detector, logger=None
) -> Optional[Path]:
    """Store a calibration with a background profile's backgrounds (``white_balance.yml``)."""
    if not wb_folder or not white_balance:
        return None
    folder = Path(wb_folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / PROFILE_WB_FILE
    record = {
        "version": 1,
        "mode": mode,
        "modality": modality,
        "objective": objective,
        "detector": detector,
        "calibrated_at": _now_iso(),
        "white_balance": white_balance,
    }
    with open(path, "w") as f:
        f.write(
            "# White balance of this background profile, written by QPSC's white balance\n"
            "# calibration. Acquisitions with this profile and white balance mode use it.\n"
        )
        yaml.safe_dump(record, f, default_flow_style=False, sort_keys=False)
    if logger:
        logger.info("Saved %s white balance for this background profile: %s", mode, path)
    return path


def _wb_detector_profile(config_path, modality, objective, detector, wb_folder, logger):
    """White balance settings for one modality/objective/detector, and where they came from.

    The background profile's ``white_balance.yml`` when ``wb_folder`` holds one, else
    the scope-wide block in the imageprocessing YAML. Returns ``(None, source)`` when
    neither has it.
    """
    profile = read_profile_white_balance(wb_folder, logger)
    if profile is not None:
        source = str(Path(wb_folder) / PROFILE_WB_FILE)
        if logger:
            logger.info("White balance from the background profile: %s", source)
        return profile, source
    if wb_folder and logger:
        logger.warning(
            "No white balance stored with the background profile in %s; using the "
            "scope-wide calibration in the imageprocessing YAML",
            wb_folder,
        )
    imageprocessing_path = imageprocessing_path_for(config_path)
    source = str(imageprocessing_path)
    if not imageprocessing_path.exists():
        if logger:
            logger.info(f"No imageprocessing config found at {imageprocessing_path}")
        return None, source
    if not objective or not detector:
        if logger:
            logger.warning("Objective or detector not specified for calibration lookup")
        return None, source
    try:
        with open(imageprocessing_path, "r") as f:
            ip_data = yaml.safe_load(f) or {}
    except Exception as e:
        if logger:
            logger.warning(f"Failed to read {imageprocessing_path}: {e}")
        return None, source
    detector_profile = (
        ip_data.get("imaging_profiles", {}).get(modality, {}).get(objective, {}).get(detector, {})
    )
    if not detector_profile and logger:
        logger.info(f"No profile found for {modality}/{objective}/{detector}")
    return detector_profile or None, source


def load_jai_calibration_from_imageprocessing(
    config_path: Path,
    per_angle: bool = False,
    modality: str = "ppm",
    objective: str = None,
    detector: str = None,
    logger=None,
    wb_folder=None,
) -> Optional[Dict[str, Any]]:
    """
    Load JAI white balance calibration from imageprocessing YAML.

    With ``wb_folder`` (a background profile's folder for the WB mode), the
    calibration stored there in ``white_balance.yml`` is used instead; see
    ``read_profile_white_balance``.

    The calibration data is stored in the imaging_profiles section:
    imaging_profiles.{modality}.{objective}.{detector}.exposures_ms.{angle}.{r,g,b}

    Args:
        config_path: Path to the main config file (config_PPM.yml)
                    - imageprocessing file is derived from this
        per_angle: If True, load PPM per-angle calibration with R,G,B values
                  If False, load simple calibration (single exposure)
        modality: Modality name (e.g., "ppm", "brightfield")
        objective: Objective ID (e.g., "LOCI_OBJECTIVE_OLYMPUS_20X_POL_001")
        detector: Detector ID (e.g., "LOCI_DETECTOR_JAI_001")
        logger: Optional logger instance

    Returns:
        Dictionary with calibration data or None if not found.
        For PPM mode: {'angles': {'positive': {'exposures_ms': {'r': x, 'g': y, 'b': z}}, ...}}
    """
    detector_profile, wb_source = _wb_detector_profile(
        config_path, modality, objective, detector, wb_folder, logger
    )
    if not detector_profile:
        return None

    try:

        # Freshness check: if wb_last_modified is more than 14 days old, warn.
        # The 2026-04-27 silent-first-detector incident left a 12-day-stale JAI
        # 10x calibration in place while a fresh WB run wrote to the wrong
        # detector profile -- without this warning, the only signal was very
        # dim acquired tiles. Warn loudly so the user can recalibrate (or
        # confirm the slot is intentionally frozen).
        wb_last_modified = detector_profile.get("wb_last_modified")
        simple_wb_section = detector_profile.get("simple_wb", {}) or {}
        simple_last = (
            simple_wb_section.get("last_calibrated")
            if isinstance(simple_wb_section, dict)
            else None
        )
        if logger:
            try:
                from datetime import datetime, timedelta

                now = datetime.now()
                if isinstance(wb_last_modified, str) and wb_last_modified:
                    try:
                        ts = datetime.fromisoformat(wb_last_modified)
                        age = now - ts
                        if age > timedelta(days=14):
                            logger.warning(
                                "WB calibration for %s/%s/%s is %d days old "
                                "(wb_last_modified=%s). Acquired images may not match "
                                "calibration targets; consider recalibrating.",
                                modality,
                                objective,
                                detector,
                                age.days,
                                wb_last_modified,
                            )
                    except ValueError:
                        logger.debug("Could not parse wb_last_modified=%r", wb_last_modified)
                # Drift check between the per-angle wb_last_modified and the
                # simple_wb.last_calibrated. If they disagree by more than 7
                # days, the user has likely run one calibration mode but not
                # the other -- BG correction with the older mode will silently
                # use stale data.
                if (
                    isinstance(wb_last_modified, str)
                    and isinstance(simple_last, str)
                    and wb_last_modified
                    and simple_last
                ):
                    try:
                        ts_pa = datetime.fromisoformat(wb_last_modified)
                        ts_simple = datetime.fromisoformat(simple_last)
                        drift = abs(ts_pa - ts_simple)
                        if drift > timedelta(days=7):
                            logger.warning(
                                "WB mode drift on %s/%s/%s: per-angle wb_last_modified=%s "
                                "vs simple_wb.last_calibrated=%s (%d-day drift). "
                                "BG correction with the older mode may use stale exposures.",
                                modality,
                                objective,
                                detector,
                                wb_last_modified,
                                simple_last,
                                drift.days,
                            )
                    except ValueError:
                        pass
            except Exception:
                # Freshness logging is best-effort -- never block the load
                pass

        exposures_ms = detector_profile.get("exposures_ms", {})
        gains = detector_profile.get("gains", {})

        if not exposures_ms:
            if logger:
                logger.info(
                    f"No exposures_ms found in profile for {modality}/{objective}/{detector}"
                )
            return None

        if per_angle:
            # PPM requires per-angle calibration because each polarizer angle
            # produces dramatically different light levels (crossed is very dim,
            # uncrossed is very bright). A single set of per-channel exposures
            # cannot achieve white balance across all angles, so each angle
            # gets its own independently calibrated R,G,B exposure and gain set.
            #
            # Build per-angle calibration structure from exposures_ms
            # Expected format in YAML:
            #   exposures_ms:
            #     positive: {all: 800, r: 750, g: 800, b: 850}
            #     negative: {all: 800, r: 750, g: 800, b: 850}
            #     ...
            angles_data = {}
            for angle_name, exp_data in exposures_ms.items():
                if (
                    isinstance(exp_data, dict)
                    and "r" in exp_data
                    and "g" in exp_data
                    and "b" in exp_data
                ):
                    angles_data[angle_name] = {
                        "exposures_ms": {
                            "r": exp_data.get("r", 50.0),
                            "g": exp_data.get("g", 50.0),
                            "b": exp_data.get("b", 50.0),
                        }
                    }
                    # Add gains if available
                    if gains and angle_name in gains:
                        angle_gains = gains[angle_name]
                        # Support both new format (analog_red/analog_blue) and
                        # old format (r/g/b) for backward compatibility
                        if "analog_red" in angle_gains:
                            angles_data[angle_name]["gains"] = angle_gains
                        elif "r" in angle_gains:
                            # Old format: map r -> analog_red, b -> analog_blue
                            angles_data[angle_name]["gains"] = {
                                "unified_gain": angle_gains.get("unified_gain", 1.0),
                                "analog_red": angle_gains.get("r", 1.0),
                                "analog_blue": angle_gains.get("b", 1.0),
                                "wb_method": angle_gains.get("wb_method", "unknown"),
                            }
                            if logger:
                                logger.info(
                                    f"Mapped old gain format (r/g/b) to new "
                                    f"(analog_red/analog_blue) for angle {angle_name}"
                                )
                        else:
                            angles_data[angle_name]["gains"] = angle_gains

            if angles_data:
                if logger:
                    logger.info(
                        f"Loaded JAI PPM calibration for angles: {list(angles_data.keys())}"
                    )
                return {"angles": angles_data}
            else:
                if logger:
                    logger.info("No per-channel (r,g,b) exposure data found in exposures_ms")
                return None
        else:
            # Simple mode - return first available exposure settings
            if logger:
                logger.info(f"Loaded JAI simple calibration from {modality}/{objective}/{detector}")
            return {"exposures_ms": exposures_ms, "gains": gains}

    except Exception as e:
        if logger:
            logger.warning(f"Failed to load JAI calibration from {wb_source}: {e}")
        return None


def load_simple_wb_from_imageprocessing(
    config_path: Path,
    modality: str = "ppm",
    objective: str = None,
    detector: str = None,
    logger=None,
    wb_folder=None,
) -> Optional[Dict[str, Any]]:
    """
    Load simple WB (Mode 2) pre-computed per-angle scaled exposures from YAML.

    With ``wb_folder``, the simple white balance stored with that background
    profile is used instead of the imageprocessing YAML.

    The simple_wb section stores per-angle exposures that preserve the uncrossed
    R:G:B ratio while scaling intensity for each angle. This data is written
    by background collection in simple WB mode.

    Args:
        config_path: Path to the main config file (config_PPM.yml)
        modality: Modality name (e.g., "ppm")
        objective: Objective ID
        detector: Detector ID
        logger: Optional logger instance

    Returns:
        Dictionary with simple_wb data or None if not found.
        Format: {
            'base_angle': 'uncrossed',
            'base_exposures_ms': {'r': x, 'g': y, 'b': z},
            'angles': {
                'uncrossed': {'scale': 1.0, 'unified_gain': 1.0, 'r': x, 'g': y, 'b': z},
                'positive': {'scale': s, 'unified_gain': g, 'r': x*s, 'g': y*s, 'b': z*s},
                ...
            }
        }
    """
    detector_profile, wb_source = _wb_detector_profile(
        config_path, modality, objective, detector, wb_folder, logger
    )
    if not detector_profile:
        return None

    try:

        simple_wb = detector_profile.get("simple_wb")
        if simple_wb and "angles" in simple_wb:
            if logger:
                logger.info(
                    f"Loaded simple_wb data: base_angle={simple_wb.get('base_angle')}, "
                    f"angles={list(simple_wb['angles'].keys())}"
                )
            return simple_wb
        else:
            if logger:
                logger.debug("No simple_wb section found in detector profile")
            return None

    except Exception as e:
        if logger:
            logger.warning(f"Failed to load simple_wb from {wb_source}: {e}")
        return None


def get_interpolated_calibration_for_angle(
    angle: float,
    angles_cal: Dict[str, Dict],
    logger=None,
) -> Optional[Dict[str, Any]]:
    """
    Get calibration data for an angle, interpolating unified gain if necessary.

    For PPM birefringence sweep angles (-10 to +10 degrees), this function:
    1. Returns exact calibration for angles matching 0, +/-7, or 90 degrees (within 1 deg)
    2. For other angles, interpolates the unified gain between calibrated angles
    3. Uses per-channel exposures from the nearest birefringence angle (+/-7 deg)
       since color balance characteristics are similar across the sweep range

    The interpolation is based on the relationship between polarizer angle and
    light transmission. For angles between 0 (crossed) and +/-7 (birefringence),
    the unified gain is linearly interpolated.

    Args:
        angle: Rotation angle in degrees
        angles_cal: Dictionary of calibration data keyed by angle name
                   ('crossed', 'uncrossed', 'positive', 'negative')
        logger: Optional logger instance

    Returns:
        Dictionary with 'exposures_ms' and 'gains' keys, or None if interpolation fails.
        If interpolation was used, includes 'interpolated': True flag.
    """
    # Calibrated angle reference points
    ANGLE_TO_NAME = {
        0.0: "crossed",
        7.0: "positive",
        -7.0: "negative",
        90.0: "uncrossed",
    }

    # Check for exact match (within 0.2 degree tolerance)
    # Reduced from 1.0 to minimize discontinuity at interpolation boundary
    for cal_angle, name in ANGLE_TO_NAME.items():
        if abs(angle - cal_angle) < 0.2:
            cal_data = angles_cal.get(name)
            if cal_data:
                if logger:
                    logger.debug(f"Using exact calibration '{name}' for angle {angle:.2f} deg")
                return cal_data
            else:
                if logger:
                    logger.warning(f"Calibration '{name}' not found for angle {angle:.2f} deg")
                return None

    # Interpolate for birefringence sweep range (-10 to +10 degrees)
    if -15.0 <= angle <= 15.0:
        # Determine interpolation endpoints based on angle sign
        if angle > 0:
            # Positive angles: interpolate between crossed (0) and positive (7)
            low_name, high_name = "crossed", "positive"
            low_angle, high_angle = 0.0, 7.0
        else:
            # Negative angles: interpolate between crossed (0) and negative (-7)
            low_name, high_name = "crossed", "negative"
            low_angle, high_angle = 0.0, -7.0

        low_cal = angles_cal.get(low_name)
        high_cal = angles_cal.get(high_name)

        if not low_cal or not high_cal:
            if logger:
                logger.warning(
                    f"Cannot interpolate for {angle:.2f} deg - "
                    f"missing '{low_name}' or '{high_name}' calibration"
                )
            return None

        # Calculate interpolation factor based on absolute angle
        # factor = 0 at crossed (0 deg), factor = 1 at birefringence (+/-7 deg)
        abs_angle = abs(angle)
        if abs_angle <= 7.0:
            factor = abs_angle / 7.0
        else:
            # Beyond +/-7 deg, extrapolate linearly but cap the factor
            # to avoid extreme values. Use factor > 1 for extrapolation.
            factor = abs_angle / 7.0
            if factor > 1.5:
                factor = 1.5  # Cap extrapolation at 1.5x

        # Interpolate unified gain
        low_gains = low_cal.get("gains", {})
        high_gains = high_cal.get("gains", {})

        low_unified = low_gains.get("unified_gain", 1.0)
        high_unified = high_gains.get("unified_gain", 1.0)
        interp_unified = low_unified + factor * (high_unified - low_unified)

        # Interpolate per-channel exposures for smooth color transition
        # Previously this used high_cal directly, causing a sharp discontinuity
        # at the boundary between exact match (0 deg) and interpolation (>1 deg)
        low_exp = low_cal.get("exposures_ms", {})
        high_exp = high_cal.get("exposures_ms", {})

        interp_exposures = {
            "r": low_exp.get("r", 50.0)
            + factor * (high_exp.get("r", 50.0) - low_exp.get("r", 50.0)),
            "g": low_exp.get("g", 50.0)
            + factor * (high_exp.get("g", 50.0) - low_exp.get("g", 50.0)),
            "b": low_exp.get("b", 50.0)
            + factor * (high_exp.get("b", 50.0) - low_exp.get("b", 50.0)),
        }

        # Interpolate analog R/B gains as well for consistency
        low_analog_red = low_gains.get("analog_red", 1.0)
        low_analog_blue = low_gains.get("analog_blue", 1.0)
        high_analog_red = high_gains.get("analog_red", 1.0)
        high_analog_blue = high_gains.get("analog_blue", 1.0)

        interp_analog_red = low_analog_red + factor * (high_analog_red - low_analog_red)
        interp_analog_blue = low_analog_blue + factor * (high_analog_blue - low_analog_blue)

        # Build interpolated calibration result
        result = {
            "exposures_ms": interp_exposures,
            "gains": {
                "unified_gain": interp_unified,
                "analog_red": interp_analog_red,
                "analog_blue": interp_analog_blue,
            },
            "interpolated": True,
            "interpolation_factor": factor,
        }

        if logger:
            logger.info(
                f"Interpolated calibration for {angle:.2f} deg: "
                f"unified_gain={interp_unified:.3f} "
                f"(factor={factor:.3f}, between {low_name}={low_unified:.3f} and {high_name}={high_unified:.3f})"
            )

        return result

    # Angle outside supported range
    if logger:
        logger.warning(f"Angle {angle:.2f} deg outside calibration range (-15 to +15 or 90)")
    return None


def set_af_exposure(hardware, ctx, exposure_ms: float, logger=None, why: str = "autofocus") -> None:
    """Set the autofocus exposure WITHOUT destroying the camera's colour balance.

    On the JAI the balance comes from per-channel exposures as much as from the analog
    gains -- the uncrossed calibration is R=0.1ms, G=0.2ms, B=0.6ms. Three sites used to
    call ``disable_individual_exposure()`` and then apply one unified exposure, keeping the
    gains but discarding the exposures. That puts red at 2x its calibrated exposure and
    blue at a third of it.

    Measured on the 2026-08-29 run, slide ppm_20x_22: AF frames came back with a channel
    mean of [254.7, 119.6, 57.7] -- red pinned against the ceiling with no contrast left,
    blue starved. Normalised to green that is R/G = 2.13 and B/G = 0.48, against the 2.00
    and 0.33 the exposure ratios predict. With a third of the luminance carrying no signal,
    the texture metric came in just under threshold: 469 of 1250 autofocus attempts were
    rejected at a median texture of 0.00836 against a bar of 0.01, with NONE below 0.005.
    Every one of those deferred autofocus and acquired its tile at a stale Z, which is
    what put a band of that slide out of focus.

    So scale the calibrated per-channel exposures together instead. Green lands on
    ``exposure_ms`` exactly as before -- the intent of the old call -- while red and blue
    keep their ratio to it. Falls back to a unified exposure only when there is no
    per-channel calibration to preserve, which is the correct behaviour for a camera that
    does not have one.
    """
    scale = None
    if getattr(ctx, "is_jai_camera", False) and ctx.jai_calibration is not None:
        try:
            cal = ctx.jai_calibration.get("angles", {}).get("uncrossed", {}) or {}
            exps = cal.get("exposures_ms", {}) or {}
            g = float(exps.get("g", 0.0))
            if g > 0 and exposure_ms > 0:
                scale = float(exposure_ms) / g
        except Exception as e:
            if logger:
                logger.debug("Could not read the uncrossed per-channel exposures: %s", e)

    if scale is not None:
        applied, _ = apply_jai_calibration_for_angle(
            hardware,
            ctx.jai_calibration,
            90.0,
            per_angle=True,
            logger=logger,
            exposure_scale=scale,
        )
        if applied:
            if logger:
                logger.info(
                    "Set %s exposure to %.3fms on green, per-channel ratio preserved "
                    "(scale=%.3fx of the uncrossed calibration)",
                    why,
                    exposure_ms,
                    scale,
                )
            return
        if logger:
            logger.warning(
                "Could not apply per-channel %s exposure; falling back to a unified one, "
                "which will unbalance the JAI's channels.",
                why,
            )

    hardware.set_exposure(exposure_ms)
    if logger:
        logger.info("Set exposure to %sms for %s", exposure_ms, why)


def apply_jai_calibration_for_angle(
    hardware: "PycromanagerHardware",
    jai_calibration: Dict[str, Any],
    angle: float,
    per_angle: bool = False,
    logger=None,
    exposure_scale: float = None,
) -> Tuple[bool, Optional[Dict[str, Any]]]:
    """
    Apply JAI white balance calibration settings before image capture.

    This enables individual exposure mode and sets per-channel exposures
    based on the calibration data. Optionally scales exposures while
    preserving color balance ratios.

    Args:
        hardware: PycromanagerHardware instance
        jai_calibration: Calibration data from load_jai_calibration_from_imageprocessing()
        angle: Current rotation angle (used for PPM mode to select angle-specific settings)
        per_angle: If True, use angle-specific settings from jai_ppm
                  If False, use single settings from jai_simple
        logger: Optional logger instance
        exposure_scale: If provided, scale all per-channel exposures by this factor.
                       This preserves color balance ratios while adjusting intensity.
                       Example: if calibrated exposures are R=21ms, G=25ms, B=19ms
                       and exposure_scale=2.0, applied exposures will be
                       R=42ms, G=50ms, B=38ms.

    Returns:
        Tuple of (success, exposure_info):
        - success: True if settings were applied, False otherwise
        - exposure_info: Dict with 'exposures_ms' (r,g,b values actually applied),
                        'base_exposure' (mean of calibrated values before scaling),
                        'scale_applied' (the scale factor used, or 1.0 if none).
                        None if application failed.
    """
    # Only applies to cameras with per-channel exposure control (e.g. JAI 3-CCD)
    try:
        camera_name = hardware.get_camera_name()
        if not hardware.camera.supports_per_channel_exposure():
            if logger:
                logger.debug(f"Per-channel calibration skipped - camera is {camera_name}")
            return False, None
    except Exception:
        return False, None

    try:
        # Get calibration settings for this angle
        if per_angle:
            # Use interpolation-aware calibration lookup for PPM angles.
            # This supports exact matches at 0, +/-7, 90 degrees, and interpolates
            # the unified gain for intermediate angles in the birefringence sweep range.
            if "angles" not in jai_calibration:
                if logger:
                    logger.warning("No PPM calibration angles found")
                return False, None

            angle_cal = get_interpolated_calibration_for_angle(
                angle=angle,
                angles_cal=jai_calibration["angles"],
                logger=logger,
            )
            if not angle_cal:
                # Interpolation failed - no calibration available for this angle
                return False, None

            exposures = angle_cal.get("exposures_ms", {})
            gains = angle_cal.get("gains", {})
        else:
            # Simple mode - use same settings for all angles
            exposures = jai_calibration.get("exposures_ms", {})
            gains = jai_calibration.get("gains", {})

        if not exposures:
            if logger:
                logger.debug("No exposure data in JAI calibration")
            return False, None

        # Get base per-channel exposures from calibration
        base_exp_r = exposures.get("r", 50.0)
        base_exp_g = exposures.get("g", 50.0)
        base_exp_b = exposures.get("b", 50.0)

        # Calculate base exposure (mean of calibrated values)
        base_exposure = (base_exp_r + base_exp_g + base_exp_b) / 3.0

        # Apply scaling if provided (preserves color balance ratios)
        scale_applied = exposure_scale if exposure_scale is not None else 1.0
        exp_r = base_exp_r * scale_applied
        exp_g = base_exp_g * scale_applied
        exp_b = base_exp_b * scale_applied

        # Build exposure info for return value
        exposure_info = {
            "exposures_ms": {"r": exp_r, "g": exp_g, "b": exp_b},
            "base_exposure": base_exposure,
            "scale_applied": scale_applied,
        }

        # Extract gains (new format: unified_gain, analog_red, analog_blue)
        unified_gain = gains.get("unified_gain", 1.0)
        analog_red = gains.get("analog_red", None)
        analog_blue = gains.get("analog_blue", None)

        # Backward compatibility: if old r/g/b keys found, map them
        if analog_red is None and "r" in gains:
            analog_red = gains.get("r", 1.0)
            analog_blue = gains.get("b", 1.0)

        if analog_red is None:
            analog_red = 1.0
        if analog_blue is None:
            analog_blue = 1.0

        # Apply mode + exposures + gains atomically via Camera.apply_settings().
        # This stops streaming once (if needed), applies all settings, and avoids
        # partial-state windows between individual set_*() calls.
        hardware.camera.apply_settings(
            exposures={"r": exp_r, "g": exp_g, "b": exp_b},
            unified_gain=unified_gain,
            analog_red=analog_red,
            analog_blue=analog_blue,
            individual_exposure=True,
        )

        if logger:
            if scale_applied != 1.0:
                logger.info(
                    "Applied JAI calibration for angle %s: "
                    "R=%.1fms, G=%.1fms, B=%.1fms (scale=%.2fx) "
                    "| Gain: %.3f, aR=%.3f, aB=%.3f",
                    angle,
                    exp_r,
                    exp_g,
                    exp_b,
                    scale_applied,
                    unified_gain,
                    analog_red,
                    analog_blue,
                )
            else:
                logger.info(
                    "Applied JAI calibration for angle %s: "
                    "R=%.1fms, G=%.1fms, B=%.1fms "
                    "| Gain: %.3f, aR=%.3f, aB=%.3f",
                    angle,
                    exp_r,
                    exp_g,
                    exp_b,
                    unified_gain,
                    analog_red,
                    analog_blue,
                )

        return True, exposure_info

    except Exception as e:
        if logger:
            logger.warning(f"Failed to apply JAI calibration: {e}")
        return False, None


def load_and_apply_white_balance_settings(
    hardware: PycromanagerHardware,
    calibration_folder: str,
    detector: str,
    modality: str,
    objective: str,
    logger=None,
) -> bool:
    """
    Load and apply white balance calibration settings for JAI camera.

    Looks for white_balance_settings.yml in the calibration folder structure:
    {calibration_folder}/{detector}/{modality}/{objective}/white_balance_settings.yml

    Args:
        hardware: PycromanagerHardware instance
        calibration_folder: Base path for calibration data
        detector: Detector ID (e.g., "JAI")
        modality: Modality name (e.g., "ppm", "brightfield")
        objective: Objective ID (e.g., "20x")
        logger: Optional logger instance

    Returns:
        True if settings were loaded and applied, False otherwise
    """
    # Strict camera name check: only applies to exactly "JAICamera".
    # Unlike the other WB functions that check for "JAI" substring (which
    # would match hypothetical "JAI_Fusion" etc.), this function uses an
    # exact match because the white_balance_settings.yml file format is
    # tightly coupled to JAICameraProperties.apply_white_balance_settings()
    # Only applies to cameras with per-channel exposure (e.g. JAI 3-CCD).
    camera_name = hardware.get_camera_name()
    if not hardware.camera.supports_per_channel_exposure():
        if logger:
            logger.debug(
                f"White balance loading skipped - camera {camera_name} has no per-channel exposure"
            )
        return False

    try:
        # Build path to settings file
        wb_settings_path = (
            Path(calibration_folder)
            / detector
            / modality
            / objective
            / "white_balance_settings.yml"
        )

        if not wb_settings_path.exists():
            if logger:
                logger.info(f"No white balance settings found at {wb_settings_path}")
            return False

        # Load and apply settings via camera properties
        success = hardware.camera.properties.apply_white_balance_settings(str(wb_settings_path))

        if success and logger:
            logger.info(f"Applied white balance settings from {wb_settings_path}")

        return success

    except Exception as e:
        if logger:
            logger.warning(f"Failed to load white balance settings: {e}")
        return False


class _TileWritePool:
    """Bounded background thread pool for overlapping TIFF writes with hardware ops.

    Pending writes are drained at each autofocus check position, which runs every
    N tiles (N >= 1, enforced by af_n_tiles validation). This bounds the write
    queue to at most N tiles worth of images between drain points.

    During autofocus (1-5s of in-memory hardware ops), pending writes execute in
    parallel with full disk bandwidth, so drain() after AF is usually instant.
    """

    def __init__(self, max_workers: int = 2):
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="tile_io")
        self._pending: List[Future] = []
        self._failed_count = 0

    def submit(self, fn, *args, **kwargs):
        """Submit a write operation to the background pool."""
        future = self._executor.submit(fn, *args, **kwargs)
        self._pending.append(future)

    def drain(self, timeout_per_write: float = 30.0):
        """Wait for all pending writes to complete. Log errors but don't raise.

        Args:
            timeout_per_write: Seconds to wait per individual write before warning.

        Returns:
            Number of failed writes since last drain.
        """
        failed = 0
        for future in self._pending:
            try:
                future.result(timeout=timeout_per_write)
            except Exception as e:
                failed += 1
                self._failed_count += 1
                logger.error(f"Background TIFF write failed: {e}")
        self._pending.clear()
        return failed

    @property
    def pending_count(self) -> int:
        return len(self._pending)

    @property
    def total_failed(self) -> int:
        return self._failed_count

    def shutdown(self):
        """Drain remaining writes and shut down the pool."""
        if self._pending:
            logger.info(
                f"Shutting down write pool, draining {len(self._pending)} pending writes..."
            )
            self.drain(timeout_per_write=60.0)
        self._executor.shutdown(wait=True)


def log_timing(logger, operation_name, start_time):
    """Log elapsed time for an operation in milliseconds.

    Args:
        logger: Logger instance
        operation_name: Description of the operation
        start_time: Start time from time.perf_counter()

    Returns:
        Current time for use as next start_time
    """
    elapsed_ms = (time.perf_counter() - start_time) * 1000
    logger.debug(f"  [TIMING] {operation_name}: {elapsed_ms:.1f}ms")
    return time.perf_counter()


def write_acquisition_metadata(
    output_path, params, tile_measurements, sat_monitor, camera_settings=None
):
    """Write acquisition_metadata.json alongside tile data.

    Captures acquisition parameters, camera settings, autofocus config,
    timing summary, and software versions in a single structured file
    for FAIR-compliant metadata export.

    This is Phase 1 of the 4DN-BINA-OME metadata integration -- sidecar
    JSON alongside the stitched output. Failure here never blocks acquisition.

    Args:
        output_path: Path to the acquisition output directory
        params: The parsed acquisition parameters dict
        tile_measurements: List of per-tile measurement dicts
        sat_monitor: SaturationMonitor instance for summary stats
        camera_settings: Optional dict of per-angle camera settings
                        (exposures, gains) captured during acquisition
    """
    _log = logging.getLogger(__name__)
    try:
        from datetime import datetime, timezone
        import platform

        # --- Acquisition parameters ---
        acq_params = {
            "scan_type": params.get("scan_type"),
            "objective": params.get("objective"),
            "detector": params.get("detector"),
            "pixel_size_um": params.get("pixel_size"),
            "modality": params.get("modality"),
            "region_name": params.get("region_name"),
            "sample_label": params.get("sample_label"),
        }

        # Angles / channels
        if params.get("angles"):
            acq_params["angles_deg"] = params["angles"]
        if params.get("exposures"):
            acq_params["exposures_ms"] = params["exposures"]
        if params.get("channels_str"):
            acq_params["channels"] = params["channels_str"]
        if params.get("channel_exposures_str"):
            acq_params["channel_exposures_ms"] = params["channel_exposures_str"]

        # White balance
        acq_params["wb_mode"] = params.get("wb_mode", "off")
        # Which white balance the run used: the background profile's (white_balance.yml
        # in this folder) or, when absent, the scope-wide calibration.
        wb_folder = params.get("wb_folder")
        acq_params["wb_source"] = (
            str(Path(wb_folder) / PROFILE_WB_FILE)
            if wb_folder and (Path(wb_folder) / PROFILE_WB_FILE).is_file()
            else "scope-wide (imageprocessing YAML)"
        )
        acq_params["wb_enabled"] = params.get("white_balance_enabled", False)
        acq_params["wb_per_angle"] = params.get("white_balance_per_angle", False)

        # Background correction: what was asked for, and what was done. bg_correction_applied is
        # False when the folder or every file was missing and the run went uncorrected.
        acq_params["bg_correction_enabled"] = params.get("background_correction_enabled", False)
        acq_params["bg_correction_method"] = params.get("background_correction_method")
        # True when method 'none' asked for raw tiles: uncorrected on purpose, not by a failure.
        acq_params["bg_correction_raw_requested"] = bool(
            params.get("background_correction_raw_requested", False)
        )
        acq_params["bg_profile"] = params.get("background_profile")
        acq_params["bg_folder"] = params.get("background_folder")
        acq_params["bg_disabled_angles"] = params.get("background_disabled_angles", [])
        acq_params["bg_correction_applied"] = params.get("background_correction_applied", False)
        acq_params["bg_angles_loaded"] = params.get("background_angles_loaded", [])
        acq_params["bg_channels_loaded"] = params.get("background_channels_loaded", [])
        acq_params["flatfield_folder"] = params.get("flatfield_folder")
        acq_params["flatfield_loaded"] = params.get("flatfield_loaded", [])

        # Z-stack
        if params.get("z_stack"):
            acq_params["z_stack"] = {
                "enabled": True,
                "z_start_um": params.get("z_start"),
                "z_end_um": params.get("z_end"),
                "z_step_um": params.get("z_step"),
                "z_center_um": params.get("z_center"),
                "z_pixel_size_um": params.get("z_pixel_size_um"),
                "projection": params.get("z_projection"),
            }
        if int(params.get("n_timepoints", 1) or 1) > 1:
            acq_params["time_lapse"] = {
                "timepoints": int(params.get("n_timepoints", 1)),
                "interval_s": params.get("interval_seconds"),
                "projection": params.get("t_projection") or "none",
                "order": params.get("t_order") or "region",
            }

        # Processing pipeline
        acq_params["processing_pipeline"] = params.get("processing_pipeline")
        acq_params["save_raw"] = params.get("save_raw", False)

        # --- Autofocus config ---
        af_config = {
            "strategy": params.get("af_strategy"),
            "n_tiles": params.get("autofocus_tiles"),
            "n_steps": params.get("autofocus_steps"),
            "range_um": params.get("autofocus_range"),
        }

        # --- Camera settings (per-angle exposures/gains if available) ---
        camera_section = camera_settings if camera_settings else {}

        # --- Timing summary ---
        timing = {}
        if tile_measurements:
            all_times = [m["tile_time_ms"] for m in tile_measurements]
            af_tiles = [m for m in tile_measurements if m.get("af_performed")]
            non_af = [m for m in tile_measurements if not m.get("af_performed")]
            total_wall_s = sum(all_times) / 1000
            timing = {
                "total_tiles": len(all_times),
                "total_wall_time_s": round(total_wall_s, 1),
                "avg_tile_ms": round(sum(all_times) / len(all_times), 1),
                "avg_af_tile_ms": (
                    round(sum(m["tile_time_ms"] for m in af_tiles) / len(af_tiles), 1)
                    if af_tiles
                    else None
                ),
                "avg_non_af_tile_ms": (
                    round(sum(m["tile_time_ms"] for m in non_af) / len(non_af), 1)
                    if non_af
                    else None
                ),
                "af_tile_count": len(af_tiles),
                "tiles_per_hour": (
                    round(len(all_times) / (total_wall_s / 3600), 0) if total_wall_s > 0 else None
                ),
            }

        # --- AF quality summary ---
        af_summary = {}
        if tile_measurements:
            af_performed = [m for m in tile_measurements if m.get("af_performed")]
            af_failed = [m for m in tile_measurements if m.get("af_failed")]
            af_types = {}
            for m in tile_measurements:
                t = m.get("af_type", "none")
                af_types[t] = af_types.get(t, 0) + 1
            af_summary = {
                "total_af_events": len(af_performed),
                "af_failures": len(af_failed),
                "af_type_counts": af_types,
            }
            glass_skipped = af_types.get("skipped-glass", 0)
            if glass_skipped:
                af_summary["glass_tiles_skipped_by_wsi"] = glass_skipped
            # Drift statistics from sweep drift checks
            drifts = [
                m.get("af_drift_um") for m in tile_measurements if m.get("af_drift_um") is not None
            ]
            if drifts:
                af_summary["drift_um_min"] = round(min(drifts), 2)
                af_summary["drift_um_max"] = round(max(drifts), 2)
                af_summary["drift_um_mean"] = round(sum(drifts) / len(drifts), 2)

        # --- Saturation summary ---
        sat_section = {}
        try:
            sat_section = {
                "summary": sat_monitor.get_summary_string(),
            }
        except Exception:
            pass

        # --- Software versions ---
        versions = {}
        try:
            import microscope_command_server

            versions["microscope_command_server"] = getattr(
                microscope_command_server, "__version__", "unknown"
            )
        except Exception:
            pass
        try:
            import microscope_control

            versions["microscope_control"] = getattr(microscope_control, "__version__", "unknown")
        except Exception:
            pass
        try:
            import microscope_imageprocessing

            versions["microscope_imageprocessing"] = getattr(
                microscope_imageprocessing, "__version__", "unknown"
            )
        except Exception:
            pass
        versions["python"] = platform.python_version()

        # --- Assemble ---
        metadata = {
            "schema_version": "1.0",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "acquisition": acq_params,
            "autofocus": af_config,
            "autofocus_quality": af_summary,
            "camera_settings": camera_section,
            "timing": timing,
            "saturation": sat_section,
            "software_versions": versions,
        }
        if params.get("polscope_record"):
            metadata["polscope"] = params["polscope_record"]

        # Strip None values for cleaner output
        def strip_none(d):
            if isinstance(d, dict):
                return {k: strip_none(v) for k, v in d.items() if v is not None}
            if isinstance(d, list):
                return [strip_none(i) for i in d]
            return d

        metadata = strip_none(metadata)

        meta_path = output_path / "acquisition_metadata.json"
        with open(meta_path, "w") as f:
            json.dump(metadata, f, indent=2)
        _log.info("Wrote acquisition metadata to %s", meta_path)

    except Exception as e:
        _log.warning("Failed to write acquisition metadata (non-fatal): %s", e)


def apply_af_channel_state(ctx) -> bool:
    """Put the light path on the dedicated focus channel before autofocus.

    Without this, autofocus on a multi-channel modality runs under whatever channel
    the previous tile last applied -- so the focus frame's brightness and contrast
    depend on acquisition order rather than on anything chosen for focusing. With
    ``--af-channel`` the operator names one channel to focus on (typically the
    brightest with the most complete coverage) and, optionally, an exposure and
    intensity for it: focus frames do not need to be publication quality, so a
    shorter exposure than the imaging one keeps every focus attempt cheap.

    Nothing is restored afterwards: the per-tile acquisition loop applies each
    channel's own hardware state and exposure before it snaps, so the focus channel
    never leaks into an acquired image.

    Without ``--af-channel``, the acquisition's ``--focus-channel`` (the dialog's
    autofocus reference channel) is applied the same way at its own configured
    exposure. QPSC documents that the server does this, and until 2026-10-19 the
    flag was parsed and ignored: the first tile was focused under whatever light
    the profile switch left, which on a scope with a controllable lamp or LED is
    off, so the sweep scored read noise and fell back to manual focus.

    Returns True when the channel was applied, False when there is nothing to do
    (neither flag) or the channel could not be resolved.
    """
    ch_id = getattr(ctx, "af_channel", None)
    dedicated = bool(ch_id)
    if not ch_id:
        ch_id = getattr(ctx, "af_focus_channel", None)
    if not ch_id:
        return False

    logger = ctx.logger
    exposure = ctx.af_channel_exposure if dedicated else None
    plan = resolve_channel_plan(
        ctx.ppm_settings,
        ctx.params.get("scan_type", ""),
        [ch_id],
        [float(exposure)] if exposure and exposure > 0 else [],
        channel_intensity_overrides=(
            {ch_id: ctx.af_channel_intensity}
            if dedicated and ctx.af_channel_intensity is not None
            else None
        ),
    )
    if not plan:
        logger.warning(
            "Focus channel '%s' is not in this modality's channel library; "
            "autofocus will run on the currently applied channel instead",
            ch_id,
        )
        return False

    entry = plan[0]
    try:
        apply_channel_hardware_state(
            ctx.hardware, entry, logger, preset_cache=ctx.channel_preset_cache
        )
        exposure_ms = float(entry.get("exposure_ms") or 0)
        if exposure_ms > 0:
            ctx.hardware.set_exposure(exposure_ms)
        logger.info(
            "Autofocus on focus channel '%s' at %.2f ms",
            ch_id,
            exposure_ms,
        )
        return True
    except Exception as e:
        logger.error(
            "Could not apply focus channel '%s' (%s); autofocus will run on the "
            "currently applied channel instead",
            ch_id,
            e,
        )
        return False


def _prompts_operator(ctx) -> bool:
    """Whether a failed autofocus search may stop for the operator: only on_failure=manual."""
    from microscope_control.autofocus.strategies import StrategyFailureMode

    strategy = getattr(ctx, "af_strategy", None)
    return strategy is None or getattr(strategy, "on_failure", None) is StrategyFailureMode.MANUAL


def _autofocus_or_cancel(hardware, autofocus_kwargs: dict):
    """``hardware.autofocus``, with a client cancel ending the acquisition.

    Acquisition callers pass ``should_abort=ctx.is_cancelled``: the search then polls the
    client's cancel between Z steps, restores Z and raises ``AutofocusAborted``, which
    becomes the acquisition's own cancel. Without it a cancel waited for the search to
    finish, which with edge retries can take minutes (2026-11-11: a cancel during the
    focus survey went unanswered and the server was killed).
    """
    # Imported here: tests import this module with microscope_control mocked out.
    from microscope_control.hardware.base import AutofocusAborted

    try:
        return hardware.autofocus(**autofocus_kwargs)
    except AutofocusAborted as e:
        raise _AcquisitionCancelled("Cancelled during autofocus") from e
    except ValueError as e:
        # The search asked for a Z beyond the stage travel: that ends this search, not the
        # acquisition.
        if "out of range" not in str(e).lower():
            raise
        z = hardware.get_current_position().z
        return {
            "success": False,
            "message": f"search left the stage travel ({e})",
            "quality_score": 0.0,
            "peak_prominence": 0.0,
            "attempted_z": z,
            "at_bound": None,
            "out_of_range": True,
        }


def autofocus_with_manual_fallback(
    hardware: PycromanagerHardware,
    logger,
    request_manual_focus: Optional[Callable[[int], str]] = None,
    max_retries: int = 3,
    fallback_z: Optional[float] = None,
    outcome: Optional[dict] = None,
    prompt_operator: bool = True,
    z_band: Optional[ZBand] = None,
    **autofocus_kwargs,
):
    """
    Perform autofocus with manual focus fallback on failure.

    ``prompt_operator`` is the strategy's ``on_failure`` policy applied to a
    failed search: only ``manual`` asks the operator. With ``defer`` (the
    LC-PolScope default) a tile whose search finds no focus keeps the hint Z
    and is not recorded as focused, the same as a tile the tissue gate
    rejected. On 2026-10-26 an empty glass tile passed the gate, the search
    ran off the low edge, and the run stopped for three hours waiting at a
    dialog nobody had asked for.

    If autofocus fails (returns failure dict), prompts user for manual focus
    and retries. Shows dialog even on last attempt with retry button disabled.

    After manual focus completes, the stage XY position is restored to the
    original tile position (user may have moved XY to find tissue for focusing).

    Args:
        hardware: PycromanagerHardware instance
        logger: Logger instance
        request_manual_focus: Optional callback to request manual focus from user.
                             Callback receives retries_remaining (int) and returns
                             user choice: "retry", "skip", or "cancel".
                             If None, will raise exception on autofocus failure.
        max_retries: Maximum number of retry attempts after manual focus
        fallback_z: Z position to use when user skips (e.g., the Z-hint from
                    the tilt model). If None, uses the failed AF's attempted_z.
        outcome: Optional dict the caller passes in; set to ``{"skipped": True}``
                 when the returned Z is a fallback rather than a measured focus, so
                 the caller does not record it as one. A skipped tile that is
                 recorded spreads its unmeasured Z to every neighbour (slide 4,
                 2026-10-04). ``band_side`` is "low"/"high" when the focus lay
                 beyond that side of ``z_band``.
        z_band: The band the slide's reference points allow here, or None. The
                search is bounded to it (``z_bounds``); a focus it can only place
                at or beyond a band edge, or a search that left the stage travel,
                gives ``fallback_z`` without asking the operator.
        **autofocus_kwargs: Arguments to pass to hardware.autofocus(). Pass
                            ``edge_retries=N`` to enable transparent
                            peak-at-edge widen-and-shift retries inside the
                            hardware layer before this wrapper sees a failure.

    Returns:
        float: Best focus Z position on success

    Raises:
        RuntimeError: If user cancels acquisition or no callback provided
    """
    # Capture original XY position before any autofocus attempts
    # User may move XY during manual focus dialog to find tissue
    original_pos = hardware.get_current_position()
    original_x, original_y = original_pos.x, original_pos.y
    if outcome is not None:
        outcome["skipped"] = False

    # max_retries counts retries after a failed attempt, so 0 still means one attempt.
    # It used to mean none: range(0) never ran, and the function raised "retry loop
    # exited unexpectedly" -- every focus-survey point and the no-tissue initial AF
    # failed without ever focusing.
    if z_band is not None:
        autofocus_kwargs["z_bounds"] = z_band.bounds

    def _give_up(z: float, reason: str, side: Optional[str] = None) -> float:
        """Image at the fallback Z without asking; marked when it is the reference prediction."""
        if z_band is not None:
            z = z_band.clamp(z)
        hardware.move_to_position(Position(z=z))
        if outcome is not None:
            outcome["skipped"] = True
            outcome["band_side"] = side
        if z_band is not None:
            _mark_band_fallback(logger, z, z_band, reason)
        else:
            logger.warning("  Autofocus gave no usable focus (%s); keeping Z %.2f um", reason, z)
        return z

    attempts = max(1, max_retries)
    for attempt in range(attempts):
        result = _autofocus_or_cancel(hardware, autofocus_kwargs)

        # Check if autofocus succeeded (returns float) or failed (returns dict)
        if isinstance(result, float):
            side = z_band.side_of(result) if z_band is not None else None
            if side is not None:
                # A search that ignored its bounds: image at the fallback (the prediction).
                return _give_up(
                    fallback_z if fallback_z is not None else z_band.predicted_z,
                    f"focus at {result:.2f} um is beyond the band's {side} edge",
                    side,
                )
            return result
        elif isinstance(result, dict) and result.get("success") == False:
            # Autofocus failed with primary metric
            logger.warning(
                f"Autofocus failed (attempt {attempt + 1}/{max_retries}): {result['message']}"
            )
            logger.warning(
                f"  Quality score: {result['quality_score']:.2f}, "
                f"Prominence: {result['peak_prominence']:.2f}"
            )

            # Note: p98_p2 fallback and (optionally) peak-at-edge widen-shift
            # retries are handled inside hardware.autofocus() itself.

            give_up_z = fallback_z if fallback_z is not None else result["attempted_z"]
            if result.get("out_of_range"):
                return _give_up(give_up_z, "the search left the stage travel")
            at_bound = result.get("at_bound")
            if z_band is not None and at_bound in ("low", "high"):
                return _give_up(
                    give_up_z, f"the score was still rising at the band's {at_bound} edge", at_bound
                )

            if request_manual_focus is not None and not prompt_operator:
                skip_z = fallback_z if fallback_z is not None else result["attempted_z"]
                logger.warning(
                    "Autofocus found no focus here and the strategy's on_failure is not "
                    "'manual': keeping Z %.2f um (%s) and moving on without asking the operator",
                    skip_z,
                    "hint" if fallback_z is not None else "the failed search's best guess",
                )
                hardware.move_to_position(Position(z=skip_z))
                if outcome is not None:
                    outcome["skipped"] = True
                if z_band is not None:
                    _mark_band_fallback(logger, skip_z, z_band, "no focus peak")
                return skip_z
            if request_manual_focus is not None:
                # Always show dialog, even on last attempt
                retries_remaining = max(0, max_retries - attempt - 1)
                logger.info(
                    f"Requesting manual focus from user (retries remaining: {retries_remaining})..."
                )
                user_choice = request_manual_focus(retries_remaining)  # Pass retries info

                if user_choice == "skip":
                    # User chose to skip -- use fallback_z (hint from tilt model)
                    # if available, otherwise use the failed AF's attempted_z.
                    # The tilt model hint is usually much more accurate than a
                    # failed autofocus result.
                    if fallback_z is not None:
                        skip_z = fallback_z
                        logger.info(
                            f"Using fallback Z (hint): {skip_z:.2f} um "
                            f"(failed AF attempted: {result['attempted_z']:.2f} um)"
                        )
                        hardware.move_to_position(Position(z=skip_z))
                    else:
                        skip_z = result["attempted_z"]
                        logger.info(f"Using failed AF position: {skip_z:.2f} um (no fallback hint)")
                    current_pos = hardware.get_current_position()
                    if (
                        abs(current_pos.x - original_x) > 1.0
                        or abs(current_pos.y - original_y) > 1.0
                    ):
                        logger.info(
                            f"Restoring XY position after manual focus: "
                            f"({current_pos.x:.1f}, {current_pos.y:.1f}) -> ({original_x:.1f}, {original_y:.1f})"
                        )
                        restore_pos = Position(original_x, original_y, skip_z)
                        hardware.move_to_position(restore_pos)
                    logger.info("User chose to skip autofocus")
                    if outcome is not None:
                        outcome["skipped"] = True
                    if z_band is not None and fallback_z is not None:
                        _mark_band_fallback(logger, skip_z, z_band, "the operator skipped")
                    return skip_z
                elif user_choice == "cancel":
                    # User chose to cancel acquisition. Raise the sentinel the
                    # outer acquisition loop already catches so state transitions
                    # to CANCELLED (not FAILED). A plain RuntimeError would be
                    # caught by the generic `except Exception` and mapped to
                    # FAILED, which is semantically wrong and doesn't close the
                    # QuPath progress dialog the same way.
                    logger.warning("User cancelled acquisition during manual focus")
                    raise _AcquisitionCancelled("User cancelled acquisition during manual focus")
                elif user_choice == "retry":
                    if retries_remaining > 0:
                        # IMPORTANT: Run autofocus at CURRENT position (where user found tissue)
                        # BEFORE restoring XY. This ensures autofocus runs where there's tissue.
                        logger.info(
                            "Running autofocus at current position (where user found tissue)..."
                        )
                        retry_result = _autofocus_or_cancel(hardware, autofocus_kwargs)

                        if isinstance(retry_result, float):
                            # Autofocus succeeded at current position - restore XY with new Z
                            logger.info(
                                f"Autofocus succeeded at current position: Z={retry_result:.2f} um"
                            )
                            current_pos = hardware.get_current_position()
                            if (
                                abs(current_pos.x - original_x) > 1.0
                                or abs(current_pos.y - original_y) > 1.0
                            ):
                                logger.info(
                                    f"Restoring XY position: "
                                    f"({current_pos.x:.1f}, {current_pos.y:.1f}) -> ({original_x:.1f}, {original_y:.1f})"
                                )
                                # Position already imported at top of file (line 18)
                                restore_pos = Position(original_x, original_y, retry_result)
                                hardware.move_to_position(restore_pos)
                            return retry_result
                        else:
                            # Autofocus failed again - continue to next attempt
                            logger.warning(
                                f"Autofocus retry failed: {retry_result.get('message', 'unknown error')}"
                            )
                            continue
                    else:
                        # No retries left - shouldn't happen since button should be disabled
                        logger.warning(
                            "User chose retry but no retries remaining - using fallback Z"
                        )
                        if outcome is not None:
                            outcome["skipped"] = True
                        return fallback_z if fallback_z is not None else result["attempted_z"]
                else:
                    # Unknown choice - default to skip
                    logger.warning(f"Unknown user choice '{user_choice}' - using fallback Z")
                    if outcome is not None:
                        outcome["skipped"] = True
                    return fallback_z if fallback_z is not None else result["attempted_z"]
            else:
                # No callback provided, raise exception
                raise RuntimeError(
                    f"Autofocus failed: {result['message']}. "
                    f"Quality score: {result['quality_score']:.2f}, "
                    f"Prominence: {result['peak_prominence']:.2f}"
                )
        else:
            # Unexpected return type
            raise RuntimeError(f"Unexpected autofocus return value: {result}")

    # Should never reach here
    raise RuntimeError("Autofocus retry loop exited unexpectedly")


def _skip_fallback_z(ctx) -> Optional[float]:
    """Where a skipped autofocus leaves Z: the last accepted focus, else the request's hint.

    hint_z is fixed for the whole acquisition, so resetting to it after a failure hands
    the next tile the same value that just failed. The last accepted focus is a
    measurement from this acquisition, on this slide.
    """
    if ctx.last_accepted_af_z is not None:
        return ctx.last_accepted_af_z
    return ctx.hint_z


#: Full autofocus results beyond the band on one side, in a row, that stop a 2D run...
FRAME_SHIFT_CONSECUTIVE = 3
#: ...when each was at least this far (um) from the others.
FRAME_SHIFT_MIN_SEPARATION_UM = 1000.0


class ZFrameShiftSuspected(Exception):
    """Focus sits consistently off the slide's reference points: the Z frame probably moved."""


def _apply_z_reference(ctx) -> None:
    """Build ctx.z_reference and ctx.z_limit from the --z-reference / --z-limit flags."""
    points = ctx.params.get("z_reference")
    ctx.z_limit = ctx.params.get("z_limit")
    if not points:
        ctx.z_reference = None
        return
    settings = getattr(ctx, "z_band_settings", None)
    if settings is None:
        ctx.logger.warning(
            "Slide reference focus sent, but the Z band is off for this run: %s. Add the "
            "z_band section to autofocus_<scope>.yml to keep autofocus near the slide's focus.",
            getattr(ctx, "z_band_problem", None) or "no z_band settings",
        )
        ctx.z_reference = None
        return
    ctx.z_reference = ZReference(points, settings)
    info = ctx.z_reference.describe()
    ctx.logger.info(
        "Slide reference focus: %d point(s), predicted by %s%s; insert Z limit %s. Every "
        "autofocus stays in the band around the prediction.",
        info["points"],
        info["model"],
        f" (fit sigma {info['sigma_um']:.2f} um)" if info["sigma_um"] is not None else "",
        f"{ctx.z_limit:.2f} um" if ctx.z_limit is not None else "not sent",
    )


def _tile_z_band(ctx, x: float, y: float) -> Optional[ZBand]:
    """The Z band autofocus may use at ``(x, y)``, or None without a reference."""
    if not isinstance(getattr(ctx, "z_reference", None), ZReference):
        return None
    stage_low, stage_high = stage_z_limits(ctx.ppm_settings)
    band = ctx.z_reference.band_at(
        x,
        y,
        float(ctx.af_search_range or 0.0),
        stage_low=stage_low,
        stage_high=stage_high,
        insert_z_limit=ctx.z_limit,
        retract_sign=resolve_retract_sign(ctx.ppm_settings),
    )
    if band.empty:
        ctx.logger.warning(
            "The stage and insert limits exclude the whole focus band at X=%.0f Y=%.0f "
            "(predicted %.2f um); holding at %.2f um",
            x,
            y,
            band.raw_predicted_z,
            band.predicted_z,
        )
    return band


def _clamp_into_band(logger, z: float, band: Optional[ZBand], what: str) -> float:
    """``z`` moved into the band (unchanged without one), logged when it moves."""
    if band is None or band.side_of(z) is None:
        return z
    clamped = band.clamp(z)
    logger.warning(
        "  %s Z %.2f um is outside the band the slide's reference points allow "
        "[%.2f, %.2f] um; starting at %.2f um instead",
        what,
        z,
        band.low,
        band.high,
        clamped,
    )
    return clamped


def _frame_shift_check_applies(ctx) -> bool:
    """Only a standard 2D tiled acquisition with a reference: never Z-stacks or time-lapse."""
    return (
        isinstance(getattr(ctx, "z_reference", None), ZReference)
        and not ctx.z_stack_enabled
        and int(ctx.n_timepoints or 1) <= 1
    )


def _note_band_evidence(ctx, x: float, y: float, band: Optional[ZBand], outcome: dict, z) -> None:
    """Count one full autofocus toward a suspected Z-frame shift; raise when it is consistent.

    A result is evidence when the search was stopped at one side of the band (``band_side``
    in the outcome) or measured a focus more than half the band's half-width from the
    prediction. ``FRAME_SHIFT_CONSECUTIVE`` such results in a row, on the same side, each at
    least ``FRAME_SHIFT_MIN_SEPARATION_UM`` from the others, with their measured offsets
    agreeing within one half-width, cannot be a tissue fold or one false peak: the whole
    slide reads off its reference points by one amount, which is what a stage re-zeroed
    since the reference was measured (a power cycle) looks like. Any other full autofocus
    result breaks the run; one closer than the separation to an earlier piece of evidence
    neither counts nor breaks it. Stack and time-lapse runs are never stopped.
    """
    if band is None or not _frame_shift_check_applies(ctx):
        return
    streak = ctx.z_frame_evidence
    offset = None
    if outcome.get("skipped"):
        side = outcome.get("band_side")
    elif z is None:
        side = None
    else:
        offset = float(z) - band.raw_predicted_z
        side = None
        if abs(offset) > band.half_width_um / 2.0:
            side = "high" if offset > 0 else "low"
    if side is None:
        streak.clear()
        return
    if streak and streak[0]["side"] != side:
        streak.clear()
    if offset is not None:
        offsets = [e["offset"] for e in streak if e["offset"] is not None] + [offset]
        if max(offsets) - min(offsets) > band.half_width_um:
            streak.clear()
    if any(np.hypot(e["x"] - x, e["y"] - y) < FRAME_SHIFT_MIN_SEPARATION_UM for e in streak):
        return
    streak.append(
        {"x": x, "y": y, "side": side, "offset": offset, "z": z, "predicted": band.predicted_z}
    )
    ctx.logger.warning(
        "  Focus beyond the %s side of the reference band at X=%.0f Y=%.0f (%d of %d in a row)",
        side,
        x,
        y,
        len(streak),
        FRAME_SHIFT_CONSECUTIVE,
    )
    if len(streak) >= FRAME_SHIFT_CONSECUTIVE:
        seen = "; ".join(
            "X=%.0f Y=%.0f: %s (predicted %.1f um)"
            % (
                e["x"],
                e["y"],
                (
                    "focus at %.1f um" % e["z"]
                    if e["offset"] is not None
                    else "no focus inside the band, score still rising at its %s edge" % side
                ),
                e["predicted"],
            )
            for e in streak
        )
        raise ZFrameShiftSuspected(
            f"Stopped: autofocus found the focus {'below' if side == 'low' else 'above'} the "
            f"range this slide's reference focus points allow at {len(streak)} places in a row, "
            f"at least {FRAME_SHIFT_MIN_SEPARATION_UM / 1000.0:.0f} mm apart ({seen}). The "
            "stage's Z position has probably shifted since the slide was set up - the stage "
            "was likely re-zeroed, for example by a power cycle. Set the slide up again so its "
            "reference focus is re-measured, then restart the acquisition."
        )


def _mark_band_fallback(logger, z: float, band: ZBand, reason: str) -> None:
    """Log and trace a tile imaged at the reference prediction instead of a measured focus."""
    logger.warning(
        "  Autofocus found no focus inside the band [%.2f, %.2f] um (%s); imaging at Z %.2f um, "
        "predicted from the slide's reference points (%s), not a measured focus",
        band.low,
        band.high,
        reason,
        z,
        band.source,
    )
    AF_EVENTS.note(
        "fallback",
        z=z,
        reason=reason,
        source="reference " + band.source,
        band_low=band.low,
        band_high=band.high,
    )


def calculate_luminance_gain(r, g, b):
    """Calculate luminance-based gain from RGB values."""
    return 0.299 * r + 0.587 * g + 0.114 * b


def _merge_device_property_overrides(
    library_props: List[Dict[str, Any]],
    override_props: Any,
) -> List[Dict[str, Any]]:
    """Merges profile-level device_properties overrides into a channel's library
    device_properties list. Match semantics parallel the Java side
    (MicroscopeConfigManager.mergeDevicePropertyOverrides):

    - Match by (device, property) tuple
    - If match found: replace value in place (preserving list order)
    - If no match: append to the end

    Returns a new list if any overrides were applied, or the original list if
    the override list is empty / malformed.
    """
    if not isinstance(override_props, list) or not override_props:
        return list(library_props)
    merged: List[Dict[str, Any]] = [dict(p) for p in library_props]
    for entry in override_props:
        if not isinstance(entry, dict):
            continue
        device = entry.get("device")
        prop = entry.get("property")
        value = entry.get("value")
        if device is None or prop is None or value is None:
            logger.warning(
                "device_properties override has missing device/property/value; skipping: %s",
                entry,
            )
            continue
        match_idx = None
        for i, existing in enumerate(merged):
            if existing.get("device") == device and existing.get("property") == prop:
                match_idx = i
                break
        if match_idx is not None:
            merged[match_idx] = {"device": device, "property": prop, "value": value}
        else:
            merged.append({"device": device, "property": prop, "value": value})
    return merged


def resolve_channel_plan(
    ppm_settings: Dict[str, Any],
    scan_type: str,
    channel_ids: List[str],
    channel_exposures: List[float],
    channel_intensity_overrides: Optional[Dict[str, float]] = None,
) -> List[Dict[str, Any]]:
    """Resolve the per-channel acquisition plan for a widefield IF tile.

    For each requested channel id, looks up the channel definition in
    ``modalities.<modality>.channels`` (keyed off the acquisition profile's
    ``modality`` field) and returns a plan dict containing the id, exposure,
    mm_setup_presets, and device_properties. Channels not found in the YAML
    are skipped with a warning.

    Profile-level ``channel_overrides.<id>.device_properties`` are merged into
    the library entry here so that per-objective tuning (e.g. BF_IF_10x
    overriding DiaLamp intensity) lands before the hardware state is applied.
    Exposure overrides are typically passed in already-resolved via the
    ``channel_exposures`` argument (Java-side merge), but the channel library
    default is also used as a fallback when the list is shorter than ``channel_ids``.

    The design is intentionally vendor-agnostic: everything is driven by
    Micro-Manager primitives (ConfigGroup presets, device property writes),
    so the same code path supports any multi-channel illumination hardware.
    """
    if not channel_ids:
        return []

    # Resolve modality from scan_type via acquisition_profiles.
    profile_key = None
    acq_profiles = (ppm_settings or {}).get("acquisition_profiles", {}) or {}
    if scan_type in acq_profiles:
        profile_key = scan_type
    else:
        # The Java side may append a counter suffix like "_1"; try stripping it.
        base = "_".join(scan_type.split("_")[:-1]) if "_" in scan_type else scan_type
        if base in acq_profiles:
            profile_key = base
    modality_name = None
    profile_overrides: Dict[str, Dict[str, Any]] = {}
    if profile_key is not None:
        profile_cfg = acq_profiles[profile_key] or {}
        modality_name = profile_cfg.get("modality")
        raw_overrides = profile_cfg.get("channel_overrides") or {}
        if isinstance(raw_overrides, dict):
            profile_overrides = raw_overrides
    if not modality_name:
        return []

    modalities = (ppm_settings or {}).get("modalities", {}) or {}
    modality_cfg = modalities.get(modality_name, {}) or {}
    library = modality_cfg.get("channels", []) or []
    by_id: Dict[str, Dict[str, Any]] = {}
    for entry in library:
        if isinstance(entry, dict) and entry.get("id"):
            by_id[entry["id"]] = entry

    # Zip ids with exposures, falling back to the library default when the
    # --channel-exposures list is shorter than --channels.
    plan: List[Dict[str, Any]] = []
    runtime_overrides = channel_intensity_overrides or {}
    for i, cid in enumerate(channel_ids):
        entry = by_id.get(cid)
        if entry is None:
            continue  # unknown channel id
        exposure_ms = (
            channel_exposures[i]
            if i < len(channel_exposures) and channel_exposures[i] > 0
            else float(entry.get("exposure_ms", 0) or 0)
        )
        # Apply profile-level device_properties overrides for this channel.
        library_props = entry.get("device_properties", []) or []
        channel_override = profile_overrides.get(cid, {}) or {}
        merged_props = _merge_device_property_overrides(
            library_props, channel_override.get("device_properties")
        )

        # Runtime per-channel intensity override from --channel-intensities.
        # Looks up the channel's intensity_property pointer in the YAML and
        # replaces the matching (device, property) entry in merged_props with
        # the override value. Falls back to append if the library didn't
        # already include that pair. Missing intensity_property => warn and
        # ignore the override (the channel has no declared intensity knob).
        if cid in runtime_overrides:
            override_value = runtime_overrides[cid]
            intensity_ref = entry.get("intensity_property") or {}
            ip_device = intensity_ref.get("device") if isinstance(intensity_ref, dict) else None
            ip_property = intensity_ref.get("property") if isinstance(intensity_ref, dict) else None
            if ip_device and ip_property:
                merged_props = list(merged_props)  # defensive copy
                replaced = False
                for idx, prop in enumerate(merged_props):
                    if (
                        isinstance(prop, dict)
                        and prop.get("device") == ip_device
                        and prop.get("property") == ip_property
                    ):
                        merged_props[idx] = {
                            "device": ip_device,
                            "property": ip_property,
                            "value": str(override_value),
                        }
                        replaced = True
                        break
                if not replaced:
                    merged_props.append(
                        {
                            "device": ip_device,
                            "property": ip_property,
                            "value": str(override_value),
                        }
                    )
            else:
                logger.warning(
                    "Channel '%s' received runtime intensity override %s but has no "
                    "intensity_property declared in the YAML; ignoring override",
                    cid,
                    override_value,
                )

        plan.append(
            {
                "id": cid,
                "display_name": entry.get("display_name", cid),
                "exposure_ms": exposure_ms,
                "mm_setup_presets": entry.get("mm_setup_presets", []) or [],
                "device_properties": merged_props,
                "settle_ms": entry.get("settle_ms"),
            }
        )
    return plan


def apply_channel_hardware_state(
    hardware,
    channel_plan_entry: Dict[str, Any],
    logger_: logging.Logger,
    preset_cache: Optional[Dict[str, str]] = None,
) -> None:
    """Apply one channel's Micro-Manager state before snapping.

    Applies ``mm_setup_presets`` via ``core.set_config(group, preset)`` then
    ``device_properties`` via ``core.set_property(device, property, value)``.
    After each batch, waits for the affected devices to report "not busy" so
    rapid back-to-back channel transitions can't race the snap. An optional
    ``settle_ms`` field on the channel entry adds a dumb sleep fallback for
    hardware whose ``isBusy()`` reports complete too early (some filter
    turrets, reflector wheels, serial LED controllers).

    When ``preset_cache`` is a dict, it is used as a memoization table keyed
    by ConfigGroup name. If a preset request matches the last-applied value
    for that group, the ``set_config`` + ``wait_for_config`` pair is skipped
    entirely. On OWS3 every channel targets the same Filter Turret preset, so
    caching saves ~300-600 ms per channel per tile. The caller owns the cache
    lifetime -- reset the dict between acquisitions.

    Both primitives are generic Micro-Manager -- no vendor-specific knowledge.
    """
    core = getattr(hardware, "core", None)
    if core is None:
        logger_.warning("Hardware has no .core attribute; cannot apply channel state")
        return

    # Pycromanager's MMCore wrapper exposes Python-idiomatic snake_case method
    # names (set_config, set_property, wait_for_config, wait_for_device), NOT
    # the Java camelCase (setConfig, setProperty, waitForConfig, waitForDevice).
    # The first dryrun used camelCase and every preset / property write silently
    # raised AttributeError and got caught by the warning handler, so the DLED
    # was never actually switched between channels -- every tile captured the
    # same hardware state and looked like "only one channel was collected".
    for preset in channel_plan_entry.get("mm_setup_presets", []) or []:
        if not isinstance(preset, dict):
            continue
        group = preset.get("group")
        preset_name = preset.get("preset")
        if not (group and preset_name):
            continue
        group_str = str(group)
        preset_str = str(preset_name)
        # Skip the MMCore roundtrip if we just applied this exact preset
        # for the same group. Cache lifetime is owned by the caller.
        if preset_cache is not None and preset_cache.get(group_str) == preset_str:
            continue
        try:
            core.set_config(group_str, preset_str)
            core.wait_for_config(group_str, preset_str)
            if preset_cache is not None:
                preset_cache[group_str] = preset_str
        except Exception as e:
            logger_.warning("Failed to apply channel preset %s=%s: %s", group, preset_name, e)
            continue

    property_devices: set = set()
    for prop in channel_plan_entry.get("device_properties", []) or []:
        if not isinstance(prop, dict):
            continue
        device = prop.get("device")
        property_name = prop.get("property")
        value = prop.get("value")
        if not (device and property_name and value is not None):
            continue
        try:
            core.set_property(str(device), str(property_name), str(value))
            property_devices.add(str(device))
        except Exception as e:
            logger_.warning(
                "Failed to set channel property %s.%s=%s: %s",
                device,
                property_name,
                value,
                e,
            )

    # Wait for each touched device to idle. Back-to-back set_property calls on
    # CoolLED/DLED/Lumencor can outrun the serial-command settle so the camera
    # integrates before the intensity is actually applied. wait_for_device is
    # always safe -- it no-ops on devices that don't implement isBusy().
    for dev in property_devices:
        try:
            core.wait_for_device(dev)
        except Exception as e:
            logger_.debug("wait_for_device(%s) raised (non-fatal): %s", dev, e)

    # Optional dumb-sleep fallback for hardware whose isBusy() reports early.
    settle_ms = channel_plan_entry.get("settle_ms")
    if isinstance(settle_ms, (int, float)) and settle_ms > 0:
        time.sleep(float(settle_ms) / 1000.0)


def parse_angles_exposures(angles_str, exposures_str=None) -> Tuple[List[float], List[int]]:
    """Parse angle and exposure strings from various formats."""
    angles: List[float] = []
    exposures: List[int] = []

    # Parse angles
    if isinstance(angles_str, list):
        angles = angles_str
    elif isinstance(angles_str, str):
        angles_str = angles_str.strip("()")
        if "," in angles_str:
            angles = [float(x.strip()) for x in angles_str.split(",")]
        elif angles_str:
            angles = [float(x) for x in angles_str.split()]

    # Parse exposures if provided
    if exposures_str:
        if isinstance(exposures_str, list):
            exposures = exposures_str
        elif isinstance(exposures_str, str):
            exposures_str = exposures_str.strip("()")
            if "," in exposures_str:
                exposures = [float(x.strip()) for x in exposures_str.split(",")]
            elif exposures_str:
                exposures = [float(x) for x in exposures_str.split()]

    # Default exposures if not provided
    if not exposures and angles:
        for angle in angles:
            if angle == 90.0:
                exposures.append(10.0)
            elif angle == 0.0:
                exposures.append(800.0)
            else:
                exposures.append(500.0)

    return angles, exposures


def parse_acquisition_message(message: str) -> dict:
    """Parse acquisition message in flag-based format."""
    # Remove END_MARKER if present
    message = message.replace(" " + END_MARKER, "").replace(END_MARKER, "").strip()

    # Parse flag-based format
    if "--" in message:
        # Parse flag-based format
        params = {}

        # Split by spaces but preserve quoted strings
        try:
            # For Windows compatibility, temporarily replace backslashes
            temp_message = message.replace("\\", "|||BACKSLASH|||")
            parts = shlex.split(temp_message)
            # Restore backslashes
            parts = [part.replace("|||BACKSLASH|||", "\\") for part in parts]
        except Exception:
            # Fallback to simple split if shlex fails
            parts = message.split()

        i = 0
        while i < len(parts):
            if parts[i] == "--yaml" and i + 1 < len(parts):
                params["yaml_file_path"] = parts[i + 1]
                i += 2
            elif parts[i] == "--projects" and i + 1 < len(parts):
                params["projects_folder_path"] = parts[i + 1]
                i += 2
            elif parts[i] == "--sample" and i + 1 < len(parts):
                params["sample_label"] = parts[i + 1]
                i += 2
            elif parts[i] == "--scan-type" and i + 1 < len(parts):
                params["scan_type"] = parts[i + 1]
                i += 2
            elif parts[i] == "--region" and i + 1 < len(parts):
                params["region_name"] = parts[i + 1]
                i += 2
            elif parts[i] == "--angles" and i + 1 < len(parts):
                params["angles_str"] = parts[i + 1]
                i += 2
            elif parts[i] == "--exposures" and i + 1 < len(parts):
                params["exposures_str"] = parts[i + 1]
                i += 2
            elif parts[i] == "--channels" and i + 1 < len(parts):
                params["channels_str"] = parts[i + 1]
                i += 2
            elif parts[i] == "--channel-exposures" and i + 1 < len(parts):
                params["channel_exposures_str"] = parts[i + 1]
                i += 2
            elif parts[i] == "--channel-intensities" and i + 1 < len(parts):
                params["channel_intensities_str"] = parts[i + 1]
                i += 2
            elif parts[i] == "--focus-channel" and i + 1 < len(parts):
                params["focus_channel"] = parts[i + 1]
                i += 2
            # Dedicated focus channel: autofocus runs on THIS channel's light path,
            # at its own exposure/intensity, instead of whatever channel the previous
            # tile happened to leave applied. Opt-in -- absent these flags, autofocus
            # behaviour is unchanged.
            elif parts[i] == "--af-channel" and i + 1 < len(parts):
                params["af_channel"] = parts[i + 1]
                i += 2
            elif parts[i] == "--af-channel-exposure" and i + 1 < len(parts):
                try:
                    params["af_channel_exposure"] = float(parts[i + 1])
                except ValueError:
                    logger.warning("Ignoring non-numeric --af-channel-exposure %r", parts[i + 1])
                i += 2
            elif parts[i] == "--af-channel-intensity" and i + 1 < len(parts):
                try:
                    params["af_channel_intensity"] = float(parts[i + 1])
                except ValueError:
                    logger.warning("Ignoring non-numeric --af-channel-intensity %r", parts[i + 1])
                i += 2
            elif parts[i] == "--af-strategy" and i + 1 < len(parts):
                params["af_strategy"] = parts[i + 1]
                i += 2
            elif parts[i] == "--bg-correction" and i + 1 < len(parts):
                params["background_correction_enabled"] = parts[i + 1].lower() == "true"
                i += 2
            elif parts[i] == "--bg-method" and i + 1 < len(parts):
                params["background_correction_method"] = parts[i + 1]
                i += 2
            elif parts[i] == "--bg-folder" and i + 1 < len(parts):
                params["background_folder"] = parts[i + 1]
                i += 2
            elif parts[i] == "--bg-profile" and i + 1 < len(parts):
                # The background profile QPSC resolved --bg-folder under; recorded, never resolved here.
                params["background_profile"] = parts[i + 1]
                i += 2
            elif parts[i] == "--flatfield-folder" and i + 1 < len(parts):
                params["flatfield_folder"] = parts[i + 1]
                i += 2
            elif parts[i] == "--bg-disabled-angles" and i + 1 < len(parts):
                params["background_disabled_angles_str"] = parts[i + 1]
                i += 2
            elif parts[i] == "--wb-mode" and i + 1 < len(parts):
                params["wb_mode"] = parts[i + 1].lower()
                i += 2
            elif parts[i] == "--wb-folder" and i + 1 < len(parts):
                # The background profile's folder for this WB mode: its
                # white_balance.yml is used instead of the scope-wide calibration.
                params["wb_folder"] = parts[i + 1]
                i += 2
            elif parts[i] == "--white-balance" and i + 1 < len(parts):
                params["white_balance_enabled"] = parts[i + 1].lower() == "true"
                i += 2
            elif parts[i] == "--wb-per-angle" and i + 1 < len(parts):
                params["white_balance_per_angle"] = parts[i + 1].lower() == "true"
                i += 2
            elif parts[i] == "--objective" and i + 1 < len(parts):
                params["objective"] = parts[i + 1]
                i += 2
            elif parts[i] == "--detector" and i + 1 < len(parts):
                params["detector"] = parts[i + 1]
                i += 2
            elif parts[i] == "--pixel-size" and i + 1 < len(parts):
                params["pixel_size"] = float(parts[i + 1])
                i += 2
            elif parts[i] == "--af-tiles" and i + 1 < len(parts):
                params["autofocus_tiles"] = int(parts[i + 1])
                i += 2
            elif parts[i] == "--af-steps" and i + 1 < len(parts):
                params["autofocus_steps"] = int(parts[i + 1])
                i += 2
            elif parts[i] == "--af-range" and i + 1 < len(parts):
                params["autofocus_range"] = float(parts[i + 1])
                i += 2
            elif parts[i] == "--af-disabled":
                params["af_disabled"] = True
                i += 1
            elif parts[i] == "--batch-acquire":
                # One slide of a multi-slide batch. Only changes where the stage is
                # parked at the end; see _cleanup_acquisition.
                params["batch_acquire"] = True
                i += 1
            elif parts[i] == "--af-skip-initial":
                params["af_skip_initial"] = True
                i += 1
            elif parts[i] == "--af-benchmark":
                params["af_benchmark"] = True
                i += 1
            elif parts[i] == "--bg-drift" and i + 1 < len(parts):
                # LC-PolScope background drift correction for this run: on | off. Absent means
                # the YAML block decides, so an older client keeps the previous behavior.
                value = parts[i + 1].lower()
                if value in ("on", "off"):
                    params["bg_drift"] = value == "on"
                else:
                    logger.warning("Ignoring --bg-drift %r; expected on or off", parts[i + 1])
                i += 2
            elif parts[i] == "--bg-drift-interval-min" and i + 1 < len(parts):
                try:
                    params["bg_drift_interval_min"] = float(parts[i + 1])
                except ValueError:
                    logger.warning("Ignoring non-numeric --bg-drift-interval-min %r", parts[i + 1])
                i += 2
            elif parts[i] == "--focus-surface" and i + 1 < len(parts):
                # off | observe | enforce. Absent means off, so a client that knows
                # nothing about this gets exactly the previous behaviour.
                params["focus_surface_mode"] = parts[i + 1]
                i += 2
            elif parts[i] == "--focus-survey" and i + 1 < len(parts):
                # How many focus points to measure BEFORE the tile loop. 0 = none.
                params["focus_survey_points"] = int(parts[i + 1])
                i += 2
            elif parts[i] == "--focus-survey-tiles" and i + 1 < len(parts):
                # Comma-separated tile indices to survey, chosen by the client from
                # the macro image (tissue content plus geometric spread). Without
                # this the server spreads its own points over the tile positions and
                # relies on the per-point tissue check to skip the empty ones.
                params["focus_survey_tiles"] = [
                    int(tok) for tok in parts[i + 1].split(",") if tok.strip()
                ]
                i += 2
            elif parts[i] == "--save-raw" and i + 1 < len(parts):
                params["save_raw"] = parts[i + 1].lower() == "true"
                i += 2
            elif parts[i] == "--processing" and i + 1 < len(parts):
                params["processing_pipeline"] = parts[i + 1]
                i += 2
            elif parts[i] == "--hint-z" and i + 1 < len(parts):
                params["hint_z"] = float(parts[i + 1])
                i += 2
            elif parts[i] == "--z-reference" and i + 1 < len(parts):
                # The slide's setup focus points, "x,y,z;x,y,z;..." in stage um.
                params["z_reference"] = parse_z_reference(parts[i + 1])
                i += 2
            elif parts[i] == "--z-limit" and i + 1 < len(parts):
                # The insert's sample-side Z limit, as on STRMAFZ.
                params["z_limit"] = float(parts[i + 1])
                i += 2
            elif parts[i] == "--safe-z" and i + 1 < len(parts):
                # The safe Z QPSC resolved for the mounted insert and modality; it falls
                # back to the scope-level stage.safe_z_um, which is all the YAML alone gives.
                params["safe_z"] = float(parts[i + 1])
                i += 2
            elif parts[i] == "--preferred-af-tile" and i + 1 < len(parts):
                params["preferred_af_tile"] = int(parts[i + 1])
                i += 2
            elif parts[i] == "--af-tissue-tiles" and i + 1 < len(parts):
                # The autofocus allow-list: every tile the client's macro image shows
                # holding tissue (TileConfiguration order). No focus search ever starts
                # outside it. "none" means the client scored the region and nothing
                # qualified; absent means unscored, which keeps distance-only planning.
                raw = parts[i + 1].strip()
                params["af_tissue_scored"] = True
                params["af_tissue_tiles"] = (
                    []
                    if raw.lower() == "none"
                    else [int(tok) for tok in raw.split(",") if tok.strip()]
                )
                i += 2
            elif parts[i] == "--z-stack":
                params["z_stack"] = True
                i += 1
            elif parts[i] == "--z-start" and i + 1 < len(parts):
                params["z_start"] = float(parts[i + 1])
                i += 2
            elif parts[i] == "--z-end" and i + 1 < len(parts):
                params["z_end"] = float(parts[i + 1])
                i += 2
            elif parts[i] == "--z-step" and i + 1 < len(parts):
                params["z_step"] = float(parts[i + 1])
                i += 2
            elif parts[i] == "--z-center" and i + 1 < len(parts):
                params["z_center"] = float(parts[i + 1])
                i += 2
            elif parts[i] == "--z-pixel-size" and i + 1 < len(parts):
                params["z_pixel_size_um"] = float(parts[i + 1])
                i += 2
            elif parts[i] == "--z-projection" and i + 1 < len(parts):
                params["z_projection"] = parts[i + 1]
                i += 2
            elif parts[i] == "--t-projection" and i + 1 < len(parts):
                # Reduce a time-lapse's timepoints to one image per tile:
                # mean, max, min, sum or std. Absent or "none": keep every timepoint.
                params["t_projection"] = parts[i + 1].lower()
                i += 2
            elif parts[i] == "--t-order" and i + 1 < len(parts):
                # Where the timepoint loop sits: "region" (every timepoint visits every
                # position), "position" (each position runs all its timepoints before the
                # next) or "plane" (each Z plane of a position runs all its timepoints).
                params["t_order"] = parts[i + 1].lower()
                i += 2
            # EDF tuning. Only meaningful with --z-projection edf; ignored
            # otherwise, since the other projections have nothing to tune.
            elif parts[i] == "--edf-metric" and i + 1 < len(parts):
                params["edf_metric"] = parts[i + 1]
                i += 2
            elif parts[i] == "--edf-window" and i + 1 < len(parts):
                params["edf_window"] = int(parts[i + 1])
                i += 2
            elif parts[i] == "--edf-index-smooth" and i + 1 < len(parts):
                params["edf_index_smooth"] = int(parts[i + 1])
                i += 2
            elif parts[i] == "--inner-axis" and i + 1 < len(parts):
                # Loop nesting axis for the per-tile snap loop. Allowed values:
                #   'z'       -- z is the inner loop (current widefield default,
                #                outer iterates channels). Also the natural choice
                #                for PPM when speed > registration: outer iterates
                #                angles, fewer rotation-stage moves per tile.
                #   'channel' -- channel is the inner loop (drift-tolerant widefield
                #                mode: re-image every channel at each z plane).
                #   'angle'   -- angle is the inner loop (current PPM default).
                # Per-modality defaults are applied below if the flag is omitted.
                raw = parts[i + 1].strip().lower()
                if raw not in ("z", "channel", "angle"):
                    logger.warning(
                        "Unknown --inner-axis value %r; falling back to per-modality default",
                        raw,
                    )
                    raw = None
                params["inner_axis"] = raw
                i += 2
            # LSM / multiphoton flags
            elif parts[i] == "--laser-power" and i + 1 < len(parts):
                params["laser_power"] = float(parts[i + 1])
                i += 2
            elif parts[i] == "--laser-wavelength" and i + 1 < len(parts):
                params["laser_wavelength"] = int(parts[i + 1])
                i += 2
            elif parts[i] == "--dwell-time" and i + 1 < len(parts):
                params["dwell_time"] = float(parts[i + 1])
                i += 2
            elif parts[i] == "--averaging" and i + 1 < len(parts):
                params["averaging"] = int(parts[i + 1])
                i += 2
            elif parts[i] == "--display-colormap" and i + 1 < len(parts):
                # LC-PolScope: the orientation colour image's map for this run, chosen in the
                # acquisition dialog; overrides reconstruction.display_colormap.
                params["display_colormap"] = parts[i + 1]
                i += 2
            elif parts[i] == "--display-ceiling-nm" and i + 1 < len(parts):
                # LC-PolScope: the retardance shown at full brightness in the orientation
                # colour image for this run (the dialog's "Full brightness at"); overrides
                # reconstruction.display_retardance_ceiling_nm. Display only.
                try:
                    ceiling = float(parts[i + 1])
                except ValueError:
                    ceiling = float("nan")
                if 0 < ceiling < float("inf"):
                    params["display_ceiling_nm"] = ceiling
                else:
                    logger.warning(
                        "Ignoring --display-ceiling-nm %r; it must be a number above 0",
                        parts[i + 1],
                    )
                i += 2
            elif parts[i] == "--biref-min-intensity" and i + 1 < len(parts):
                params["biref_min_intensity"] = int(parts[i + 1])
                i += 2
            elif parts[i] == "--ppm-high-bit-depth" and i + 1 < len(parts):
                # Opt-in: capture PPM angle frames at the camera's higher-bit
                # PixelFormat so the (already 16-bit) birefringence is computed
                # from high-precision inputs instead of 8-bit. Absent/false ->
                # today's 8-bit path, byte-identical.
                params["ppm_high_bit_depth"] = parts[i + 1].lower() == "true"
                i += 2
            # Time-lapse + output-format flags (Z-stack + time-lapse refactor).
            # Defaults (timepoints=1, interval=0.0, output_format='ome-per-t')
            # preserve pre-refactor single-pass behavior when the Java side
            # omits these flags.
            elif parts[i] == "--timepoints" and i + 1 < len(parts):
                params["n_timepoints"] = int(parts[i + 1])
                i += 2
            elif parts[i] == "--interval" and i + 1 < len(parts):
                params["interval_seconds"] = float(parts[i + 1])
                i += 2
            elif parts[i] == "--output-format" and i + 1 < len(parts):
                params["output_format"] = parts[i + 1]
                i += 2
            else:
                i += 1

        # Parse angles and exposures if present
        angles, exposures = parse_angles_exposures(
            params.get("angles_str", "()"), params.get("exposures_str")
        )
        params["angles"] = angles
        params["exposures"] = exposures

        # Parse per-channel sequence (widefield IF / multi-channel fluorescence).
        # Channel ids are strings, exposures are floats (ms). Mutually exclusive
        # with --angles on the Java side; here we just pass both through so the
        # acquisition loop can choose based on presence.
        channel_ids: List[str] = []
        channel_exposures: List[float] = []
        channels_str = params.get("channels_str", "()")
        if channels_str and channels_str != "()":
            cs = channels_str.strip("()")
            if "," in cs:
                channel_ids = [x.strip() for x in cs.split(",") if x.strip()]
            elif cs:
                channel_ids = [cs.strip()]
        channel_exposures_str = params.get("channel_exposures_str", "()")
        if channel_exposures_str and channel_exposures_str != "()":
            ces = channel_exposures_str.strip("()")
            if "," in ces:
                channel_exposures = [float(x.strip()) for x in ces.split(",") if x.strip()]
            elif ces:
                channel_exposures = [float(ces.strip())]
        params["channels"] = channel_ids
        params["channel_exposures"] = channel_exposures

        # Per-channel intensity overrides: --channel-intensities "(DAPI=25,FITC=30)".
        # Map channel id -> float. Only channels that the user changed away from
        # the YAML default appear here; the acquisition loop falls back to the
        # YAML value for anything missing.
        channel_intensities: Dict[str, float] = {}
        channel_intensities_str = params.get("channel_intensities_str", "()")
        if channel_intensities_str and channel_intensities_str != "()":
            cis = channel_intensities_str.strip("()")
            for pair in cis.split(","):
                pair = pair.strip()
                if not pair or "=" not in pair:
                    continue
                key, _, raw_val = pair.partition("=")
                key = key.strip()
                raw_val = raw_val.strip()
                if not key or not raw_val:
                    continue
                try:
                    channel_intensities[key] = float(raw_val)
                except ValueError:
                    logger.warning(
                        "Ignoring non-numeric --channel-intensities value for %s: %r",
                        key,
                        raw_val,
                    )
        params["channel_intensities"] = channel_intensities

        # Defensive: channel-based acquisition is mutually exclusive with angle-based
        # in the Java emitter, but stale angle fields from an old command can still
        # arrive if a caller drifts. Force the angle branch off when channels are
        # present so the channel path is the single source of truth.
        if channel_ids:
            if params.get("angles"):
                logger.warning(
                    "Both --channels and --angles were supplied; ignoring angles "
                    "(%s) and proceeding with %d channels",
                    params.get("angles"),
                    len(channel_ids),
                )
            params["angles"] = []
            # Keep params["exposures"] alone -- not used by the channel branch.

        # Parse disabled angles for background correction
        disabled_angles = []
        disabled_angles_str = params.get("background_disabled_angles_str", "()")
        if disabled_angles_str and disabled_angles_str != "()":
            disabled_angles_str = disabled_angles_str.strip("()")
            if "," in disabled_angles_str:
                disabled_angles = [float(x.strip()) for x in disabled_angles_str.split(",")]
            elif disabled_angles_str:
                disabled_angles = [float(x) for x in disabled_angles_str.split()]
        params["background_disabled_angles"] = disabled_angles

        # Time-lapse + output-format defaults. Keeping these outside the
        # flag loop so callers that omit --timepoints / --interval / --output-format
        # still get concrete values downstream (single pass, 'ome-per-t').
        params.setdefault("n_timepoints", 1)
        params.setdefault("interval_seconds", 0.0)
        params.setdefault("output_format", "ome-per-t")
        # Loop-order toggle default: None = use per-modality default applied by
        # the per-tile helpers ('z' for widefield, 'angle' for PPM). This keeps
        # callers that omit --inner-axis byte-identical to pre-toggle behavior.
        params.setdefault("inner_axis", None)
        params.setdefault("t_order", "region")

        # Validate required parameters
        required = [
            "yaml_file_path",
            "projects_folder_path",
            "sample_label",
            "scan_type",
            "region_name",
        ]
        missing = [key for key in required if key not in params]
        if missing:
            raise ValueError(f"Missing required parameters: {missing}")

        return params

    raise ValueError(
        "Invalid acquisition message format - must use flag-based format with '--' parameters"
    )


class _AcquisitionCancelled(Exception):
    """Raised inside extracted functions when is_cancelled() returns True."""


@dataclass
class AcquisitionContext:
    """Bundles all state needed across the acquisition workflow phases.

    Created by _prepare_acquisition(), then passed to all subsequent functions.
    Autofocus and infrastructure fields are populated by _configure_autofocus()
    and _initialize_loop_infrastructure() respectively.
    """

    # -- Core --
    params: Dict[str, Any]
    hardware: PycromanagerHardware
    config_manager: Any
    logger: Any  # logging.Logger
    client_addr: Any
    output_path: Path
    modality: str
    mod_config: Any  # ModalityConfig from get_modality_config()
    ppm_settings: dict

    # -- Tile positions --
    positions: List[Tuple[Any, str]]  # [(Position, filename), ...]
    xy_positions: List[Tuple[float, float]]
    total_images: int = 0

    # -- Background correction --
    background_correction_enabled: bool = False
    background_correction_method: str = "divide"
    background_disabled_angles: list = field(default_factory=list)
    background_images: dict = field(default_factory=dict)
    background_scaling_factors: dict = field(default_factory=dict)
    channel_background_images: dict = field(default_factory=dict)
    #: LC-PolScope only: background_provenance.json of the background in use.
    lcps_background_provenance: dict = field(default_factory=dict)
    #: LC-PolScope only: the drift correction's record (lcpolscope_drift.DriftLog), or None.
    lcps_drift: Any = None
    #: Flat-field profiles, the alternative to background images.
    flatfield: FlatfieldCorrector = field(default_factory=FlatfieldCorrector)

    # -- White balance --
    white_balance_enabled: bool = True
    white_balance_per_angle: bool = False
    wb_mode: str = "off"
    angles_wb: dict = field(default_factory=dict)
    jai_calibration: Optional[dict] = None
    simple_wb_data: Optional[dict] = None
    camera_awb_gains: dict = field(default_factory=dict)
    is_jai_camera: bool = False
    simple_wb_analog_red: float = 1.0
    simple_wb_analog_blue: float = 1.0

    # -- PPM high-bit-depth capture (opt-in) --
    # When True, PPM angle frames are captured at the camera's higher-bit
    # PixelFormat (via camera.set_high_bit_mode) so the birefringence is computed
    # from high-precision inputs. ppm_high_bit_input_max is the full-scale value
    # of that high-bit data (e.g. 4095 for 12-bit-in-uint16) used to rescale the
    # biref dark-mask threshold and normalize the sum image. Both default to the
    # 8-bit path so acquisitions are byte-identical when the flag is off.
    ppm_high_bit_depth: bool = False
    ppm_high_bit_input_max: Optional[float] = None

    # -- Z-stack --
    z_stack_enabled: bool = False
    z_offsets: list = field(default_factory=lambda: [0.0])
    # Stage Z every stack is centered on when autofocus is off; None centers each stack on
    # the Z the stage is at when the tile's images start.
    z_center: Optional[float] = None
    projection_fn: Optional[Callable] = None
    save_raw_tiles: bool = False
    # When True (z_projection == "none"), individual Z-planes are written out
    # instead of being projected, so the stitcher can assemble a Z-stack (and,
    # with n_timepoints > 1, a time series) into one 5D mosaic. Planes are
    # written under {group}/[t{tt}/]z{zz}/{filename}.
    preserve_z_planes: bool = False
    # Current timepoint index within the T-outer loop; used for the t{tt}
    # plane-path segment when preserving a time series.
    current_timepoint: int = 0

    # -- Time-lapse + output format --
    # Defaults preserve the pre-refactor single-pass behavior: n_timepoints=1
    # collapses the T-outer loop in _acquisition_workflow to one pass and
    # makes the position loop behave identically to before the refactor.
    n_timepoints: int = 1
    interval_seconds: float = 0.0
    # Reduce the timepoints to one image per tile after the last timepoint ("mean", "max",
    # "min", "sum", "std"), or None to keep every timepoint for a time-series mosaic.
    t_projection: Optional[str] = None
    # Where the timepoint loop sits (TIME_ORDERS): "region" repeats every position at each
    # timepoint, "position" runs each position's timepoints back to back, "plane" runs each
    # Z plane's timepoints back to back. The output layout is the same for all three.
    t_order: str = "region"
    # Set while the "plane" order acquires one Z plane: (z index, z offset). The per-tile
    # Z loops then visit only that plane (see _z_planes).
    z_plane_only: Optional[Tuple[int, float]] = None
    output_format: str = "ome-per-t"
    t0: float = 0.0  # set at loop start (time.monotonic()); 0.0 means "not yet started"

    # -- Autofocus (populated by _configure_autofocus) --
    af_n_tiles: int = 5
    af_n_steps: int = 11
    af_search_range: float = 50.0
    af_interp_strength: float = 100.0
    af_interp_kind: str = "quadratic"
    af_score_metric: Optional[Callable] = None
    af_score_metric_name: str = "normalized_variance"
    # Per-objective channel_reduction from autofocus_<scope>.yml, or None to keep the
    # camera's own extract_green_channel. Streaming AF already honoured this key; this
    # carries it to the standard scan too.
    af_channel_reduction: Optional[str] = None
    af_sweep_range_um: float = 10.0
    af_sweep_n_steps: int = 5
    af_edge_retries: int = 2
    af_gap_index_multiplier: int = 3
    af_gap_spatial_multiplier: float = 2.0
    af_strategy: Any = None
    af_strategy_name: Optional[str] = None
    af_focus_channel: Optional[str] = None
    # Dedicated focus channel (opt-in). When af_channel is set, autofocus applies that
    # channel's hardware state and exposure before every focus attempt.
    af_channel: Optional[str] = None
    af_channel_exposure: Optional[float] = None
    af_channel_intensity: Optional[float] = None
    af_positions: list = field(default_factory=list)
    af_min_distance: float = 0.0
    # The autofocus allow-list from the client's macro image, or None when unscored. No
    # focus search ever starts on a tile outside it: see _apply_tissue_allow_list.
    af_tissue_tiles: Optional[set] = None
    exposure_90: float = 0.0  # mutable: doubled during brightness checks
    # AF saturation guard (set once per run): scale applied to the AF exposure
    # (or illumination power) to keep the focus frame below the strategy's
    # saturation tolerance. None until determined; 1.0 means "no reduction
    # needed". See _guard_af_saturation.
    af_saturation_scale: Optional[float] = None
    af_illumination_power: Optional[float] = None  # remembered reduced AF illumination power
    hint_z: Optional[float] = None
    safe_z: Optional[float] = None
    # The slide's reference focus points (--z-reference) and the insert's sample-side
    # limit (--z-limit). With a reference every autofocus stays in a band around the Z
    # it predicts; see acquisition/z_reference.py.
    z_reference: Optional[ZReference] = None
    # The z_band section of autofocus_<scope>.yml, or None with the reason it is missing.
    z_band_settings: Optional[ZBandSettings] = None
    z_band_problem: Optional[str] = None
    z_limit: Optional[float] = None
    metadata_txt_for_positions: Optional[Path] = None

    # -- Infrastructure (populated by _initialize_loop_infrastructure) --
    sat_monitor: Any = None  # SaturationMonitor
    write_pool: Any = None  # _TileWritePool
    channel_preset_cache: dict = field(default_factory=dict)

    # -- Callbacks --
    update_progress: Optional[Callable] = None
    set_state: Optional[Callable] = None
    is_cancelled: Optional[Callable] = None
    request_manual_focus: Optional[Callable] = None
    request_hardware_error_recovery: Optional[Callable] = None
    request_saturation_decision: Optional[Callable] = None

    # -- Mutable loop state --
    image_count: int = 0
    dynamic_af_positions: set = field(default_factory=set)
    deferred_af_positions: set = field(default_factory=set)
    completed_af_positions: list = field(default_factory=list)
    # Robust plane through completed_af_positions. See acquisition/focus_surface.py.
    # None until _setup_autofocus runs; inert unless --focus-surface says otherwise.
    focus_surface: Any = None
    # focus_surface_max_tilt_uncertainty_um from the objective's autofocus YAML entry,
    # or None for the module default.
    focus_surface_max_tilt_uncertainty_um: Optional[float] = None
    first_tissue_autofocus_done: bool = False
    # The last Z a measurement accepted in this acquisition. A skipped autofocus falls
    # back to this rather than to hint_z, which is set once from the request and may be
    # the very value that keeps failing (slide 4, 2026-10-04: -285.8 um, 98 failures).
    last_accepted_af_z: Optional[float] = None
    last_af_pos_idx: int = -1
    # A focus search the safety nets wanted on a glass tile, owed to the next tissue tile.
    af_wanted_since_glass: bool = False
    tile_measurements: list = field(default_factory=list)
    tile_measurements_stream: Any = None  # file handle
    stage_positions_collected: list = field(default_factory=list)
    starting_position: Any = None  # Position or None
    # Where THIS region's own tiles begin, in stage um, as (x, y). Used as the
    # end-of-acquisition XY target for a batch run instead of starting_position;
    # see _cleanup_acquisition for why the two differ.
    region_origin: Any = None  # tuple[float, float] or None
    # True when this acquisition is one slide of a multi-slide batch
    # (--batch-acquire on the wire). Single-slide runs leave this False.
    batch_acquire: bool = False
    channel_consecutive_saturated: dict = field(default_factory=dict)
    progress_warning_fired: bool = False
    # Standard autofocus attempts that ended in a skip (fallback Z, nothing measured).
    af_skip_count: int = 0
    # Positions whose drift sweep found no focus and held Z (the tile may be out of focus).
    af_held_positions: list = field(default_factory=list)
    # Positions imaged at the reference prediction because autofocus found no focus in the band.
    af_band_fallback_positions: list = field(default_factory=list)
    # Consecutive full autofocus results beyond the band on one side; see _note_band_evidence.
    z_frame_evidence: list = field(default_factory=list)
    # One-shot latch for the time-lapse "falling behind" warning. Set True
    # after the first overrunning timepoint so the warning fires exactly once.
    time_lapse_warning_fired: bool = False
    # Tells the client the run no longer needs the microscope (REQFINSH); None when the
    # caller does not poll for it.
    report_finishing: Optional[Callable[[str], None]] = None
    # True once _park_microscope has run, so cleanup does not move the stage again.
    microscope_parked: bool = False


def _format_time_lapse_warning(scheduler) -> str:
    """Build the ASCII-only 'falling behind' message for the first overrun.

    acq = interval + last_overdue_seconds is the wall time the first paced
    timepoint actually took. ASCII-only (no Unicode) so the string survives
    Windows cp1252 socket transport.
    """
    interval = scheduler.interval_seconds
    acq = interval + scheduler.last_overdue_seconds
    return (
        "Time-lapse falling behind: timepoint 1 took "
        f"{acq:.1f}s but the interval is {interval:.1f}s. "
        "Remaining timepoints will start late."
    )


def _maybe_report_time_lapse_warning(
    ctx: "AcquisitionContext",
    scheduler,
    logger,
    report_time_lapse_warning: Optional[Callable[[str], None]],
) -> None:
    """Fire the time-lapse 'falling behind' warning once, for the first overrun.

    No-op unless the scheduler has recorded an overrun and the latch has not
    fired yet. Sets ctx.time_lapse_warning_fired so subsequent timepoints do
    not re-report -- only the first overrunning timepoint is surfaced.
    """
    if scheduler.overdue_count <= 0 or ctx.time_lapse_warning_fired:
        return
    ctx.time_lapse_warning_fired = True
    msg = _format_time_lapse_warning(scheduler)
    logger.warning(msg)
    if report_time_lapse_warning is not None:
        report_time_lapse_warning(msg)


def _resolve_saturation_abort(ctx: "AcquisitionContext", logger) -> bool:
    """Decide whether a saturation abort is honored or overridden by the user.

    Called when SaturationMonitor.check_tile() reports an abort. If a
    saturation-decision callback is wired, the client is prompted: on
    "continue" the monitor is overridden and acquisition proceeds; on
    "cancel" (any other answer, a callback failure, or no callback at all --
    e.g. an older client) the abort stands.

    Returns:
        True  -- user chose to continue; caller must NOT raise.
        False -- abort stands; caller must raise RuntimeError(abort_reason).
    """
    if ctx.request_saturation_decision is None:
        # No client to ask (older client / headless) -- abort as before.
        return False
    try:
        choice = ctx.request_saturation_decision(ctx.sat_monitor.abort_reason)
    except Exception as exc:
        logger.warning(f"Saturation decision callback failed ({exc}); aborting")
        return False
    if choice == "continue":
        ctx.sat_monitor.override_and_continue()
        return True
    logger.info(f"Saturation prompt: user chose '{choice}' -- aborting acquisition")
    return False


def _wait_for_timepoint(ctx, scheduler, t_idx: int, report_time_lapse_warning, where: str) -> None:
    """Paced wait before timepoint ``t_idx`` (> 0), polling the cancel throughout."""
    if ctx.is_cancelled():
        raise _AcquisitionCancelled()
    # wait_until() returns at once if overdue (the timepoint took longer than the interval),
    # with a warning, or as soon as the cancel poll fires.
    scheduler.wait_until(t_idx, cancel_event=ctx.is_cancelled)
    if ctx.is_cancelled():
        raise _AcquisitionCancelled()
    # One "falling behind" warning per run, for the first timepoint that overran.
    _maybe_report_time_lapse_warning(ctx, scheduler, ctx.logger, report_time_lapse_warning)
    ctx.logger.info(
        "=== TIMEPOINT %d/%d%s starting at t0+%.1fs ===",
        t_idx + 1,
        ctx.n_timepoints,
        where,
        time.monotonic() - ctx.t0,
    )


def _run_acquisition_loops(ctx: "AcquisitionContext", report_time_lapse_warning) -> None:
    """Every position, Z plane and timepoint, nested as ``ctx.t_order`` says.

    - ``region``: for each timepoint, every position (a well plate's rounds). A single pass
      when there is one timepoint.
    - ``position``: for each position, all its timepoints, each a full Z-stack.
    - ``plane``: for each position and Z plane, all that plane's timepoints.

    Timepoint starts are paced ``interval_seconds`` apart by one TimepointScheduler for the
    region, or a new one per position or plane. Only the first visit to a position moves the
    stage and autofocuses; the timepoints after it image where that visit focused. Every
    order writes the same ``{group}/t{tt}/[z{zz}/]{tile}`` layout.
    """

    def scheduler():
        return TimepointScheduler(
            t0_monotonic=time.monotonic(),
            interval_seconds=ctx.interval_seconds,
            logger=ctx.logger,
        )

    n_t = ctx.n_timepoints
    if ctx.t_order == "region" or n_t <= 1:
        region_scheduler = TimepointScheduler(
            t0_monotonic=ctx.t0, interval_seconds=ctx.interval_seconds, logger=ctx.logger
        )
        for t_idx in range(n_t):
            ctx.current_timepoint = t_idx
            if t_idx > 0:
                _wait_for_timepoint(ctx, region_scheduler, t_idx, report_time_lapse_warning, "")
            for pos_idx, (pos, filename) in enumerate(ctx.positions):
                _acquire_position(ctx, pos_idx, pos, filename, revisit=False)
        return

    for pos_idx, (pos, filename) in enumerate(ctx.positions):
        where = f" at position {pos_idx + 1}/{len(ctx.positions)}"
        if ctx.t_order == "position":
            pos_scheduler = scheduler()
            for t_idx in range(n_t):
                ctx.current_timepoint = t_idx
                if t_idx > 0:
                    _wait_for_timepoint(ctx, pos_scheduler, t_idx, report_time_lapse_warning, where)
                if not _acquire_position(ctx, pos_idx, pos, filename, revisit=t_idx > 0):
                    break
            continue
        # plane
        acquired = True
        for z_idx, z_offset in enumerate(ctx.z_offsets):
            ctx.z_plane_only = (z_idx, z_offset)
            plane_scheduler = scheduler()
            try:
                for t_idx in range(n_t):
                    ctx.current_timepoint = t_idx
                    if t_idx > 0:
                        _wait_for_timepoint(
                            ctx,
                            plane_scheduler,
                            t_idx,
                            report_time_lapse_warning,
                            f"{where}, plane {z_idx + 1}/{len(ctx.z_offsets)}",
                        )
                    revisit = z_idx > 0 or t_idx > 0
                    if not _acquire_position(ctx, pos_idx, pos, filename, revisit=revisit):
                        acquired = False
                        break
            finally:
                ctx.z_plane_only = None
            if not acquired:
                break


def _acquire_position(
    ctx: "AcquisitionContext", pos_idx: int, pos, filename: str, revisit: bool
) -> bool:
    """Acquire one tile visit: the stage move and autofocus (unless ``revisit``), then the
    angles, channels or single image at the planes ``_z_planes`` names, and the tile's
    measurements. Returns False when the operator chose to skip this tile."""
    logger = ctx.logger
    hardware = ctx.hardware
    if ctx.is_cancelled():
        raise _AcquisitionCancelled()

    raise_if_frame_suspect(hardware)

    # LC-PolScope drift correction: back to the background spot when a visit is due. Before the
    # tile's clock starts, so the visit does not count as this tile's time.
    if not revisit:
        _maybe_visit_drift_reference(ctx)

    logger.info(f"Position {pos_idx + 1}/{len(ctx.positions)}: {filename}")
    tile_start = time.perf_counter()

    # AF decision + stage move + autofocus execution
    if revisit:
        # Same position as the previous timepoint or plane: the stage is still here and
        # Z is back at the stack center, so neither the move nor a new focus is wanted.
        needs_af, af_type, drift, af_failed, xy_move_pending = False, "none", 0.0, False, False
    else:
        with AF_EVENTS.context(
            f"Tile {pos_idx + 1} of {len(ctx.positions)}", tile=pos_idx, x=pos.x, y=pos.y
        ):
            needs_af, af_type, drift, af_failed, xy_move_pending = _handle_tile_autofocus(
                ctx, pos_idx, pos, filename
            )

    # User chose to skip this tile during hardware error recovery
    if af_type == "skipped":
        return False

    _move_to_stack_center(ctx, revisit, needs_af)

    # The tile's recorded stage position is read only once XY has
    # settled (_record_settled_tile_position). A non-AF tile's XY move
    # is issued no-wait, so a read here would be a point along the way:
    # an LC-PolScope tile 3 was recorded at X=9973.4 for a commanded
    # 9697.0, 276 um short, partway through a 378 um move.

    # Dispatch by modality
    tile_worst_sat = {"R": 0.0, "G": 0.0, "B": 0.0}
    tile_role_sat = {
        SATURATION_ROLE_LOW: 0.0,
        SATURATION_ROLE_HIGH: 0.0,
        SATURATION_ROLE_NORMAL: 0.0,
    }
    tile_stats: dict = {}
    if ctx.params["angles"]:
        # The angle path overlaps the first rotation with the XY move and
        # waits for XY inside, before its first snap. Z has already
        # settled (a non-AF tile's Z correction is a blocking move), so
        # the Z read here is real; XY is the commanded position until
        # the settled read after the snaps.
        current_stage_pos = Position(pos.x, pos.y, hardware.get_current_position().z)
        # PPM high-bit-depth capture is scoped to the angle snaps: enter
        # the camera's high-bit PixelFormat here (autofocus above already
        # ran in 8-bit) and always restore, even on cancel/error, so live
        # view and other modalities are never left in 16-bit.
        high_bit_active = False
        if ctx.ppm_high_bit_depth:
            high_bit_active = hardware.camera.set_high_bit_mode(True)
        try:
            tile_worst_sat, tile_role_sat, tile_stats, xy_move_pending = _acquire_tile_angles(
                ctx,
                pos_idx,
                pos,
                filename,
                current_stage_pos,
                xy_move_pending,
            )
        finally:
            if high_bit_active:
                hardware.camera.set_high_bit_mode(False)
        # XY waited for inside; Z is back at the stack center if a
        # Z-stack ran, so this read is where the tile was imaged.
        current_stage_pos = _record_settled_tile_position(ctx, pos, filename, xy_move_pending)
        xy_move_pending = False
    else:
        # Wait for the non-blocking XY move before the single-image /
        # channel snaps, and record the settled position.
        current_stage_pos = _record_settled_tile_position(ctx, pos, filename, xy_move_pending)
        xy_move_pending = False

        # Try channel-based acquisition first
        channel_plan = resolve_channel_plan(
            ctx.ppm_settings,
            ctx.params.get("scan_type", ""),
            ctx.params.get("channels", []) or [],
            ctx.params.get("channel_exposures", []) or [],
            channel_intensity_overrides=ctx.params.get("channel_intensities") or None,
        )
        if channel_plan:
            tile_worst_sat, tile_role_sat, tile_stats = _acquire_tile_channels(
                ctx, pos, filename, current_stage_pos
            )
        else:
            tile_worst_sat, tile_role_sat, tile_stats = _acquire_tile_single(
                ctx, pos, filename, current_stage_pos
            )

    # Record per-tile measurements
    _record_tile_measurement(
        ctx,
        pos_idx,
        filename,
        tile_start,
        needs_af,
        af_type,
        drift,
        af_failed,
        tile_worst_sat,
        current_stage_pos,
        tile_role_sat=tile_role_sat,
        tile_stats=tile_stats,
    )
    return True


def _acquisition_workflow(
    message: str,
    client_addr,
    hardware: PycromanagerHardware,
    config_manager,
    logger,
    update_progress: Callable[[int, int], None],
    set_state: Callable[[str], None],
    is_cancelled: Callable[[], bool],
    request_manual_focus: Optional[Callable[[], None]] = None,
    request_hardware_error_recovery: Optional[Callable[[str], str]] = None,
    request_saturation_decision: Optional[Callable[[str], str]] = None,
    connection_config_path: Optional[str] = None,
    report_time_lapse_warning: Optional[Callable[[str], None]] = None,
    report_finishing: Optional[Callable[[str], None]] = None,
):
    """Execute the main image acquisition workflow with progress and cancellation.

    Args:
        message: Acquisition command message
        client_addr: Client address for logging
        hardware: Hardware interface
        config_manager: Configuration manager
        logger: Logger instance
        update_progress: Callback to update progress (current, total)
        set_state: Callback to set acquisition state
        is_cancelled: Callback to check if cancelled
        request_manual_focus: Optional callback to request manual focus from user
                             when autofocus fails. If None, autofocus failures will
                             raise exceptions as before.
        request_hardware_error_recovery: Optional callback to request hardware error
                             recovery from user. Receives error message string and
                             returns user choice: "retry", "skip", or "cancel".
                             If None, hardware errors will fail the acquisition.
        connection_config_path: Optional path to config from initial CONFIG command,
                               used to warn if ACQUIRE uses different config.
        report_time_lapse_warning: Optional callback invoked once with a
                               human-readable message when the first time-lapse
                               timepoint overruns the requested interval. If
                               None, the overrun is only logged.
        report_finishing: Optional callback invoked once, with a message for the
                               operator, when the run has finished with the
                               microscope (device properties saved, illumination
                               off, stage parked) and only disk work remains.
    """
    ctx = None
    terminal_state = None
    try:
        # Phase 1-6: Parse message, load configs, setup BG/WB/Z-stack, create dirs
        ctx = _prepare_acquisition(
            message=message,
            client_addr=client_addr,
            hardware=hardware,
            config_manager=config_manager,
            logger=logger,
            update_progress=update_progress,
            set_state=set_state,
            is_cancelled=is_cancelled,
            request_manual_focus=request_manual_focus,
            request_hardware_error_recovery=request_hardware_error_recovery,
            request_saturation_decision=request_saturation_decision,
            connection_config_path=connection_config_path,
        )
        ctx.report_finishing = report_finishing

        # From here until cleanup we are the only thing that moves the stage,
        # so the stage may hold us to it: a reported position that disagrees
        # with the last one we commanded now means the frame itself moved.
        set_frame_check_armed(hardware, True)
        # ...except while a dialog waits on the operator, who may then move it.
        ctx.request_manual_focus = operator_pause(hardware, ctx.request_manual_focus)
        ctx.request_hardware_error_recovery = operator_pause(
            hardware, ctx.request_hardware_error_recovery
        )
        ctx.request_saturation_decision = operator_pause(hardware, ctx.request_saturation_decision)

        # Every autofocus from here on is also written to af_trace.ndjson beside
        # the tiles (the operator's display reads it live over AFTRACE).
        AF_EVENTS.attach_file(ctx.output_path / "af_trace.ndjson")

        # Phase 7: Load AF settings, resolve strategy, compute positions
        _configure_autofocus(ctx)
        _apply_z_reference(ctx)

        # Phase 8: Initial autofocus at first tissue position
        with AF_EVENTS.context("Initial focus"):
            _run_pre_acquisition_autofocus(ctx)

        # Phase 8b: Measure the rest of the focus surface up front, if asked. Runs
        # after Phase 8 on purpose -- that phase sets the AF rotation angle and
        # exposure and produces the first focus point, and the survey needs all three.
        with AF_EVENTS.context("Focus survey"):
            _run_focus_survey(ctx)

        # Phase 9: Create saturation monitor, write pool, NDJSON stream
        _initialize_loop_infrastructure(ctx)

        # Phase 10: Main acquisition loop (T-outer / position-middle).
        # When n_timepoints == 1 (default) the scheduler is a no-op and
        # the loop collapses to the pre-refactor single-pass behavior.
        ctx.t0 = time.monotonic()
        _run_acquisition_loops(ctx, report_time_lapse_warning)

        # Phase 11: Post-acquisition finalization
        _finalize_acquisition(ctx)

    except _AcquisitionCancelled:
        logger.warning(f"Acquisition cancelled by client {client_addr}")
        terminal_state = ("CANCELLED",)
    except Exception as e:
        logger.error("=== ACQUISITION FAILED ===")
        logger.error(f"Error: {str(e)}", exc_info=True)
        terminal_state = ("FAILED", str(e))
    finally:
        if terminal_state is not None:
            # Park first, report second: the reported state is what admits the next
            # acquisition or stage move. The pending tile writes are drained after both.
            try:
                if ctx is not None:
                    _park_microscope(ctx)
            except Exception as park_error:
                logger.error(
                    "Could not park the microscope after the acquisition ended early: %s",
                    park_error,
                    exc_info=True,
                )
            finally:
                set_state(*terminal_state)
        if ctx is not None:
            _cleanup_acquisition(ctx)


##############################################################################
# Extracted acquisition workflow functions
# These were split from _acquisition_workflow() to improve readability and
# testability. Each function receives an AcquisitionContext and operates on it.
##############################################################################


def _finish_with_microscope(ctx: AcquisitionContext):
    """Do the last things that need the hardware, park it, and tell the operator.

    Reads what the disk-only steps after this need from the hardware (the device properties
    for MMproperties.txt, the final Z for the client's focus model, the pixel size for a
    timepoint projection), then parks: illumination off, Z retracted, XY returned. Returns
    ``(final_z, pixel_size_um)``; the pixel size is None when no projection was asked for.
    """
    logger = ctx.logger
    current_props = ctx.hardware.get_device_properties()
    with open(ctx.output_path / "MMproperties.txt", "w") as fid:
        from pprint import pprint as dict_printer

        dict_printer(current_props, stream=fid)
    # Before the retract: this is the focus height the client's Z model learns from.
    final_z = ctx.hardware.get_current_position().z
    pixel_size = (
        ctx.hardware.get_pixel_size_um() if ctx.n_timepoints > 1 and ctx.t_projection else None
    )
    _park_microscope(ctx)
    remaining = ["the records"]
    if ctx.n_timepoints > 1 and ctx.t_projection:
        remaining.insert(0, "the timepoint projection")
    if getattr(ctx, "lcps_drift", None) is not None:
        remaining.insert(0, "the drift-corrected copies")
    stage_state = (
        "stage retracted"
        if getattr(ctx, "_stage_retracted", False)
        else "stage NOT retracted, still at the Z the acquisition left"
    )
    message = (
        f"All images are acquired and the microscope is parked (illumination off, {stage_state}). "
        "It is no longer needed for this acquisition and can be switched off. "
        "The server is still writing " + ", ".join(remaining) + "; stitching starts after that."
    )
    logger.info("=== MICROSCOPE NO LONGER NEEDED === %s", message)
    if ctx.report_finishing is not None:
        try:
            ctx.report_finishing(message)
        except Exception as e:
            logger.debug("Could not report the finishing notice: %s", e)
    return final_z, pixel_size


def _park_microscope(ctx: AcquisitionContext) -> None:
    """Illumination off, Z retracted, XY returned. Runs once: after the last image on success
    (``_finish_with_microscope``), or from cleanup when the run ended early."""
    if ctx.microscope_parked:
        return
    ctx.microscope_parked = True
    # Hand the stage back: once the acquisition is over the operator may move it
    # from the joystick or the Live Viewer, and a disagreement with our last
    # commanded position stops being evidence of anything.
    set_frame_check_armed(ctx.hardware, False)

    # Leave the light path dark for channel modalities. The tile loop ends with the
    # LAST acquired channel still applied and still exciting the sample, and the Live
    # Viewer's Camera tab goes on describing whichever channel the operator last
    # previewed -- so the displayed state and the hardware disagree, and a fluorescent
    # sample bleaches under a channel nobody is looking at. Symmetric with the XY
    # return below, and with the "None" channel radio, which uses the same helper.
    if ctx.params.get("channels"):
        try:
            ctx.hardware._disable_all_modality_illuminations()
            ctx.logger.info("Deactivated modality illumination at end of acquisition")
        except Exception as e:
            ctx.logger.warning("Could not deactivate illumination after acquisition: %s", e)

    # Return XY at the end of the acquisition, preserving Z from the last autofocus
    # so the next annotation's Z-hint starts near the actual focal plane rather than
    # resetting to the user's initial Z.
    #
    # WHERE to return differs between a single-slide run and a batch, because
    # starting_position is self-propagating. It is captured with
    # get_current_position() at the top of the workflow -- i.e. wherever the stage
    # was left by whatever ran last. In an interactive single-slide run that is the
    # operator's own position, and returning there is the point: the stage ends up
    # where they left it.
    #
    # In a multi-slide batch nobody is waiting at a position. Acquisition 1 captures
    # wherever the setup pass finished, returns there; acquisition 2 then captures
    # that same point, returns there; and so on, so every slide in the batch inherits
    # slide 1's start and drives back to it. Measured on the 4-slide PPM run of
    # 2026-09-17: all 9 acquisitions ended with the same G,-50564,3523 -- a point on
    # slide 4, issued even at the end of slide 3 -- each one a full-width traverse of
    # the carrier for no reason.
    #
    # So a batch returns to its OWN region's first tile instead. That is local, it is
    # defined by this acquisition rather than inherited from another slide, and it
    # leaves the stage on the slide it just finished.
    return_xy = None
    return_label = None
    if ctx.batch_acquire and ctx.region_origin is not None:
        return_xy = (ctx.region_origin[0], ctx.region_origin[1])
        return_label = "this region's first tile"
    elif ctx.starting_position is not None:
        return_xy = (ctx.starting_position.x, ctx.starting_position.y)
        return_label = "the acquisition's starting XY"

    # Retract BEFORE the return move below, not after. That move is the first
    # unconstrained motion after an acquisition and on the 2026-10-02 run it was itself
    # up to 12.7 mm, taken at focus height. Retracting here covers it, every inter-region
    # move, every slot change, and anything an operator does next -- an annotation never
    # spans two slides, so finishing one is the right event to hang this on.
    # ctx.ppm_settings is the YAML this acquisition loaded. NOT ctx.config_manager: the
    # server's ConfigManager has no current config, so its get_config() is None on every
    # rig, and reading it made this a silent no-op on the 2026-10-12 run.
    ctx._stage_retracted = retract_to_safe_z(
        ctx.ppm_settings,
        read_z=lambda: ctx.hardware.get_current_position().z,
        move_z=lambda z: ctx.hardware.move_to_position(Position(z=z)),
        log=ctx.logger,
        safe_z_um=ctx.safe_z,
    )

    if return_xy is not None:
        try:
            # Log the coordinates, not just the intent. The 2026-09-17 investigation
            # could not tell where this move went because the old line named no
            # position, and it turned out to be on a different slide.
            ctx.logger.info(
                "Returning to %s: X=%.1f, Y=%.1f (%s)",
                return_label,
                return_xy[0],
                return_xy[1],
                (
                    "at the retracted Z"
                    if ctx._stage_retracted
                    else "Z NOT retracted: this move runs at the Z the acquisition left"
                ),
            )
            ctx.hardware.move_to_position(Position(x=return_xy[0], y=return_xy[1]))
        except Exception as e:
            ctx.logger.warning(f"Failed to return to {return_label}: {e}")


def _finalize_acquisition(ctx: AcquisitionContext) -> None:
    """Post-acquisition: close streams, write metadata files, set COMPLETED state."""
    logger = ctx.logger
    # The drift correction's last background-spot visit brackets the last tile.
    _maybe_visit_drift_reference(ctx, final=True)
    if ctx.flatfield.clipped_pixels:
        logger.warning(
            "Flat-field correction clipped %d pixels at the limits of the range",
            ctx.flatfield.clipped_pixels,
        )
    if ctx.af_tissue_tiles is not None:
        glass_skipped = sum(1 for m in ctx.tile_measurements if m.get("af_type") == "skipped-glass")
        logger.info(
            "Autofocus skipped on %d glass tile(s) by the client's macro image (WSI); %d of "
            "%d tiles were on the allow-list",
            glass_skipped,
            len(ctx.af_tissue_tiles),
            len(ctx.positions),
        )

    # Close NDJSON stream now that the loop has finished normally
    if ctx.tile_measurements_stream is not None:
        try:
            ctx.tile_measurements_stream.close()
        except Exception as e:
            logger.debug("Error closing tile measurements NDJSON stream: %s", e)
        ctx.tile_measurements_stream = None

    # Drain any remaining background writes before finalizing
    if ctx.write_pool.pending_count > 0:
        t_drain = time.perf_counter()
        n_remaining = ctx.write_pool.pending_count
        logger.info(f"Draining {n_remaining} remaining background writes...")
        failed = ctx.write_pool.drain()
        log_timing(logger, f"Final drain of {n_remaining} writes ({failed} failed)", t_drain)
    if ctx.write_pool.total_failed > 0:
        logger.warning(
            f"Total background write failures during acquisition: {ctx.write_pool.total_failed}"
        )

    # Everything that needs the microscope happens here, then it is parked and the operator
    # is told it may be switched off. What follows is disk work only, and the drift-corrected
    # copies alone took over 15 minutes for 1756 LC-PolScope tiles (2026-11-21).
    final_z, pixel_size = _finish_with_microscope(ctx)

    # Every timepoint's tiles are on disk now; reduce them if a time projection was asked for.
    _project_timepoints(ctx, pixel_size)

    # LC-PolScope drift correction (step C): every derived tile is on disk, and QPSC stitches
    # only after COMPLETED, so the corrected copies are stitched with the rest.
    _apply_lcpolscope_drift(ctx)

    # Write TileConfiguration with stage coordinates including Z
    if ctx.stage_positions_collected:
        TileConfigUtils.write_tileconfig_stage(ctx.output_path, ctx.stage_positions_collected)

    # Write consolidated tile manifest (intended vs actual positions)
    try:
        manifest_path = ctx.output_path / "tile_manifest.csv"
        with open(manifest_path, "w") as mf:
            mf.write(
                "filename,intended_x_um,intended_y_um,actual_x_um,actual_y_um,actual_z_um,dx_um,dy_um\n"
            )
            intended = {fn: (pos.x, pos.y) for pos, fn in ctx.positions}
            for entry in ctx.stage_positions_collected:
                fn, ax, ay, az = entry
                ix, iy = intended.get(fn, (0.0, 0.0))
                mf.write(
                    f"{fn},{ix:.2f},{iy:.2f},{ax:.2f},{ay:.2f},{az:.2f},{ax - ix:.2f},{ay - iy:.2f}\n"
                )
        logger.info(f"Wrote tile manifest: {manifest_path}")
    except Exception as e:
        logger.warning(f"Failed to write tile manifest: {e}")

    # Write saturation report
    ctx.sat_monitor.write_saturation_report(ctx.output_path)

    # Write per-tile measurements JSON (authoritative copy)
    try:
        measurements_path = ctx.output_path / "tile_measurements.json"
        with open(measurements_path, "w") as f:
            json.dump(ctx.tile_measurements, f, indent=2)
        logger.info(f"Wrote tile measurements: {measurements_path}")
    except Exception as e:
        logger.warning(f"Failed to write tile measurements: {e}")

    # Write FAIR/4DN-BINA-OME acquisition metadata
    try:
        write_acquisition_metadata(
            output_path=ctx.output_path,
            params=ctx.params,
            tile_measurements=ctx.tile_measurements,
            sat_monitor=ctx.sat_monitor,
        )
    except Exception as e:
        logger.warning(f"Failed to write acquisition metadata: {e}")

    # Post-acquisition timing report
    all_times = [m["tile_time_ms"] for m in ctx.tile_measurements]
    if all_times:
        af_tiles = [m for m in ctx.tile_measurements if m["af_performed"]]
        non_af_tiles = [m for m in ctx.tile_measurements if not m["af_performed"]]
        total_wall_s = sum(all_times) / 1000
        avg_all = sum(all_times) / len(all_times)
        avg_af = sum(m["tile_time_ms"] for m in af_tiles) / len(af_tiles) if af_tiles else 0
        avg_non_af = (
            sum(m["tile_time_ms"] for m in non_af_tiles) / len(non_af_tiles) if non_af_tiles else 0
        )
        throughput = len(all_times) / (total_wall_s / 3600) if total_wall_s > 0 else 0
        logger.info("=== ACQUISITION TIMING REPORT ===")
        logger.info("  Total tiles: %d, wall time: %.1fh", len(all_times), total_wall_s / 3600)
        logger.info("  Average: %.1fms/tile (%.1fs)", avg_all, avg_all / 1000)
        logger.info(
            "  AF tiles: %d (avg %.1fms), non-AF: %d (avg %.1fms)",
            len(af_tiles),
            avg_af,
            len(non_af_tiles),
            avg_non_af,
        )
        logger.info("  Throughput: %.0f tiles/hr", throughput)

    sat_summary = ctx.sat_monitor.get_summary_string()
    ctx.set_state("COMPLETED", final_z=final_z, saturation_summary=sat_summary)
    logger.info("=== ACQUISITION COMPLETED SUCCESSFULLY ===")
    ctx.sat_monitor.log_summary()
    logger.info(f"Final Z position: {final_z:.2f} um")
    _log_focus_surface_summary(ctx)
    logger.info(f"Total images saved: {ctx.image_count}/{ctx.total_images}")
    logger.info(f"Output directory: {ctx.output_path}")

    # Report autofocus activity
    if ctx.deferred_af_positions:
        logger.info(
            f"Autofocus deferred at {len(ctx.deferred_af_positions)} positions "
            f"due to insufficient tissue: {sorted(ctx.deferred_af_positions)}"
        )
    if ctx.af_held_positions:
        logger.warning(
            "Focus not found at %d position(s), acquired at the Z the stage was at and possibly "
            "out of focus: %s",
            len(ctx.af_held_positions),
            sorted(ctx.af_held_positions),
        )
    if ctx.af_band_fallback_positions:
        logger.warning(
            "Imaged at the Z predicted from the slide's reference points, not a measured "
            "focus, at %d position(s): %s",
            len(ctx.af_band_fallback_positions),
            sorted(set(ctx.af_band_fallback_positions)),
        )


def _cleanup_acquisition(ctx: AcquisitionContext) -> None:
    """Guaranteed cleanup: shut down the write pool, park the microscope if the run did not."""
    # Shut down background write pool (drains any remaining writes)
    if ctx.write_pool is not None:
        try:
            ctx.write_pool.shutdown()
        except Exception as e:
            ctx.logger.warning(f"Error shutting down write pool: {e}")

    # Close NDJSON stream if still open (error path)
    if ctx.tile_measurements_stream is not None:
        try:
            ctx.tile_measurements_stream.close()
        except Exception:
            pass
        ctx.tile_measurements_stream = None
    AF_EVENTS.detach_file()

    # A completed run parked the microscope before its disk-only finishing work; a canceled
    # or failed one gets here first. Either way the frame check is handed back.
    if ctx.microscope_parked:
        set_frame_check_armed(ctx.hardware, False)
    else:
        _park_microscope(ctx)


def _initialize_loop_infrastructure(ctx: AcquisitionContext) -> None:
    """Create saturation monitor, write pool, NDJSON stream, and tracking vars."""
    logger = ctx.logger

    # Initialize saturation monitor for adaptive abort/rate-limiting
    sat_threshold = None
    try:
        sat_threshold = ctx.config_manager.get(
            "acquisition_settings", "saturation_abort_threshold_pct"
        )
        if sat_threshold is not None:
            sat_threshold = float(sat_threshold)
            logger.info(f"Saturation abort threshold from config: {sat_threshold}%")
    except Exception:
        pass
    ctx.sat_monitor = SaturationMonitor(
        angles=ctx.params.get("angles", []),
        logger=logger,
        biref_abort_threshold_pct=sat_threshold,
    )

    # Initialize background write pool for overlapped I/O.
    ctx.write_pool = _TileWritePool(max_workers=2)

    # LC-PolScope drift correction, when the YAML asks for it.
    ctx.lcps_drift = _setup_lcpolscope_drift(ctx)

    # Reset AF position tracking (may have been set during pre-acquisition AF)
    if ctx.last_af_pos_idx < 0:
        ctx.last_af_pos_idx = -1

    # Open NDJSON stream for live Java-side tile updates.
    tile_measurements_ndjson_path = ctx.output_path / "tile_measurements.ndjson"
    try:
        ctx.tile_measurements_stream = open(tile_measurements_ndjson_path, "w", encoding="utf-8")
        logger.info("Streaming per-tile measurements to %s", tile_measurements_ndjson_path)
    except Exception as e:
        logger.warning("Could not open tile measurements NDJSON stream: %s", e)
        ctx.tile_measurements_stream = None


def _prepare_acquisition(
    message: str,
    client_addr,
    hardware: PycromanagerHardware,
    config_manager,
    logger,
    update_progress: Callable,
    set_state: Callable,
    is_cancelled: Callable,
    request_manual_focus: Optional[Callable] = None,
    request_hardware_error_recovery: Optional[Callable] = None,
    request_saturation_decision: Optional[Callable] = None,
    connection_config_path: Optional[str] = None,
) -> AcquisitionContext:
    """Parse message, load configs, setup BG/WB/Z-stack, create output dirs.

    Returns a populated AcquisitionContext. Raises on any setup failure.
    """
    logger.info(f"=== ACQUISITION WORKFLOW STARTED for client {client_addr} ===")

    # Stop live mode if running - JAI camera properties cannot be changed during live streaming
    try:
        hardware.camera.stop_if_streaming()
        logger.info("Ensured camera not streaming before acquisition")
    except Exception as e:
        logger.warning(f"Could not stop live/sequence mode: {e}")

    # Invalidate camera settings state so first apply_settings() writes
    # all properties to hardware (defensive -- state may be stale from
    # live mode or manual adjustments).
    hardware.camera.invalidate_settings_state()

    # Parse the acquisition parameters
    params = parse_acquisition_message(message)

    logger.info("Acquisition parameters:")
    logger.info(f"  Client: {client_addr}")
    logger.info(f"  Sample label: {params['sample_label']}")
    logger.info(f"  Scan type: {params['scan_type']}")
    logger.info(f"  Region: {params['region_name']}")
    if params.get("channels"):
        logger.info(f"  Channels: {params['channels']}")
        logger.info(f"  Channel exposures: {params['channel_exposures']} ms")
        if params.get("channel_intensities"):
            logger.info(f"  Channel intensity overrides: {params['channel_intensities']}")
    else:
        logger.info(f"  Angles: {params['angles']} degrees")
        logger.info(f"  Exposures: {params['exposures']} ms")

    # Load the yaml file
    if not params["yaml_file_path"]:
        raise ValueError("YAML file path is required")
    if not Path(params["yaml_file_path"]).exists():
        raise FileNotFoundError(f"YAML file {params['yaml_file_path']} does not exist")

    # Load configuration using the config manager
    ppm_settings = config_manager.load_config_file(params["yaml_file_path"])
    loci_rsc_file = str(Path(params["yaml_file_path"]).parent / "resources" / "resources_LOCI.yml")
    loci_resources = config_manager.load_config_file(loci_rsc_file)
    ppm_settings.update(loci_resources)
    hardware.settings = ppm_settings

    # SAFETY WARNING: Check if ACQUIRE yaml differs from CONFIG
    if connection_config_path:
        acquire_yaml = Path(params["yaml_file_path"]).resolve()
        connection_yaml = Path(connection_config_path).resolve()
        if acquire_yaml != connection_yaml:
            logger.warning("=" * 80)
            logger.warning("CONFIG MISMATCH WARNING")
            logger.warning(f"Connection CONFIG:  {connection_yaml}")
            logger.warning(f"ACQUIRE --yaml:     {acquire_yaml}")
            logger.warning("ACQUIRE yaml has overridden connection config for this acquisition")
            logger.warning("This may cause unexpected behavior or hardware misconfiguration!")
            logger.warning("=" * 80)

    # Re-initialize microscope-specific methods with updated settings
    if hasattr(hardware, "_initialize_microscope_methods"):
        hardware._initialize_microscope_methods()
        logger.info("Re-initialized hardware methods with updated settings")

    # Apply acquisition profile mode setup
    scan_type = params.get("scan_type", "")
    if hasattr(hardware, "apply_mode_setup"):
        hardware.apply_mode_setup(scan_type)

    # Try to load and apply JAI white balance settings if available
    wb_calibration_folder = params.get("white_balance_calibration_folder")
    if wb_calibration_folder:
        mod_cfg = get_modality_config(params.get("scan_type", ""))
        wb_modality = mod_cfg.wb_settings_key or params.get("scan_type", "").split("_")[0].lower()
        wb_objective = params.get("objective", "default")
        wb_detector = params.get("detector", "default")
        load_and_apply_white_balance_settings(
            hardware=hardware,
            calibration_folder=wb_calibration_folder,
            detector=wb_detector,
            modality=wb_modality,
            objective=wb_objective,
            logger=logger,
        )

    # Extract modality from scan type
    modality = BackgroundCorrectionUtils.get_modality_from_scan_type(params["scan_type"])
    mod_config = get_modality_config(params.get("scan_type", ""))
    logger.info(f"Using modality: {modality}")

    # LC-PolScope: refuse a state plan the reconstruction cannot use, before
    # anything moves. All five states, one exposure.
    from microscope_command_server.modality.lcpolscope import (
        LCPOLSCOPE_CONFIG,
        state_plan_problems,
    )

    if mod_config is LCPOLSCOPE_CONFIG and params.get("channels"):
        library_ids = [
            str(c.get("id"))
            for c in ((ppm_settings.get("modalities", {}) or {}).get("lcpolscope", {}) or {}).get(
                "channels", []
            )
            or []
            if isinstance(c, dict) and c.get("id")
        ]
        problems = state_plan_problems(
            params.get("channels"), params.get("channel_exposures"), library_ids
        )
        if problems:
            raise ValueError("LC-PolScope acquisition refused: " + "; ".join(problems) + ".")

    # Get processing settings from parameters
    background_correction_enabled = params.get("background_correction_enabled", False)
    background_correction_method = params.get("background_correction_method", "divide")
    refuse_unavailable_background_method(
        background_correction_enabled, background_correction_method
    )
    params["background_correction_raw_requested"] = raw_tiles_requested(
        background_correction_enabled, background_correction_method, params.get("scan_type")
    )
    if params["background_correction_raw_requested"]:
        logger.warning(RAW_TILES_WARNING)
        background_correction_enabled = False
    background_disabled_angles = params.get("background_disabled_angles", [])
    white_balance_enabled = params.get("white_balance_enabled", True)
    save_raw_tiles = params.get("save_raw", False)
    logger.info(f"Save raw tiles: {save_raw_tiles}")

    # Z-stack parameters
    z_stack_enabled = params.get("z_stack", False)
    z_offsets = [0.0]
    projection_fn = None
    preserve_z_planes = False
    logger.info(
        "Z-stack check: z_stack=%s, z_start=%s, z_end=%s, z_step=%s, z_projection=%s",
        z_stack_enabled,
        params.get("z_start"),
        params.get("z_end"),
        params.get("z_step"),
        params.get("z_projection"),
    )
    if z_stack_enabled:
        z_start_abs = params.get("z_start")
        z_end_abs = params.get("z_end")
        z_step = params.get("z_step")

        if z_start_abs is not None and z_end_abs is not None and z_step is not None:
            z_total_range = abs(z_end_abs - z_start_abs)
        elif z_step is not None:
            z_total_range = 0
        else:
            z_total_range = 0

        if z_step is None or z_step <= 0:
            logger.warning(
                "Z-stack enabled but z_step is missing or invalid (step=%s). "
                "Continuing in 2D mode.",
                z_step,
            )
            z_stack_enabled = False
        elif z_total_range <= 0:
            logger.warning(
                "Z-stack range is zero or negative (start=%s, end=%s). " "Continuing in 2D mode.",
                z_start_abs,
                z_end_abs,
            )
            z_stack_enabled = False
        else:
            from microscope_command_server.acquisition.projections import (
                generate_z_offsets,
                get_projection,
                resolve_projection,
            )

            z_offsets = generate_z_offsets(z_total_range, z_step)
            projection_name = params.get("z_projection", "max")
            if projection_name == "none":
                # Preserve every Z-plane instead of projecting. The stitcher
                # reassembles them (and timepoints) into a 5D mosaic.
                projection_fn = None
                preserve_z_planes = True
                logger.info(
                    "Z-stack: %d planes over +/-%.1f um (step=%.1f), projection=none "
                    "(preserving raw planes for 5D stitching)",
                    len(z_offsets),
                    z_total_range / 2,
                    z_step,
                )
            else:
                try:
                    # resolve_projection, not get_projection: EDF carries user
                    # tuning (metric / window / index smoothing) that the plain
                    # registry signature cannot express.
                    projection_fn = resolve_projection(projection_name, params)
                except (KeyError, ValueError) as e:
                    logger.error("Invalid z_projection: %s. Falling back to 'max'.", e)
                    projection_fn = get_projection("max")
                    projection_name = "max"
                logger.info(
                    "Z-stack: %d planes over +/-%.1f um (step=%.1f), projection=%s",
                    len(z_offsets),
                    z_total_range / 2,
                    z_step,
                    projection_name,
                )

    # Log background correction configuration
    if background_correction_enabled:
        logger.info(f"Background correction enabled with method: {background_correction_method}")
        if background_disabled_angles:
            logger.info(
                f"Background correction will be disabled for angles: {background_disabled_angles}"
            )
    else:
        logger.info("Background correction disabled")

    if background_correction_enabled and white_balance_enabled:
        logger.info(
            "Both background correction and white balance enabled "
            "(backgrounds must be captured with matching WB settings)"
        )

    # ======= BACKGROUND CORRECTION SETUP =======
    background_images = {}
    background_scaling_factors = {}
    background_wb_coeffs = {}
    channel_background_images: Dict[str, Any] = {}
    lcps_background_provenance: Dict[str, Any] = {}

    if background_correction_enabled:
        # The client resolves the folder (background profile, detector, modality, magnification,
        # white balance mode) and sends it; the server never derives one. Without --bg-folder
        # there is nothing to load, and the run is uncorrected.
        background_dir = None
        if params.get("background_folder"):
            background_dir = Path(params["background_folder"])
            logger.info(
                "Using background folder from message: %s (background profile: %s)",
                background_dir,
                params.get("background_profile") or "not given",
            )
        else:
            logger.warning(
                "Background correction requested without --bg-folder; acquiring uncorrected"
            )

        # Load background images if directory is valid
        if background_dir and background_dir.exists():
            logger.info(f"Loading background images from: {background_dir}")
            if params.get("channels") and not params["angles"]:
                # A channel acquisition (fluorescence, LC-PolScope) has per-channel files only,
                # loaded below. The angle loader would look for 0.0.tif and log "not found ...
                # disabling background correction" for a folder that is fine. The angle flag
                # still goes False, as it always did for a channel modality.
                background_correction_enabled = False
            else:
                bg_load_angles = params["angles"] if params["angles"] else [0.0]
                background_images, background_scaling_factors, background_wb_coeffs = (
                    BackgroundCorrectionUtils.load_background_images(
                        background_dir, bg_load_angles, logger
                    )
                )

                if background_images:
                    logger.info(f"Loaded {len(background_images)} background images")
                else:
                    logger.warning("No background images found - disabling background correction")
                    background_correction_enabled = False

            # Opt-in per-channel background loading for multi-channel widefield IF
            if params.get("channels"):
                try:
                    import skimage.io as _skio

                    for cid in params["channels"]:
                        candidates = [
                            background_dir / cid / "background.tif",
                            background_dir / f"{cid}.tif",
                            background_dir / f"{cid}.tiff",
                        ]
                        for candidate in candidates:
                            if candidate.exists():
                                try:
                                    channel_background_images[cid] = _skio.imread(str(candidate))
                                    logger.info(
                                        "Loaded channel background for %s from %s",
                                        cid,
                                        candidate,
                                    )
                                    break
                                except Exception as load_e:
                                    logger.warning(
                                        "Failed to load channel background %s: %s",
                                        candidate,
                                        load_e,
                                    )
                    if channel_background_images:
                        logger.info(
                            "Loaded %d per-channel backgrounds for widefield IF "
                            "(missing channels will acquire uncorrected)",
                            len(channel_background_images),
                        )
                    else:
                        logger.info(
                            "No per-channel backgrounds found under %s -- "
                            "channel acquisition will run without flat-field correction",
                            background_dir,
                        )
                except Exception as e:
                    logger.warning("Per-channel background load failed: %s", e)

            # LC-PolScope: the five states are a Stokes-space background, valid only
            # for the LC calibration they were collected under. Check before use.
            if channel_background_images:
                lcps_background_provenance = _check_lcpolscope_background(
                    modality,
                    background_dir,
                    ppm_settings,
                    params,
                    channel_background_images,
                    logger,
                )
        elif background_dir is not None:
            logger.warning(f"Background directory not found: {background_dir}")
            logger.warning("Disabling background correction")
            background_correction_enabled = False
        else:
            background_correction_enabled = False

    # ======= FLAT-FIELD PROFILE SETUP =======
    # The alternative to background images: QPSC sends one or the other, and a run never gets both.
    # The keys are channel ids, so a profile set fitted per channel is applied per channel.
    flatfield = FlatfieldCorrector.load(
        flatfield_folder_for_run(
            params["background_correction_raw_requested"], params.get("flatfield_folder")
        ),
        params.get("channels") or (),
    )
    params["flatfield_loaded"] = flatfield.loaded
    if flatfield.loaded and (background_images or channel_background_images):
        logger.warning("Flat-field profiles chosen: ignoring the background images also sent")
        background_images, channel_background_images = {}, {}
        background_correction_enabled = False

    # What actually happened, for acquisition_metadata.json: the request said "correct", but
    # a missing folder or file turns correction off here, and that used to be recorded nowhere.
    # Per-channel correction is gated only on the channel backgrounds that loaded (the angle
    # flag above goes False for a channel modality, which has no angle files), so "applied"
    # means: correction was requested and something loaded for it.
    params["background_correction_applied"] = bool(
        params.get("background_correction_enabled")
        and (background_images or channel_background_images)
    )
    params["background_angles_loaded"] = sorted(float(a) for a in background_images)
    params["background_channels_loaded"] = sorted(channel_background_images)

    # ======= WHITE BALANCE SETUP =======
    angles_wb = {}

    wb_mode = params.get("wb_mode")
    if wb_mode is None:
        wb_enabled = params.get("white_balance_enabled", True)
        wb_per_angle = params.get("white_balance_per_angle", False)
        if not wb_enabled:
            wb_mode = "off"
        elif wb_per_angle:
            wb_mode = "per_angle"
        else:
            raise ValueError(
                "No --wb-mode specified in acquisition request. "
                "White balance mode must be explicitly chosen by the user: "
                "camera_awb, simple, or per_angle. "
                "Update the client to always send --wb-mode."
            )
    logger.info(f"White balance mode: {wb_mode}")

    _wb_mod_check = get_modality_config(params.get("scan_type", ""))
    if wb_mode != "off" and _wb_mod_check.wb_settings_key is None:
        logger.info(
            "White balance mode '%s' requested but modality has no WB settings key "
            "(monochrome or single-channel modality). Forcing wb_mode='off'.",
            wb_mode,
        )
        wb_mode = "off"

    white_balance_enabled = wb_mode != "off"
    white_balance_per_angle = wb_mode == "per_angle"

    # Auto-detect JAI camera
    is_jai_camera = False
    try:
        camera_name = hardware.get_camera_name()
        is_jai_camera = hardware.camera.supports_per_channel_exposure()
        if is_jai_camera:
            logger.info(f"Per-channel camera detected: {camera_name}")
    except Exception as e:
        logger.debug(f"Could not detect camera type: {e}")

    # Load JAI hardware white balance calibration
    jai_calibration = None
    simple_wb_data = None
    simple_wb_analog_red = 1.0
    simple_wb_analog_blue = 1.0
    camera_awb_gains = {}
    _wb_mod_config = get_modality_config(params.get("scan_type", ""))
    base_modality = _wb_mod_config.wb_settings_key or params["scan_type"].split("_")[0].lower()

    if wb_mode == "camera_awb":
        logger.info(
            "Camera AWB mode: ensure AWB was configured in MicroManager's "
            "Device Property Browser before starting acquisition."
        )
        jai_calibration = load_jai_calibration_from_imageprocessing(
            config_path=Path(params["yaml_file_path"]),
            per_angle=True,
            modality=base_modality,
            objective=params.get("objective"),
            detector=params.get("detector"),
            logger=logger,
            wb_folder=params.get("wb_folder"),
        )
        if is_jai_camera:
            try:
                hardware.camera.disable_individual_exposure()
                hardware.camera.disable_individual_gain()
                logger.info(
                    "Camera AWB mode: disabled per-channel exposure/gain (preserving AWB analog gains)"
                )
            except Exception as e:
                logger.warning(f"Could not configure camera AWB mode: {e}")
        if jai_calibration:
            logger.info("Camera AWB: loaded unified gains from calibration for brightness control")
        else:
            logger.info("Camera AWB: no calibration data found, using client exposures only")
        if jai_calibration and "angles" in jai_calibration:
            for angle_name, angle_data in jai_calibration["angles"].items():
                gains = angle_data.get("gains", {})
                camera_awb_gains[angle_name] = gains.get("unified_gain", 1.0)
            logger.info(f"Camera AWB unified gains: {camera_awb_gains}")
        jai_calibration = None  # Don't use per-channel calibration in acquisition loop

    elif wb_mode == "simple":
        if is_jai_camera:
            try:
                hardware.camera.clear_awb_corrections()
                hardware.camera.disable_individual_exposure()
                hardware.camera.disable_individual_gain()
                logger.info("Simple WB: cleared AWB + disabled individual mode")
            except Exception as e:
                logger.warning(f"Could not clear AWB corrections before simple WB: {e}")
        jai_calibration = load_jai_calibration_from_imageprocessing(
            config_path=Path(params["yaml_file_path"]),
            per_angle=True,
            modality=base_modality,
            objective=params.get("objective"),
            detector=params.get("detector"),
            logger=logger,
            wb_folder=params.get("wb_folder"),
        )
        if jai_calibration:
            logger.info("Simple WB: loaded per-angle calibration as base for ratio-scaling")
            uncrossed_gains = (
                jai_calibration.get("angles", {}).get("uncrossed", {}).get("gains", {})
            )
            simple_wb_analog_red = uncrossed_gains.get("analog_red", 1.0)
            simple_wb_analog_blue = uncrossed_gains.get("analog_blue", 1.0)
            logger.info(
                f"Simple WB: analog gains from uncrossed calibration: "
                f"R={simple_wb_analog_red:.3f}, B={simple_wb_analog_blue:.3f}"
            )
            simple_wb_data = load_simple_wb_from_imageprocessing(
                config_path=Path(params["yaml_file_path"]),
                modality=base_modality,
                objective=params.get("objective"),
                detector=params.get("detector"),
                logger=logger,
                wb_folder=params.get("wb_folder"),
            )
            if simple_wb_data:
                logger.info(
                    f"Simple WB: loaded pre-computed scales for {len(simple_wb_data.get('angles', {}))} angles"
                )
            else:
                logger.info(
                    "Simple WB: no pre-computed data, will use uncrossed ratios with exposure_scale"
                )
        else:
            logger.warning(
                "Simple WB mode requested but no Mode 3 calibration found! "
                "Run 'PPM White Balance Calibration' first."
            )

    elif wb_mode == "per_angle":
        if is_jai_camera:
            try:
                hardware.camera.clear_awb_corrections()
                hardware.camera.disable_individual_exposure()
                hardware.camera.disable_individual_gain()
                logger.info("Per-angle WB: cleared AWB + disabled individual mode")
            except Exception as e:
                logger.warning(f"Could not clear AWB corrections before per-angle WB: {e}")
        jai_calibration = load_jai_calibration_from_imageprocessing(
            config_path=Path(params["yaml_file_path"]),
            per_angle=True,
            modality=base_modality,
            objective=params.get("objective"),
            detector=params.get("detector"),
            logger=logger,
            wb_folder=params.get("wb_folder"),
        )
        if jai_calibration:
            logger.info(
                f"Per-angle WB: loaded calibration "
                f"for {base_modality}/{params.get('objective')}/{params.get('detector')}"
            )
        else:
            if is_jai_camera:
                logger.warning(
                    "JAI camera detected but no calibration found! "
                    "Run 'White Balance Calibration' for proper color balance."
                )
            logger.info("No JAI calibration found - using software white balance")
    else:
        logger.info("White balance disabled (wb_mode=%s)", wb_mode)

    if white_balance_enabled:
        if background_wb_coeffs:
            angles_wb = {angle: list(coeffs) for angle, coeffs in background_wb_coeffs.items()}
            logger.info(
                "Software WB: using background-derived coefficients for %d angles",
                len(angles_wb),
            )
        else:
            mod_config = get_modality_config(modality)
            angle_mapping = mod_config.name_to_angle if mod_config.name_to_angle else {}
            if angle_mapping:
                angles_wb = {v: [1.0, 1.0, 1.0] for v in angle_mapping.values()}
            else:
                angles_wb = {0.0: [1.0, 1.0, 1.0]}
            logger.info(
                "Software WB: no background-derived coefficients; using neutral [1,1,1] for %d angles",
                len(angles_wb),
            )

        if white_balance_per_angle:
            logger.info(f"Using per-angle white balance for {len(angles_wb)} angles")
        else:
            uncrossed_profile = angles_wb.get(90.0, [1.0, 1.0, 1.0])
            logger.info(f"Using single white balance profile for all angles: {uncrossed_profile}")
            for angle in params.get("angles", []):
                angles_wb[angle] = uncrossed_profile

    # Save starting position
    starting_position = hardware.get_current_position()

    # Set up output paths
    project_path = Path(params["projects_folder_path"]) / params["sample_label"]
    output_path = project_path / params["scan_type"] / params["region_name"]
    if not output_path.exists():
        output_path.mkdir(parents=True, exist_ok=True)
        logger.info(f"Created output directory: {output_path}")

    # Before the first tile, so a canceled run keeps the record too.
    params["polscope_record"] = _preserve_lcpolscope_record(
        modality, output_path, ppm_settings, lcps_background_provenance, logger
    )

    # Read tile positions
    tile_config_path = output_path / "TileConfiguration.txt"
    positions = TileConfigUtils.read_tile_config(tile_config_path, hardware.core)

    if not positions:
        raise RuntimeError(f"No tile positions found in {tile_config_path}")

    xy_positions = [(pos.x, pos.y) for pos, filename in positions]

    # Create angle subdirectories
    if params["angles"]:
        for angle in params["angles"]:
            angle_dir = output_path / str(angle)
            angle_dir.mkdir(exist_ok=True)
            shutil.copy2(tile_config_path, angle_dir / "TileConfiguration.txt")

    # Create channel subdirectories
    if params.get("channels"):
        for cid in params["channels"]:
            channel_dir = output_path / str(cid)
            channel_dir.mkdir(exist_ok=True)
            shutil.copy2(tile_config_path, channel_dir / "TileConfiguration.txt")

    # Calculate total images and update progress
    n_z_planes = len(z_offsets)
    n_channels = len(params.get("channels", []) or [])
    if n_channels > 0:
        n_steps_per_tile = n_channels
    elif params.get("angles"):
        n_steps_per_tile = len(params["angles"])
    else:
        n_steps_per_tile = 1
    n_angles = len(params["angles"]) if params["angles"] else 1
    # Time-lapse multiplier. For single-pass acquisitions (the default),
    # n_timepoints=1 and total_images / log line are unchanged.
    n_timepoints = int(params.get("n_timepoints", 1))
    if n_timepoints < 1:
        logger.warning("n_timepoints=%d is invalid; clamping to 1", n_timepoints)
        n_timepoints = 1
    total_images = len(positions) * n_z_planes * n_steps_per_tile * n_timepoints

    update_progress(0, total_images)
    if n_timepoints > 1:
        interval_seconds = float(params.get("interval_seconds", 0.0))
        logger.info(
            f"Starting time-lapse acquisition of {total_images} total images "
            f"({n_timepoints} timepoints x {len(positions)} positions x "
            f"{n_z_planes} Z-planes x {n_angles} angles, "
            f"interval={interval_seconds:.1f}s)"
        )
    else:
        logger.info(
            f"Starting acquisition of {total_images} total images "
            f"({len(positions)} positions x {n_z_planes} Z-planes x {n_angles} angles)"
        )

    metadata_txt_for_positions = output_path / "image_positions_metadata.txt"

    # PPM high-bit-depth capture (opt-in). Only honored for PPM on a camera that
    # implements set_high_bit_mode (the JAI). Resolve the full-scale of the
    # high-bit data so the biref dark-mask and sum normalization scale correctly.
    ppm_high_bit_depth = bool(params.get("ppm_high_bit_depth", False))
    ppm_high_bit_input_max = None
    if ppm_high_bit_depth:
        if not hasattr(hardware.camera, "set_high_bit_mode"):
            logger.warning(
                "PPM high-bit-depth requested but camera %s has no "
                "set_high_bit_mode; staying at 8-bit.",
                getattr(hardware.camera, "get_name", lambda: "?")(),
            )
            ppm_high_bit_depth = False
        else:
            hb_cfg = getattr(hardware.camera, "_detector_config", {}).get("high_bit_depth", {})
            data_max = hb_cfg.get("data_max")
            if data_max is None and hb_cfg.get("bit_depth"):
                data_max = (2 ** int(hb_cfg["bit_depth"])) - 1
            ppm_high_bit_input_max = float(data_max) if data_max else None
            logger.info(
                "PPM high-bit-depth ENABLED (input_max=%s). PPM angle frames "
                "will be captured at the camera's high-bit PixelFormat.",
                ppm_high_bit_input_max,
            )

    # Build and return context
    return AcquisitionContext(
        params=params,
        hardware=hardware,
        config_manager=config_manager,
        logger=logger,
        client_addr=client_addr,
        output_path=output_path,
        modality=modality,
        mod_config=mod_config,
        ppm_settings=ppm_settings,
        positions=positions,
        xy_positions=xy_positions,
        total_images=total_images,
        background_correction_enabled=background_correction_enabled,
        background_correction_method=background_correction_method,
        flatfield=flatfield,
        background_disabled_angles=background_disabled_angles,
        background_images=background_images,
        background_scaling_factors=background_scaling_factors,
        channel_background_images=channel_background_images,
        lcps_background_provenance=lcps_background_provenance,
        white_balance_enabled=white_balance_enabled,
        white_balance_per_angle=white_balance_per_angle,
        wb_mode=wb_mode,
        angles_wb=angles_wb,
        jai_calibration=jai_calibration,
        simple_wb_data=simple_wb_data,
        camera_awb_gains=camera_awb_gains,
        is_jai_camera=is_jai_camera,
        simple_wb_analog_red=simple_wb_analog_red,
        simple_wb_analog_blue=simple_wb_analog_blue,
        ppm_high_bit_depth=ppm_high_bit_depth,
        ppm_high_bit_input_max=ppm_high_bit_input_max,
        z_stack_enabled=z_stack_enabled,
        z_offsets=z_offsets,
        z_center=_stack_center_for_run(params, z_stack_enabled, logger),
        projection_fn=projection_fn,
        save_raw_tiles=save_raw_tiles,
        preserve_z_planes=preserve_z_planes,
        n_timepoints=n_timepoints,
        interval_seconds=float(params.get("interval_seconds", 0.0)),
        t_projection=_resolve_time_projection(params.get("t_projection"), n_timepoints, logger),
        t_order=_resolve_time_order(
            params.get("t_order"), n_timepoints, z_stack_enabled, preserve_z_planes, logger
        ),
        output_format=str(params.get("output_format", "ome-per-t")),
        hint_z=params.get("hint_z"),
        safe_z=params.get("safe_z"),
        metadata_txt_for_positions=metadata_txt_for_positions,
        update_progress=update_progress,
        set_state=set_state,
        is_cancelled=is_cancelled,
        request_manual_focus=request_manual_focus,
        request_hardware_error_recovery=request_hardware_error_recovery,
        request_saturation_decision=request_saturation_decision,
        starting_position=starting_position,
        # First tile of this region, in stage um. Only the batch path uses it, but it
        # is cheap and unconditional so the two paths cannot disagree about what
        # "this region" means.
        region_origin=(xy_positions[0][0], xy_positions[0][1]) if xy_positions else None,
        batch_acquire=bool(params.get("batch_acquire", False)),
    )


def _restrict_af_plan_to_tissue(
    af_positions: List[int],
    allow: set,
    xy_positions: List[Tuple[float, float]],
    af_min_distance: float,
    preferred_af_tile: Optional[int],
    logger,
) -> List[int]:
    """Keep the planned autofocus lattice, but only on tiles the client's macro image
    shows holding tissue.

    Each planned index off the allow-list is replaced by the nearest allow-listed tile
    (by XY distance) not already planned, so the spread of the lattice survives; a
    planned point with no allow-listed tile within ``af_min_distance`` is dropped. The
    preferred tile, when it is on the list, stays first: it is where the
    pre-acquisition search starts.

    An EMPTY allow-list means the client scored the region and found no tissue: the plan
    becomes the preferred tile alone (or the first planned tile), with a warning, so one
    search still runs rather than a lattice of searches on glass.

    Why this is done here and not in microscope_control: the lattice planner is shared
    hardware code with no notion of tissue, and the allow-list is a client-side fact.
    On 2026-10-27 a sparse LC-PolScope region drew 28 searches, most on bare glass,
    because the plan, the safety nets and the deferral all chose by distance alone
    while the camera-side texture gate read glass and tissue alike (0.014 either way).
    """
    n = len(xy_positions)
    allow_in_range = sorted(i for i in allow if 0 <= i < n)
    if not allow_in_range:
        if preferred_af_tile is not None and 0 <= preferred_af_tile < n:
            keep = [preferred_af_tile]
        else:
            keep = list(af_positions[:1])
        logger.warning(
            "No tile in this region holds tissue by the client's macro image; autofocus "
            "plan reduced to %s (the preferred tile) -- one search, no lattice",
            keep,
        )
        return keep

    xy = np.asarray(xy_positions, dtype=float)
    allow_xy = xy[allow_in_range]
    planned: List[int] = []
    moved = 0
    dropped = 0
    for idx in af_positions:
        if idx in allow:
            if idx not in planned:
                planned.append(idx)
            continue
        if idx < 0 or idx >= n:
            dropped += 1
            continue
        dist = np.hypot(allow_xy[:, 0] - xy[idx, 0], allow_xy[:, 1] - xy[idx, 1])
        chosen = None
        for k in np.argsort(dist):
            cand = allow_in_range[int(k)]
            if cand in planned:
                continue
            if af_min_distance > 0 and dist[k] > af_min_distance:
                break
            chosen = cand
            break
        if chosen is None:
            dropped += 1
        else:
            planned.append(chosen)
            moved += 1
    if not planned:
        # Every planned point was dropped: keep one search on tissue rather than none.
        planned = [preferred_af_tile if preferred_af_tile in allow else allow_in_range[0]]
    if preferred_af_tile in planned and planned[0] != preferred_af_tile:
        planned.remove(preferred_af_tile)
        planned.insert(0, preferred_af_tile)
    logger.info(
        "Autofocus positions after tissue filter (%d/%d tiles): %s (%d moved off glass, "
        "%d dropped; %d tiles hold tissue by WSI)",
        len(planned),
        n,
        planned,
        moved,
        dropped,
        len(allow_in_range),
    )
    return planned


def _apply_tissue_allow_list(
    pos_idx: int,
    needs_af: bool,
    allow: Optional[set],
    wanted_since_glass: bool,
    af_benchmark: bool = False,
) -> Tuple[bool, Optional[str], bool, Optional[str]]:
    """The one rule the allow-list adds to the per-tile decision: no focus search starts
    on a tile outside it, whatever the plan or the safety nets asked for.

    Returns ``(needs_af, af_type, wanted_since_glass, log_line)``. ``af_type`` is
    ``"skipped-glass"`` for a tile the search was withheld from and None otherwise
    (the caller keeps its own). A search that was due on a glass tile -- planned, or
    forced by the index/spatial safety nets -- is remembered in ``wanted_since_glass``
    and runs on the next allow-listed tile instead, so a long run of glass still ends
    in a fresh measurement at the first tissue after it. ``af_benchmark`` is a
    diagnostic that times every tile and is left alone.
    """
    if allow is None or af_benchmark:
        return needs_af, None, wanted_since_glass, None
    if pos_idx not in allow:
        line = f"  No tissue in tile {pos_idx} by WSI -- no focus search"
        if needs_af:
            line += " (a search was due here; owed to the next tissue tile)"
        return False, "skipped-glass", wanted_since_glass or needs_af, line
    if needs_af:
        return True, None, False, None
    if wanted_since_glass:
        return (
            True,
            None,
            False,
            f"  Forcing AF: deferred from glass tile(s) to tissue tile {pos_idx}",
        )
    return False, None, False, None


def _next_tissue_tile_for_deferral(
    pos_idx: int,
    proposed: Optional[int],
    allow: Optional[set],
    xy_positions: List[Tuple[float, float]],
    af_min_distance: float,
    logger,
) -> Optional[int]:
    """Keep a deferred autofocus on the allow-list.

    ``defer_autofocus_to_next_tile`` picks the next tile in scan order at least
    ``0.7 * af_min_distance`` away, by distance alone. With an allow-list, the first
    such tile that is ALSO on the list is taken instead; with none, the search is not
    queued, and the log says so.
    """
    if allow is None or proposed is None or proposed in allow:
        return proposed
    if not allow or pos_idx >= len(xy_positions):
        logger.info(
            "Deferred autofocus from tile %d not queued: no tissue tile by WSI to defer to",
            pos_idx,
        )
        return None
    cx, cy = xy_positions[pos_idx]
    for cand in range(pos_idx + 1, len(xy_positions)):
        if cand not in allow:
            continue
        x, y = xy_positions[cand]
        if np.hypot(x - cx, y - cy) >= af_min_distance * 0.7:
            logger.info(
                "Deferring autofocus from tile %d to tissue tile %d (tile %d is glass by WSI)",
                pos_idx,
                cand,
                proposed,
            )
            return cand
    logger.info(
        "Deferred autofocus from tile %d not queued: no tissue tile by WSI far enough ahead",
        pos_idx,
    )
    return None


def _nearest_tissue_tile_to_centre(
    allow: Optional[set], tried: set, xy_positions: List[Tuple[float, float]]
) -> Optional[int]:
    """The allow-listed tile nearest the region centre that has not been searched yet,
    for the pre-acquisition tissue search; None when there is none (or no list)."""
    if not allow or not xy_positions:
        return None
    centre = np.mean(np.asarray(xy_positions, dtype=float), axis=0)
    best = None
    best_d = float("inf")
    for idx in sorted(allow):
        if idx in tried or idx < 0 or idx >= len(xy_positions):
            continue
        d = float(np.hypot(xy_positions[idx][0] - centre[0], xy_positions[idx][1] - centre[1]))
        if d < best_d:
            best_d = d
            best = idx
    return best


def _configure_autofocus(ctx: AcquisitionContext) -> None:
    """Load AF settings from YAML, resolve strategy, compute AF positions.

    Mutates ctx autofocus fields in-place.

    When --af-disabled was sent on the wire, this is a no-op: the YAML
    is not loaded, no AF positions are scheduled, and the per-tile
    dispatcher's `pos_idx in ctx.dynamic_af_positions` test will be
    False for every tile, killing pre-acquisition AF, drift checks, and
    the manual-focus fallback.
    """
    logger = ctx.logger
    params = ctx.params

    if params.get("af_disabled"):
        logger.warning(
            "Autofocus DISABLED for this acquisition (--af-disabled). "
            "No pre-acquisition AF, no per-tile drift checks, no manual-focus prompts. "
            "Z drift will not be corrected."
        )
        ctx.af_positions = []
        ctx.dynamic_af_positions = set()
        ctx.deferred_af_positions = set()
        ctx.completed_af_positions = []
        # No autofocus means no measurements, so there is nothing to fit. Build it
        # anyway rather than leaving the previous region's surface in place.
        ctx.focus_surface = _build_focus_surface(ctx)
        return

    fov = ctx.hardware.get_fov()

    # Load autofocus settings from separate autofocus_{microscope}.yml file
    af_n_tiles = 5
    af_search_range = 50
    af_n_steps = 11
    af_interp_strength = 100
    af_interp_kind = "quadratic"
    af_score_metric_name = "normalized_variance"
    af_channel_reduction = None
    af_texture_threshold = 0.005
    af_tissue_area_threshold = 0.2
    af_rgb_brightness_threshold = 240.0
    af_sweep_range_um = 10.0
    af_sweep_n_steps = 5
    af_edge_retries = 2
    af_gap_index_multiplier = 3
    af_gap_spatial_multiplier = 2.0
    # How far (um) an uncertain tilt may move the focus surface's prediction before the
    # surface declines to SEED tiles; checking results is not affected. Optional YAML
    # key focus_surface_max_tilt_uncertainty_um; None keeps the default of 0.5 um
    # (focus_surface.DEFAULT_MAX_TILT_UNCERTAINTY_UM).
    af_surface_max_tilt_uncertainty_um = None

    current_objective = params.get("objective", "")
    af_settings_found = False

    # Derive autofocus config path from main config path
    config_path = Path(params["yaml_file_path"])
    config_name = config_path.stem
    microscope_name = config_name.replace("config_", "")
    autofocus_file = config_path.parent / f"autofocus_{microscope_name}.yml"

    if not autofocus_file.exists():
        raise RuntimeError(
            f"Autofocus configuration file not found: {autofocus_file}\n"
            f"Cannot proceed with acquisition - autofocus settings are required for objective '{current_objective}'.\n"
            f"Please create the autofocus configuration file with settings for your objectives."
        )

    with open(autofocus_file, "r") as f:
        autofocus_config = yaml.safe_load(f)
    # The acquisition Z band's tuning values (scope-wide, not per objective).
    ctx.z_band_settings, ctx.z_band_problem = ZBandSettings.from_section(
        (autofocus_config or {}).get("z_band")
    )

    # Find settings for current objective
    af_settings_list = autofocus_config.get("autofocus_settings", [])
    af_setting = None
    for _af_setting in af_settings_list:
        if _af_setting.get("objective") == current_objective:
            af_setting = _af_setting
            af_n_tiles = af_setting.get("n_tiles", af_n_tiles)
            af_search_range = af_setting.get("search_range_um", af_search_range)
            af_n_steps = af_setting.get("n_steps", af_n_steps)
            af_interp_strength = af_setting.get("interp_strength", af_interp_strength)
            af_interp_kind = af_setting.get("interp_kind", af_interp_kind)
            af_score_metric_name = af_setting.get("score_metric", af_score_metric_name)
            af_channel_reduction = af_setting.get("channel_reduction", af_channel_reduction)
            af_texture_threshold = af_setting.get("texture_threshold", af_texture_threshold)
            af_tissue_area_threshold = af_setting.get(
                "tissue_area_threshold", af_tissue_area_threshold
            )
            af_rgb_brightness_threshold = af_setting.get(
                "rgb_brightness_threshold", af_rgb_brightness_threshold
            )
            af_sweep_range_um = af_setting.get("sweep_range_um", af_sweep_range_um)
            af_sweep_n_steps = af_setting.get("sweep_n_steps", af_sweep_n_steps)
            af_edge_retries = af_setting.get("edge_retries", af_edge_retries)
            af_gap_index_multiplier = af_setting.get(
                "gap_index_multiplier", af_gap_index_multiplier
            )
            af_gap_spatial_multiplier = af_setting.get(
                "gap_spatial_multiplier", af_gap_spatial_multiplier
            )
            af_surface_max_tilt_uncertainty_um = af_setting.get(
                "focus_surface_max_tilt_uncertainty_um", af_surface_max_tilt_uncertainty_um
            )
            # Legacy support: old adaptive_initial_step_um -> sweep_range_um
            if "adaptive_initial_step_um" in af_setting and "sweep_range_um" not in af_setting:
                af_sweep_range_um = af_setting["adaptive_initial_step_um"] * 2
            logger.info(
                f"Loaded autofocus settings for {current_objective}: "
                f"n_steps={af_n_steps}, search_range={af_search_range}um, n_tiles={af_n_tiles}, "
                f"interp_strength={af_interp_strength}, interp_kind={af_interp_kind}, "
                f"score_metric={af_score_metric_name}, "
                f"channel_reduction={af_channel_reduction or 'camera default'}, "
                f"texture_threshold={af_texture_threshold}, tissue_area_threshold={af_tissue_area_threshold}, "
                f"rgb_brightness_threshold={af_rgb_brightness_threshold}, "
                f"sweep: range={af_sweep_range_um}um, n_steps={af_sweep_n_steps}, "
                f"edge_retries={af_edge_retries}, "
                f"gap_index_mult={af_gap_index_multiplier}, gap_spatial_mult={af_gap_spatial_multiplier}, "
                f"focus_surface={params.get('focus_surface_mode') or 'off'}"
            )
            af_settings_found = True
            break

    if not af_settings_found:
        available_objectives = [s.get("objective", "unknown") for s in af_settings_list]
        raise RuntimeError(
            f"No autofocus settings found for objective '{current_objective}' in {autofocus_file}\n"
            f"Available objectives in config: {available_objectives}\n"
            f"Cannot proceed with acquisition - please add autofocus settings for '{current_objective}' "
            f"or verify the objective name matches the configuration."
        )

    # Check that autofocus settings have been explicitly calibrated.
    af_calibrated = af_setting.get("calibrated", True) if af_setting else True
    if af_calibrated is False:
        raise RuntimeError(
            f"Autofocus settings for objective '{current_objective}' have not been calibrated!\n"
            f"The autofocus configuration file was generated with default placeholder values "
            f"that may not be safe for your hardware.\n"
            f"\n"
            f"To fix this:\n"
            f"  1. Open {autofocus_file}\n"
            f"  2. Adjust search_range_um and n_steps for your objective\n"
            f"  3. Set 'calibrated: true' for this objective\n"
            f"  4. Or run the Autofocus Benchmark utility from the QP Scope menu\n"
            f"\n"
            f"CRITICAL: An incorrect search_range_um can crash the objective into the sample!"
        )

    # -------- Schema v2 strategy resolution --------
    from microscope_control.autofocus.strategies import (
        build_strategy,
    )

    af_strategy = None
    af_strategy_name = None
    af_focus_channel = params.get("focus_channel")

    try:
        schema_version = (
            autofocus_config.get("schema_version", 1) if isinstance(autofocus_config, dict) else 1
        )
        strategies_library = (
            autofocus_config.get("strategies", {}) if isinstance(autofocus_config, dict) else {}
        )
        modality_bindings = (
            autofocus_config.get("modalities", {}) if isinstance(autofocus_config, dict) else {}
        )

        if schema_version >= 2 and strategies_library:
            current_modality = ctx.modality or ""
            current_modality_lower = current_modality.lower()
            best_match = None
            best_len = 0
            for mod_key in modality_bindings.keys():
                mod_key_str = str(mod_key).lower()
                if current_modality_lower.startswith(mod_key_str) and len(mod_key_str) > best_len:
                    best_match = mod_key
                    best_len = len(mod_key_str)

            if best_match is not None:
                binding = modality_bindings[best_match]
                strategy_name = binding.get("strategy", "dense_texture")
                library_entry = strategies_library.get(strategy_name, {})
                resolved_params = dict(library_entry)
                overrides_block = binding.get("overrides", {}) or {}
                if "validity_params" in overrides_block and isinstance(
                    overrides_block["validity_params"], dict
                ):
                    merged_vp = dict(library_entry.get("validity_params", {}) or {})
                    merged_vp.update(overrides_block["validity_params"])
                    resolved_params = dict(library_entry)
                    resolved_params["validity_params"] = merged_vp
                if "on_failure" in overrides_block:
                    resolved_params["on_failure"] = overrides_block["on_failure"]

                af_strategy_name = strategy_name
                af_strategy = build_strategy(strategy_name, resolved_params)
                logger.info(
                    "Autofocus strategy resolved: modality='%s' -> binding '%s' -> strategy '%s' (on_failure=%s)",
                    current_modality,
                    best_match,
                    strategy_name,
                    af_strategy.on_failure.value,
                )
            else:
                logger.info(
                    "No v2 modality binding found for '%s'; using v1 dense_texture compatibility",
                    current_modality,
                )

        # Per-acquisition override: --af-strategy CLI flag wins over YAML.
        cli_strategy_override = params.get("af_strategy")
        if cli_strategy_override:
            library_entry = (
                strategies_library.get(cli_strategy_override, {}) if strategies_library else {}
            )
            af_strategy = build_strategy(cli_strategy_override, library_entry)
            af_strategy_name = cli_strategy_override
            logger.info(
                "Autofocus strategy overridden by --af-strategy CLI flag: '%s' (on_failure=%s)",
                cli_strategy_override,
                af_strategy.on_failure.value,
            )

        # Fallback: build a DenseTextureStrategy from flat v1 fields
        if af_strategy is None:
            af_strategy = build_strategy(
                "dense_texture",
                {
                    "validity_params": {
                        "texture_threshold": af_texture_threshold,
                        "tissue_area_threshold": af_tissue_area_threshold,
                        "rgb_brightness_threshold": af_rgb_brightness_threshold,
                    },
                },
            )
            af_strategy_name = "dense_texture (v1 compat)"
            logger.info("Autofocus strategy: v1 compatibility dense_texture built from flat fields")
    except Exception as strat_err:
        logger.warning(
            "Autofocus strategy resolution failed (%s); falling back to dense_texture default",
            strat_err,
            exc_info=True,
        )
        af_strategy = build_strategy("dense_texture", {})
        af_strategy_name = "dense_texture (fallback)"

    if af_focus_channel:
        logger.info("Autofocus focus channel: %s", af_focus_channel)

    if af_n_tiles < 1:
        logger.warning(
            f"af_n_tiles={af_n_tiles} is below minimum (1), clamping to 1. "
            f"At least 1 AF position is required for overlapped I/O drain."
        )
        af_n_tiles = max(1, af_n_tiles)

    # The table the autofocus test and benchmark use too. An unmapped name is logged
    # and falls back to laplacian_variance, which reads flat on bright PPM backgrounds
    # and never brackets focus there, so the edge-retry sweep runs away.
    af_score_metric = AutofocusUtils.score_metric(af_score_metric_name)

    timing_window_size = max(10, 3 * af_n_tiles)
    logger.info(
        f"Timing window size for progress estimation: {timing_window_size} tiles "
        f"(3 x {af_n_tiles} AF positions, min 10)"
    )

    preferred_af_tile = params.get("preferred_af_tile")
    af_positions, af_min_distance = AutofocusUtils.get_autofocus_positions(
        fov,
        ctx.xy_positions,
        n_tiles=af_n_tiles,
        preferred_first_af=preferred_af_tile,
    )
    af_tissue_tiles: Optional[set] = (
        set(params.get("af_tissue_tiles") or []) if params.get("af_tissue_scored") else None
    )
    if af_tissue_tiles is not None:
        af_positions = _restrict_af_plan_to_tissue(
            af_positions,
            af_tissue_tiles,
            ctx.xy_positions,
            af_min_distance,
            preferred_af_tile,
            logger,
        )

    small_grid_override = len(ctx.xy_positions) <= 9
    if small_grid_override:
        logger.info(
            f"Small grid override: {len(ctx.xy_positions)} tiles <= 9, "
            f"autofocus at ALL positions: {af_positions} (min_distance={af_min_distance})"
        )
    else:
        pref_msg = (
            f" (preferred tile {preferred_af_tile} from WSI)"
            if preferred_af_tile is not None
            else ""
        )
        logger.info(
            f"Autofocus positions ({len(af_positions)}/{len(ctx.xy_positions)} tiles): "
            f"{af_positions} (min_distance={af_min_distance:.1f}){pref_msg}"
        )

    # Write timing metadata
    timing_metadata_path = ctx.output_path / "acquisition_metadata.txt"
    with open(timing_metadata_path, "w") as f:
        f.write(f"timing_window_size={timing_window_size}\n")
        f.write(f"af_n_tiles={len(af_positions)}\n")
        f.write(f"total_tiles={ctx.total_images}\n")
        f.write(f"af_n_steps={af_n_steps}\n")
        f.write(f"objective={current_objective}\n")
    logger.debug(
        f"Wrote timing metadata to {timing_metadata_path}: "
        f"window={timing_window_size}, af_positions={len(af_positions)}, tiles={ctx.total_images}"
    )

    # Populate ctx with all autofocus fields
    ctx.af_n_tiles = af_n_tiles
    ctx.af_n_steps = af_n_steps
    ctx.af_search_range = af_search_range
    ctx.af_interp_strength = af_interp_strength
    ctx.af_interp_kind = af_interp_kind
    ctx.af_score_metric = af_score_metric
    ctx.af_score_metric_name = af_score_metric_name
    ctx.af_channel_reduction = af_channel_reduction
    ctx.af_sweep_range_um = af_sweep_range_um
    ctx.af_sweep_n_steps = af_sweep_n_steps
    ctx.af_edge_retries = af_edge_retries
    ctx.af_gap_index_multiplier = af_gap_index_multiplier
    ctx.af_gap_spatial_multiplier = af_gap_spatial_multiplier
    ctx.af_strategy = af_strategy
    ctx.af_strategy_name = af_strategy_name
    ctx.af_focus_channel = af_focus_channel
    ctx.af_channel = params.get("af_channel")
    ctx.af_channel_exposure = params.get("af_channel_exposure")
    ctx.af_channel_intensity = params.get("af_channel_intensity")
    if ctx.af_channel:
        logger.info(
            "Dedicated focus channel: %s (exposure %s, intensity %s) -- autofocus will "
            "apply this channel before each focus attempt",
            ctx.af_channel,
            ("%.2f ms" % ctx.af_channel_exposure) if ctx.af_channel_exposure else "channel default",
            ctx.af_channel_intensity if ctx.af_channel_intensity is not None else "channel default",
        )
    ctx.af_positions = af_positions
    ctx.af_min_distance = af_min_distance
    ctx.af_tissue_tiles = af_tissue_tiles
    ctx.dynamic_af_positions = set(af_positions)
    ctx.deferred_af_positions = set()
    ctx.first_tissue_autofocus_done = False
    ctx.completed_af_positions = []
    ctx.focus_surface_max_tilt_uncertainty_um = af_surface_max_tilt_uncertainty_um
    ctx.focus_surface = _build_focus_surface(ctx)


def _build_focus_surface(ctx: "AcquisitionContext"):
    """Construct the focus surface for this region, per --focus-surface.

    Per-region, not per-run: each annotation sits on its own patch of slide and gets
    its own plane. Carrying one surface across regions would average two tissue
    heights together, which is the mistake nearest-neighbour seeding already makes at
    region boundaries.
    """
    from microscope_command_server.acquisition.focus_surface import FocusSurface, parse_mode

    logger = ctx.logger
    mode = parse_mode(ctx.params.get("focus_surface_mode"), logger)
    # Hand it the region's own extent so the spread requirement scales to the geometry:
    # a 0.5 mm-wide strip cannot produce 0.5 mm of spread and does not need to. The
    # bounds tell the tilt-uncertainty check how far a prediction can be carried.
    extent = None
    bounds = None
    if ctx.xy_positions:
        xy = np.asarray(ctx.xy_positions, dtype=float)
        extent = (
            float(np.ptp(xy[:, 0]) / 1000.0),
            float(np.ptp(xy[:, 1]) / 1000.0),
        )
        bounds = (
            float(xy[:, 0].min()),
            float(xy[:, 0].max()),
            float(xy[:, 1].min()),
            float(xy[:, 1].max()),
        )
    kwargs = {}
    tilt_limit = getattr(ctx, "focus_surface_max_tilt_uncertainty_um", None)
    if tilt_limit is not None:
        kwargs["max_tilt_uncertainty_um"] = float(tilt_limit)
    surface = FocusSurface(
        mode=mode, logger=logger, region_extent_mm=extent, region_bounds_um=bounds, **kwargs
    )
    if surface.active:
        logger.info(
            "Focus surface ENABLED in '%s' mode: a robust plane is fitted through this "
            "region's autofocus results, and each new result is checked against it. "
            "%s It seeds tiles only once both tilts are known to %.2f um of focus "
            "across the region; until then tiles start from the nearest autofocus.",
            mode,
            (
                "Nothing acts on the result -- this run only reports what enforcement "
                "would have done."
                if mode == "observe"
                else "Disagreeing results are replaced by the surface's prediction."
            ),
            surface.max_tilt_uncertainty_um,
        )
    return surface


def _double_af_exposure(ctx: "AcquisitionContext", hardware, logger=None) -> float:
    """Double the autofocus exposure after a too-dim frame and return the new value (ms).

    Rotation modalities double their autofocus-angle exposure, ``ctx.exposure_90``. Channel
    modalities never set it (it stays 0), so they double the exposure the camera has now,
    the focus channel's, without touching ``ctx.exposure_90``.
    """
    if ctx.exposure_90 and ctx.exposure_90 > 0:
        ctx.exposure_90 *= 2.0
        new_ms = float(ctx.exposure_90)
    else:
        new_ms = float(hardware.get_exposure()) * 2.0
    set_af_exposure(hardware, ctx, new_ms, logger=logger, why="AF brightness doubling")
    return new_ms


def _guard_af_saturation(ctx: "AcquisitionContext", hardware, logger) -> None:
    """Keep the autofocus frame below the strategy's saturation tolerance.

    A saturated focus frame corrupts the focus metric -- clipped highlights
    flatten the local gradient and can invert the focus curve so it ramps
    toward defocus instead of peaking at focus. That is what walked PPM 40x
    from Z=7 to Z=104 um on 2026-05-31 (claude-reports/
    2026-06-02_autofocus-focus-runaway.md). Autofocus cannot rescue a
    sample the user has over-exposed, but it CAN take its focus frames at a
    reduced exposure / illumination so the metric stays usable, without
    touching the acquisition's own exposure (which is re-applied per tile).

    Strategy-aware: each strategy declares a ``saturation_threshold`` (dense
    tissue ~10%, sparse beads ~3% because they clip all their signal in a
    few pixels). The reduction is determined ONCE per run by halving the AF
    exposure (or, when exposure is not the brightness control, the
    illumination power) and re-snapping until the strongest channel is under
    tolerance; later AF calls re-apply the remembered scale cheaply without
    re-measuring. If halving hits its floor while still saturated, AF
    proceeds but logs a clear warning -- the user must lower the sample
    exposure (also surfaced in the end-of-run saturation summary).
    """
    strat = getattr(ctx, "af_strategy", None)
    if strat is None or not hasattr(strat, "saturation_acceptable"):
        return

    use_exposure = bool(ctx.exposure_90 and ctx.exposure_90 > 0)
    illum = getattr(hardware, "illumination", None)
    if not use_exposure and illum is None:
        return  # no brightness knob to turn

    MAX_HALVINGS = 5
    MIN_EXPOSURE_MS = 0.05

    # Fast path: reduction already determined this run -> re-apply and return.
    if ctx.af_saturation_scale is not None:
        if ctx.af_saturation_scale >= 1.0:
            return
        try:
            if use_exposure:
                set_af_exposure(
                    hardware,
                    ctx,
                    ctx.exposure_90 * ctx.af_saturation_scale,
                    logger=logger,
                    why="AF saturation reduction",
                )
            elif ctx.af_illumination_power is not None:
                illum.set_power(ctx.af_illumination_power)
        except Exception as e:
            logger.warning("AF saturation guard: could not re-apply reduction: %s", e)
        return

    def _snap_u8():
        img, _ = hardware.snap_image()
        if img.dtype in (np.float32, np.float64):
            if img.max() <= 1.0 and img.min() >= 0.0:
                img = (img * 255).astype(np.uint8)
            else:
                img = np.clip(img, 0, 255).astype(np.uint8)
        return img

    try:
        img = _snap_u8()
        ok, stats = strat.saturation_acceptable(img)
        if ok:
            ctx.af_saturation_scale = 1.0
            return

        base_exposure = float(ctx.exposure_90) if use_exposure else 0.0
        try:
            raw_power = illum.get_power() if not use_exposure else 0.0
            # get_power() returns None when the source could not be read. The
            # <= 0 branch below already refuses to scale in that case; make
            # the None path explicit rather than relying on float(None)
            # raising into the except.
            base_power = 0.0 if raw_power is None else float(raw_power)
        except Exception:
            base_power = 0.0
        if not use_exposure and base_power <= 0:
            # Illumination power unreadable -- cannot scale it safely.
            ctx.af_saturation_scale = 1.0
            logger.warning(
                "AF saturation guard: %.1f%% saturated but illumination power "
                "is unreadable; cannot auto-reduce. Lower the sample exposure. "
                "(strategy=%s)",
                stats["saturation_fraction"] * 100.0,
                ctx.af_strategy_name,
            )
            return

        scale = 1.0
        halvings = 0
        while not ok and halvings < MAX_HALVINGS:
            scale *= 0.5
            halvings += 1
            if use_exposure:
                new_exp = max(base_exposure * scale, MIN_EXPOSURE_MS)
                hardware.set_exposure(new_exp)
                applied = "exposure %.3fms" % new_exp
            else:
                illum.set_power(base_power * scale)
                applied = "power %.4f" % (base_power * scale)
            img = _snap_u8()
            ok, stats = strat.saturation_acceptable(img)
            logger.warning(
                "AF saturation guard: halving #%d -> %s, now %.1f%% saturated "
                "(threshold %.1f%%, strategy=%s)",
                halvings,
                applied,
                stats["saturation_fraction"] * 100.0,
                stats["saturation_threshold"] * 100.0,
                ctx.af_strategy_name,
            )

        ctx.af_saturation_scale = scale
        if not use_exposure:
            ctx.af_illumination_power = base_power * scale

        if ok:
            logger.info(
                "AF saturation guard: reduced AF %s to %.3fx for this run "
                "(strategy=%s, now %.1f%% saturated <= %.1f%%)",
                "exposure" if use_exposure else "illumination",
                scale,
                ctx.af_strategy_name,
                stats["saturation_fraction"] * 100.0,
                stats["saturation_threshold"] * 100.0,
            )
        else:
            logger.warning(
                "AF saturation guard: still %.1f%% saturated after %d halvings "
                "(floor reached); autofocus may be unreliable -- reduce the "
                "sample exposure/intensity. (strategy=%s)",
                stats["saturation_fraction"] * 100.0,
                halvings,
                ctx.af_strategy_name,
            )
    except Exception as e:
        # Never let the guard break acquisition; fall back to unscaled AF.
        logger.warning("AF saturation guard failed (%s); proceeding without reduction", e)
        if ctx.af_saturation_scale is None:
            ctx.af_saturation_scale = 1.0


def _adopt_current_focus_as_initial(ctx: AcquisitionContext) -> None:
    """Take the operator's existing focus instead of searching for it.

    Sent as ``--af-skip-initial`` when the user ticks "sample is already in focus".
    This is NOT ``--af-disabled``: per-tile autofocus, drift checks and the manual
    fallback all still run. Only the pre-acquisition search is skipped.

    That search is the part with no upper bound on cost. It drives to the first
    diagonal AF position -- which is not where the operator focused -- optionally
    hunts for tissue there, then sweeps. Measured 2026-09-10 on PPM 20x, that
    sequence took 96 s and seven attempts, and committed a Z 120 um away from the
    operator's own focus. On a small bounding box drawn over a field the user is
    already looking at, it is pure cost and a real risk.

    The current Z is recorded at the current XY as a completed AF position, so the
    per-tile nearest-seed logic starts from a real, human-verified focus point
    rather than from nothing.
    """
    logger = ctx.logger
    pos = ctx.hardware.get_current_position()
    first_af_idx = ctx.af_positions[0]

    logger.info(
        "=== PRE-ACQUISITION AUTOFOCUS SKIPPED (--af-skip-initial) === "
        "adopting the current focus Z=%.2f um at X=%.1f Y=%.1f as the starting point. "
        "Per-tile autofocus and drift correction are unaffected.",
        pos.z,
        pos.x,
        pos.y,
    )

    ctx.first_tissue_autofocus_done = True
    ctx.last_af_pos_idx = first_af_idx
    ctx.completed_af_positions.append((pos.x, pos.y, pos.z))
    # The operator's own focus is an accepted focus: a later skipped AF falls back here.
    ctx.last_accepted_af_z = pos.z
    if ctx.focus_surface is not None:
        ctx.focus_surface.add(pos.x, pos.y, pos.z)
    ctx.dynamic_af_positions.discard(first_af_idx)

    logger.info("=== Starting main acquisition loop ===")


#: The starting autofocus counts as on its planned tile within this distance of it, um.
INITIAL_AF_ON_TILE_TOLERANCE_UM = 50.0


def _on_planned_tile(planned_pos, searched_pos) -> bool:
    """True when the starting autofocus ran on the tile it was planned for.

    The tissue search moves to another tile when the planned one has no tissue; the Z it then
    finds is recorded at the tile it ran on, and the planned tile is not marked as focused.
    """
    return (
        float(np.hypot(searched_pos.x - planned_pos.x, searched_pos.y - planned_pos.y))
        <= INITIAL_AF_ON_TILE_TOLERANCE_UM
    )


def _run_pre_acquisition_autofocus(ctx: AcquisitionContext) -> None:
    """Run initial autofocus at first tissue position before main loop.

    Mutates ctx: exposure_90, first_tissue_autofocus_done, completed_af_positions,
    dynamic_af_positions, last_af_pos_idx.
    """
    from microscope_control.autofocus.strategies import StrategyFailureMode

    logger = ctx.logger
    params = ctx.params
    hardware = ctx.hardware

    if len(ctx.positions) == 0 or len(ctx.af_positions) == 0:
        return

    if params.get("af_skip_initial"):
        _adopt_current_focus_as_initial(ctx)
        return

    first_af_idx = ctx.af_positions[0]
    first_af_pos, first_af_filename = ctx.positions[first_af_idx]

    # Apply Z-focus hint if provided (predicted from tilt correction model), held inside
    # the reference band; with a reference and no hint, start at its prediction.
    start_band = _tile_z_band(ctx, first_af_pos.x, first_af_pos.y)
    start_z = ctx.hint_z
    if start_z is None and start_band is not None:
        start_z = start_band.predicted_z
    if start_z is not None:
        current_z = hardware.get_current_position().z
        if ctx.hint_z is not None:
            logger.info(
                f"Z-focus hint received: {ctx.hint_z:.2f} um (current Z: {current_z:.2f} um)"
            )
        start_z = _clamp_into_band(logger, start_z, start_band, "Starting")
        logger.info("Moving to predicted Z position before acquisition...")
        hardware.move_to_position(Position(z=start_z))
        logger.info(f"Moved to predicted Z: {start_z:.2f} um")
    logger.info(f"=== PRE-ACQUISITION AUTOFOCUS at position {first_af_idx} ===")
    logger.info(f"Using diagonal autofocus position: X={first_af_pos.x}, Y={first_af_pos.y}")

    # For rotation modalities, set rotation to autofocus angle
    if ctx.mod_config.autofocus_angle is not None and hasattr(hardware, "set_psg_ticks"):
        af_angle = ctx.mod_config.autofocus_angle
        hardware.set_psg_ticks(af_angle)
        logger.info("Set rotation to %.0f deg for initial autofocus", af_angle)

        # Get autofocus-angle exposure. The user is NOT required to include the
        # AF angle (e.g. 90 deg uncrossed for PPM) in their acquisition angles,
        # so fall back to the calibrated uncrossed exposure when the acquisition
        # does not cover the AF angle. AF brightness check will adapt further.
        af_exposure: Optional[float] = None
        if af_angle in params["angles"]:
            angle_idx = params["angles"].index(af_angle)
            if angle_idx < len(params["exposures"]):
                af_exposure = params["exposures"][angle_idx]
                logger.info(
                    f"AF exposure {af_exposure}ms from acquisition params "
                    f"(angle {af_angle} deg)"
                )

        if af_exposure is None and ctx.jai_calibration is not None:
            uncrossed_exp = (
                ctx.jai_calibration.get("angles", {}).get("uncrossed", {}).get("exposures_ms", {})
            )
            r = uncrossed_exp.get("r")
            g = uncrossed_exp.get("g")
            b = uncrossed_exp.get("b")
            if r is not None and g is not None and b is not None:
                af_exposure = (float(r) + float(g) + float(b)) / 3.0
                logger.info(
                    f"AF angle {af_angle} deg not in acquisition angles; "
                    f"using calibrated uncrossed exposure (R={r:.2f}, G={g:.2f}, "
                    f"B={b:.2f} -> mean={af_exposure:.2f}ms)"
                )

        if af_exposure is None:
            if params.get("exposures"):
                # Uncrossed is brighter than birefringence/crossed angles, so
                # halve the first acquisition exposure as a conservative start.
                # AF brightness check will double if too dim.
                af_exposure = params["exposures"][0] / 2.0
                logger.warning(
                    f"AF angle {af_angle} deg not in acquisition angles and no "
                    f"uncrossed calibration exposure available; falling back to "
                    f"half the first acquisition exposure ({af_exposure:.2f}ms). "
                    f"Run WB calibration for reliable AF exposure."
                )
            else:
                raise ValueError(
                    f"Cannot determine AF exposure for angle {af_angle} deg: "
                    f"no acquisition exposures and no uncrossed calibration data."
                )

        ctx.exposure_90 = af_exposure

        # Disable per-channel mode before AF, apply analog gains
        if ctx.is_jai_camera:
            try:
                hardware.camera.disable_individual_exposure()
                hardware.camera.disable_individual_gain()
                if ctx.jai_calibration is not None:
                    uncrossed_gains = (
                        ctx.jai_calibration.get("angles", {}).get("uncrossed", {}).get("gains", {})
                    )
                    af_unified_gain = uncrossed_gains.get("unified_gain", 1.0)
                    hardware.camera.set_unified_gain(af_unified_gain)
                    af_analog_red = uncrossed_gains.get("analog_red", 1.0)
                    af_analog_blue = uncrossed_gains.get("analog_blue", 1.0)
                    hardware.camera.set_rb_analog_gains(
                        analog_red=af_analog_red, analog_blue=af_analog_blue
                    )
                    logger.info(
                        "Applied uncrossed calibration for AF: "
                        f"gain={af_unified_gain:.2f}x, "
                        f"R={af_analog_red:.3f}, B={af_analog_blue:.3f}"
                    )
            except Exception as e:
                logger.warning(f"Could not configure camera for AF: {e}")

        set_af_exposure(hardware, ctx, ctx.exposure_90, logger=logger, why="initial autofocus")

    # Dedicated focus channel (opt-in) -- applies to tissue detection as well as the
    # focus scan, since both snap frames and both want the same well-covered channel.
    apply_af_channel_state(ctx)

    # Calculate direction toward center for tissue search loop
    start_pos = np.array([first_af_pos.x, first_af_pos.y])
    center_pos = np.mean(ctx.xy_positions, axis=0)
    direction = center_pos - start_pos
    if np.linalg.norm(direction) > 0:
        direction = direction / np.linalg.norm(direction)

    # Tissue detection loop: try current position, then move 1 FOV toward center
    max_tissue_search_attempts = 3
    tissue_found = False
    search_pos = Position(first_af_pos.x, first_af_pos.y, hardware.get_current_position().z)
    fov = hardware.get_fov()
    fov_diagonal = np.sqrt(fov[0] ** 2 + fov[1] ** 2)

    # With an allow-list the search visits tissue tiles only (nearest the centre first);
    # with "none" it stays on the preferred tile for a single attempt.
    searched_tiles = {first_af_idx}
    if ctx.af_tissue_tiles is not None and not ctx.af_tissue_tiles:
        logger.warning(
            "No tile in this region holds tissue by the client's macro image; one tissue "
            "search on the preferred tile %d, no walk",
            first_af_idx,
        )
    for attempt in range(max_tissue_search_attempts):
        hardware.move_to_position(search_pos)
        logger.info(
            f"Tissue search attempt {attempt + 1}/{max_tissue_search_attempts}: "
            f"X={search_pos.x:.1f}, Y={search_pos.y:.1f}"
        )

        test_img, _ = hardware.snap_image()

        # Ensure consistent format for tissue detection
        if test_img.dtype in [np.float32, np.float64]:
            if test_img.max() <= 1.0 and test_img.min() >= 0.0:
                test_img = (test_img * 255).astype(np.uint8)
            else:
                test_img = np.clip(test_img, 0, 255).astype(np.uint8)

        # Brightness safety check (strategy-aware)
        af_brightness_attempts = 0
        while af_brightness_attempts < 4:
            bright_ok, bright_stats = ctx.af_strategy.brightness_acceptable(test_img)
            if bright_ok:
                break
            af_ms = _double_af_exposure(ctx, hardware, logger)
            logger.warning(
                f"AF test image brightness_check failed ({bright_stats}), "
                f"doubling exposure to {af_ms:.2f}ms"
            )
            test_img, _ = hardware.snap_image()
            if test_img.dtype in [np.float32, np.float64]:
                if test_img.max() <= 1.0 and test_img.min() >= 0.0:
                    test_img = (test_img * 255).astype(np.uint8)
                else:
                    test_img = np.clip(test_img, 0, 255).astype(np.uint8)
            af_brightness_attempts += 1
        if af_brightness_attempts > 0:
            logger.info(
                f"AF exposure adjusted to {af_ms:.2f}ms " f"(strategy={ctx.af_strategy_name})"
            )

        # Strategy-aware validity check
        signal_valid, strategy_stats = ctx.af_strategy.is_valid(test_img, logger_=logger)

        if signal_valid:
            logger.info(f"Signal valid at attempt {attempt + 1} (strategy={ctx.af_strategy_name})")
            tissue_found = True
            break

        failure_mode = ctx.af_strategy.on_failure
        logger.warning(
            f"Signal check failed at attempt {attempt + 1} "
            f"(strategy={ctx.af_strategy_name}, on_failure={failure_mode.value}, "
            f"stats={strategy_stats})"
        )
        if failure_mode is StrategyFailureMode.PROCEED:
            logger.info("Strategy failure_mode=PROCEED: breaking search loop and running AF anyway")
            tissue_found = True
            break
        if failure_mode is StrategyFailureMode.MANUAL:
            logger.info("Strategy failure_mode=MANUAL: breaking search loop to pop manual dialog")
            break

        # DEFER: next attempt on the next tissue tile (allow-list) or one FOV toward
        # the centre (unscored region).
        if attempt < max_tissue_search_attempts - 1:
            if ctx.af_tissue_tiles is not None:
                next_tile = _nearest_tissue_tile_to_centre(
                    ctx.af_tissue_tiles, searched_tiles, ctx.xy_positions
                )
                if next_tile is None:
                    logger.info(
                        "No further tissue tile by WSI to search; stopping the tissue search"
                    )
                    break
                searched_tiles.add(next_tile)
                tile_pos = ctx.positions[next_tile][0]
                search_pos = Position(tile_pos.x, tile_pos.y, search_pos.z)
                logger.info(
                    "Moving to tissue tile %d (nearest the region centre by WSI) for next attempt",
                    next_tile,
                )
            else:
                new_xy = np.array([search_pos.x, search_pos.y]) + direction * fov_diagonal
                search_pos = Position(new_xy[0], new_xy[1], search_pos.z)
                logger.info("Moving 1 FOV diagonal toward center for next attempt")

    # Reduce AF exposure/illumination if the focus frame is over-saturated
    # (determined once here, remembered for the run). A saturated metric
    # inverts and walks the stage; see _guard_af_saturation.
    _guard_af_saturation(ctx, hardware, logger)

    # The band where the search actually runs (the tissue search may have moved XY).
    initial_band = _tile_z_band(ctx, search_pos.x, search_pos.y)
    initial_fallback_z = initial_band.predicted_z if initial_band is not None else ctx.hint_z

    # Run autofocus (with manual fallback if no tissue found)
    initial_outcome: dict = {}
    initial_z = None
    try:
        if tissue_found:
            logger.info("Tissue found - running autofocus with manual fallback")
            initial_z = autofocus_with_manual_fallback(
                outcome=initial_outcome,
                hardware=hardware,
                should_abort=ctx.is_cancelled,
                request_manual_focus=ctx.request_manual_focus,
                prompt_operator=_prompts_operator(ctx),
                max_retries=3,
                fallback_z=initial_fallback_z,
                z_band=initial_band,
                n_steps=ctx.af_n_steps,
                edge_retries=ctx.af_edge_retries,
                search_range=ctx.af_search_range,
                score_metric=ctx.af_score_metric,
                channel_reduction=ctx.af_channel_reduction,
                diagnostic_output_path=str(ctx.output_path),
                logger=logger,
            )
        else:
            logger.warning(f"No tissue found after {max_tissue_search_attempts} search attempts")
            logger.warning("Attempting autofocus anyway - will go to manual dialog if it fails")
            initial_z = autofocus_with_manual_fallback(
                outcome=initial_outcome,
                hardware=hardware,
                should_abort=ctx.is_cancelled,
                request_manual_focus=ctx.request_manual_focus,
                prompt_operator=_prompts_operator(ctx),
                max_retries=0,
                fallback_z=initial_fallback_z,
                z_band=initial_band,
                n_steps=ctx.af_n_steps,
                edge_retries=ctx.af_edge_retries,
                search_range=ctx.af_search_range,
                score_metric=ctx.af_score_metric,
                channel_reduction=ctx.af_channel_reduction,
                diagnostic_output_path=str(ctx.output_path),
                logger=logger,
            )

        logger.info(f"Initial autofocus completed: Z={initial_z:.2f} um")
    except RuntimeError as e:
        logger.error(f"Initial autofocus failed: {e}")
        if "cancelled" in str(e).lower():
            raise _AcquisitionCancelled() from e

    if initial_z is not None and initial_outcome.get("skipped"):
        # A fallback is not a measurement: nothing is seeded from it, and the first
        # tissue tile runs its own full search.
        ctx.af_skip_count += 1
        logger.warning(
            "Initial autofocus found no focus; Z %.2f um is a fallback, not recorded as a "
            "measured focus",
            initial_z,
        )
        if initial_band is not None:
            ctx.af_band_fallback_positions.append(first_af_idx)
    elif initial_z is not None:
        ctx.last_accepted_af_z = initial_z
        ctx.first_tissue_autofocus_done = True
        # The tissue search may have left the planned tile: the Z belongs to where it ran.
        on_planned_tile = _on_planned_tile(first_af_pos, search_pos)
        ctx.completed_af_positions.append((search_pos.x, search_pos.y, initial_z))
        if ctx.focus_surface is not None:
            ctx.focus_surface.add(
                search_pos.x, search_pos.y, initial_z, _last_peak_prominence(hardware)
            )
        if on_planned_tile:
            ctx.last_af_pos_idx = first_af_idx
            ctx.dynamic_af_positions.discard(first_af_idx)
        else:
            logger.info(
                "Initial autofocus ran at X=%.1f, Y=%.1f, not on position %d; that position "
                "keeps its own focus check",
                search_pos.x,
                search_pos.y,
                first_af_idx,
            )
    if initial_z is not None:
        _note_band_evidence(
            ctx, search_pos.x, search_pos.y, initial_band, initial_outcome, initial_z
        )
    logger.info("=== Starting main acquisition loop ===")


# A survey result this far from the tilt fitted so far (um, or a quarter of the search range
# if that is larger) and this faint is taken for a false peak and skipped.
SURVEY_FAR_FROM_FIT_MIN_UM = 5.0
SURVEY_WEAK_PROMINENCE = 0.6
# The fitted tilt is trusted only with points to spare and a close fit: a plane needs 5 points
# (2 more than it has unknowns), points along one row 4, and the fit at most this RMS (um).
SURVEY_FIT_MIN_PLANE_POINTS = 5
SURVEY_FIT_MIN_LINE_POINTS = 4
SURVEY_FIT_MAX_RMS_UM = 2.0
# ...and is not extrapolated further from the points' centre than this many times the
# farthest point: a tilt fitted to a corner says little about the opposite side.
SURVEY_FIT_MAX_EXTRAPOLATION = 1.5


def _survey_seed_z(points, x: float, y: float) -> Tuple[Optional[float], int, Optional[float]]:
    """The Z a verified tilt through the points measured so far predicts at ``(x, y)``.

    ``points`` are ``(x, y, z)`` in um. Five or more points spread in both axes give a
    least-squares plane; four or more along one row (a line of tiles) give the slope along
    it. The prediction is used only when the fit has points to spare and they agree with it
    to within ``SURVEY_FIT_MAX_RMS_UM``, and only near them (``SURVEY_FIT_MAX_EXTRAPOLATION``):
    an exactly determined plane, or one a false peak has pulled away, would send the next
    search somewhere worse than the previous point's height. Early points are often at a
    tissue edge or focused on something other than tissue, so a bad one is expected; it
    keeps the fit failing its check, and the survey falls back to the previous point's
    height, rather than steering the points after it. Returns ``(z, points_used, rms_um)``; ``z`` is None when there is no verified
    fit, and ``rms_um`` is None when there were too few points to fit.

    The focus surface itself declines to predict until it has six points, so before this
    every survey point started from the previous one's height, and on a slide tilted
    6 um/mm points 10 mm apart started 60 um from focus (LC-PolScope 2026-11-12).
    """
    pts = np.asarray([(float(px), float(py), float(pz)) for px, py, pz in points])
    if len(pts) < SURVEY_FIT_MIN_LINE_POINTS:
        return None, 0, None
    centre = pts[:, :2].mean(axis=0)
    xy = pts[:, :2] - centre
    z = pts[:, 2]
    _, sing, vt = np.linalg.svd(xy, full_matrices=False)
    if sing[0] <= 0:
        return None, 0, None
    target = np.array([x, y]) - centre
    reach = float(np.max(np.linalg.norm(xy, axis=1)))
    if np.linalg.norm(target) > SURVEY_FIT_MAX_EXTRAPOLATION * reach:
        return None, 0, None
    if sing[1] < 0.02 * sing[0]:
        # Collinear: fit z against the position along the line only.
        along = xy @ vt[0]
        slope, intercept = np.polyfit(along, z, 1)
        rms = float(np.sqrt(np.mean((z - (intercept + slope * along)) ** 2)))
        prediction = float(intercept + slope * (target @ vt[0]))
    else:
        if len(pts) < SURVEY_FIT_MIN_PLANE_POINTS:
            return None, 0, None
        design = np.column_stack([np.ones(len(pts)), xy])
        coef, *_ = np.linalg.lstsq(design, z, rcond=None)
        rms = float(np.sqrt(np.mean((z - design @ coef) ** 2)))
        prediction = float(coef[0] + coef[1] * target[0] + coef[2] * target[1])
    if rms > SURVEY_FIT_MAX_RMS_UM:
        return None, 0, rms
    return prediction, len(pts), rms


def _spread_survey_points(
    xy_positions: List[Tuple[float, float]],
    already: List[Tuple[float, float]],
    n: int,
    edge_margin_um: float = 0.0,
) -> List[int]:
    """Pick n tile indices spread as far apart as possible (farthest-point sampling).

    A plane needs its points spread in BOTH axes, and scan order gives the opposite:
    the first tiles of a raster are a column. Each pick here is the tile furthest from
    everything already chosen, which fills the region's extremes first -- exactly the
    geometry that constrains a tilt.

    And exactly the geometry where autofocus is least trustworthy, which is the catch.
    Filling the extremes first means preferring boundary tiles, and a boundary tile is
    the one most likely to be half off the tissue -- the same reason the first AF
    position has been moved one diagonal FOV inward since 2025-12-12. Replaying real
    regions showed the cost: a 16-point farthest-point survey produced a WORSE point set
    than a 9-point one on five regions (8 of 16 points disagreeing with the fit, against
    7 of 9), because the extra picks were all edge. So candidates are first restricted
    to tiles at least ``edge_margin_um`` inside the region's bounding box, and the
    unrestricted set is used only if that leaves too few.

    Candidates can still include tiles with no tissue; the per-point tissue check
    rejects those and the survey moves on. Spread and position are what this function
    knows about, tissue is what the strategy knows about.
    """
    if n <= 0 or not xy_positions:
        return []
    pts_all = np.asarray(xy_positions, dtype=float)
    index_map = np.arange(len(pts_all))
    if edge_margin_um > 0 and len(pts_all) > n:
        lo = pts_all.min(axis=0) + edge_margin_um
        hi = pts_all.max(axis=0) - edge_margin_um
        inside = np.all((pts_all >= lo) & (pts_all <= hi), axis=1)
        # Only worth insetting if it leaves a pool big enough to still spread over.
        if inside.sum() >= max(n, 4):
            index_map = index_map[inside]
    pts = pts_all[index_map]
    chosen: List[int] = []
    if already:
        seeds = np.asarray(already, dtype=float)
        min_dist = _cdist_scipy(pts, seeds).min(axis=1)
    else:
        # Start from the tile furthest from the centroid: a corner, not the middle.
        centre = pts.mean(axis=0, keepdims=True)
        min_dist = _cdist_scipy(pts, centre).ravel()
        first = int(np.argmax(min_dist))
        chosen.append(first)
        min_dist = _cdist_scipy(pts, pts[first : first + 1]).ravel()
    while len(chosen) < n:
        nxt = int(np.argmax(min_dist))
        if min_dist[nxt] <= 0:
            break  # every remaining tile coincides with one already chosen
        chosen.append(nxt)
        min_dist = np.minimum(min_dist, _cdist_scipy(pts, pts[nxt : nxt + 1]).ravel())
    return [int(index_map[i]) for i in chosen]


def _run_focus_survey(ctx: "AcquisitionContext") -> None:
    """Measure the focus surface before the tile loop, instead of discovering it.

    Why this is worth a couple of minutes: the 2026-09-24 session spent 8.95 hours in
    per-tile autofocus, 2,084 sweeps at a mean 15.5 s, and 21% of those returned no
    measurement at all. Nine well-spread points reproduce the same region's surface to
    0.32-1.37 um RMS. Measuring the surface up front is the difference between paying
    for it once and paying for it per tile.

    Runs after Phase 8, which has already set the AF rotation angle and exposure and
    measured the first point, so this only adds points.

    Nothing here is load-bearing for the acquisition: a point that cannot be focused,
    or has no tissue, is skipped, and if too few survive the surface simply stays
    unlicensed and the tile loop behaves as it does today.
    """
    logger = ctx.logger
    requested = int(ctx.params.get("focus_survey_points") or 0)
    if requested <= 0:
        return
    surface = ctx.focus_surface
    if surface is None or not surface.active:
        logger.warning(
            "--focus-survey %d was requested but the focus surface is off, so there "
            "would be nothing to fit the points to. Skipping the survey rather than "
            "spending the time. Pass --focus-surface observe or enforce as well.",
            requested,
        )
        return
    if not ctx.positions:
        return
    if ctx.params.get("af_disabled") or ctx.af_strategy is None:
        # --af-disabled returns from _configure_autofocus before a strategy is resolved,
        # so there is nothing to test a survey point's tissue with. The Java client does
        # not send both, but a direct socket client can, and the alternative here is an
        # AttributeError in the middle of a survey.
        logger.warning(
            "--focus-survey %d was requested but autofocus is disabled for this "
            "acquisition, so there is no focus to measure. Skipping the survey.",
            requested,
        )
        return

    from microscope_control.autofocus.strategies import StrategyFailureMode

    hardware = ctx.hardware
    already = [(x, y) for x, y, _ in ctx.completed_af_positions]
    # Offer more candidates than needed: tissue checks will reject some.
    candidate_budget = max(requested * 3, requested + 6)

    explicit = ctx.params.get("focus_survey_tiles")
    if explicit:
        candidates = [i for i in explicit if 0 <= i < len(ctx.positions)]
        logger.info(
            "Focus survey: %d candidate tiles supplied by the client "
            "(scored for tissue on the macro image)",
            len(candidates),
        )
    else:
        try:
            fov_x, fov_y = ctx.hardware.get_fov()
            edge_margin = float((fov_x + fov_y) / 2.0)
        except Exception:
            edge_margin = 0.0
        candidates = _spread_survey_points(
            ctx.xy_positions, already, candidate_budget, edge_margin_um=edge_margin
        )
        logger.info(
            "Focus survey: %d candidate tiles chosen by spread over the region, kept "
            "%.0f um clear of its edge (no client-supplied list)",
            len(candidates),
            edge_margin,
        )

    target_total = len(already) + requested
    logger.info(
        "=== FOCUS SURVEY === measuring up to %d more focus points before the tile "
        "loop (%d already measured, target %d)",
        requested,
        len(already),
        target_total,
    )
    t_survey = time.perf_counter()
    measured = 0
    skipped_no_tissue = 0
    failed = 0

    for tile_idx in candidates:
        survey_pos = ctx.positions[tile_idx][0]
        AF_EVENTS.set_context(
            f"Focus survey point {measured + 1} of {requested}",
            tile=tile_idx,
            x=survey_pos.x,
            y=survey_pos.y,
        )
        if len(ctx.completed_af_positions) >= target_total:
            break
        if ctx.is_cancelled is not None and ctx.is_cancelled():
            logger.info("Focus survey cancelled by the operator")
            break
        pos, _ = ctx.positions[tile_idx]
        # Approach at the best Z we currently believe, so the search starts near focus:
        # the surface when it is licensed to seed, else the tilt the points measured so
        # far imply.
        seed_z = surface.seed_z(pos.x, pos.y)
        fit_points = 0
        if seed_z is None:
            seed_z, fit_points, fit_rms = _survey_seed_z(ctx.completed_af_positions, pos.x, pos.y)
            if fit_points:
                logger.info(
                    "Focus survey: tile %d starts at Z=%.2f um, the tilt fitted to the %d "
                    "points measured so far (%.2f um RMS)",
                    tile_idx,
                    seed_z,
                    fit_points,
                    fit_rms,
                )
            elif fit_rms is not None:
                logger.info(
                    "Focus survey: the points measured so far do not fit one tilt (%.2f um RMS "
                    "> %.1f), so tile %d starts from the current Z",
                    fit_rms,
                    SURVEY_FIT_MAX_RMS_UM,
                    tile_idx,
                )
        if seed_z is None:
            seed_z = hardware.get_current_position().z
        survey_band = _tile_z_band(ctx, pos.x, pos.y)
        seed_z = _clamp_into_band(logger, seed_z, survey_band, f"Focus survey tile {tile_idx}")
        try:
            hardware.move_to_position(Position(x=pos.x, y=pos.y, z=seed_z))
        except Exception as move_err:
            logger.warning(
                "Focus survey: could not move to tile %d (%s) -- skipping this point",
                tile_idx,
                move_err,
            )
            failed += 1
            continue

        # Tissue check. A survey point on blank glass is worse than no point: the
        # metric still produces a peak there, and that peak is the coverslip.
        try:
            test_img, _ = hardware.snap_image()
            signal_valid, strategy_stats = ctx.af_strategy.is_valid(test_img, logger_=logger)
        except Exception as snap_err:
            logger.warning(
                "Focus survey: tissue check failed at tile %d (%s) -- skipping",
                tile_idx,
                snap_err,
            )
            failed += 1
            continue
        if not signal_valid and ctx.af_strategy.on_failure is not StrategyFailureMode.PROCEED:
            logger.info(
                "Focus survey: tile %d has no usable signal (%s) -- trying the next " "candidate",
                tile_idx,
                strategy_stats,
            )
            skipped_no_tissue += 1
            continue

        survey_outcome: dict = {}
        try:
            z = autofocus_with_manual_fallback(
                hardware=hardware,
                logger=logger,
                outcome=survey_outcome,
                z_band=survey_band,
                # No manual prompt during a survey: it runs unattended, and a point
                # that will not focus is a point to skip, not a reason to stop. (With no
                # callback a failed AF raises; one outside the band or the stage travel
                # comes back marked skipped.)
                request_manual_focus=None,
                max_retries=0,
                # The objective's edge-retry budget, as every other autofocus here gets:
                # without it the hardware default is 0, and on a tilted slide each survey
                # point far from the seed failed after one window (LC-PolScope 2026-11-12:
                # 5 of 9 points, "after 0 retries").
                edge_retries=ctx.af_edge_retries,
                fallback_z=survey_band.predicted_z if survey_band is not None else seed_z,
                should_abort=ctx.is_cancelled,
                move_stage_to_estimate=True,
                n_steps=ctx.af_n_steps,
                search_range=ctx.af_search_range,
                interp_strength=ctx.af_interp_strength,
                interp_kind=ctx.af_interp_kind,
                score_metric=ctx.af_score_metric,
                channel_reduction=ctx.af_channel_reduction,
                diagnostic_output_path=ctx.output_path,
                position_index=tile_idx,
            )
        except _AcquisitionCancelled:
            logger.info("Focus survey cancelled by the operator during autofocus")
            raise
        except Exception as af_err:
            logger.warning(
                "Focus survey: autofocus failed at tile %d (%s) -- skipping this point",
                tile_idx,
                af_err,
            )
            failed += 1
            continue
        _note_band_evidence(ctx, pos.x, pos.y, survey_band, survey_outcome, z)
        if survey_outcome.get("skipped"):
            logger.warning(
                "Focus survey: no focus inside the band at tile %d -- skipping this point",
                tile_idx,
            )
            failed += 1
            continue

        achieved = hardware.get_current_position().z
        prominence = _last_peak_prominence(hardware)
        far_um = max(SURVEY_FAR_FROM_FIT_MIN_UM, 0.25 * float(ctx.af_search_range or 0))
        if (
            fit_points
            and prominence is not None
            and prominence < SURVEY_WEAK_PROMINENCE
            and abs(achieved - seed_z) > far_um
        ):
            # A faint peak far from where the measured tilt puts focus: on 2026-11-12 one
            # such peak (prominence 0.48) sat 40 um off the slide's real plane.
            logger.warning(
                "Focus survey: tile %d peak at Z=%.2f um is %.1f um from the fitted tilt's "
                "%.2f and faint (prominence %.2f < %.2f) -- skipping it as a false peak",
                tile_idx,
                achieved,
                abs(achieved - seed_z),
                seed_z,
                prominence,
                SURVEY_WEAK_PROMINENCE,
            )
            failed += 1
            continue
        ctx.completed_af_positions.append((pos.x, pos.y, achieved))
        surface.add(pos.x, pos.y, achieved, prominence)
        measured += 1
        logger.info(
            "Focus survey point %d/%d: tile %d at X=%.0f Y=%.0f -> Z=%.2f um " "(AF returned %.2f)",
            measured,
            requested,
            tile_idx,
            pos.x,
            pos.y,
            achieved,
            z,
        )

    elapsed = time.perf_counter() - t_survey
    logger.info(
        "=== FOCUS SURVEY DONE === %d points measured, %d candidates had no usable "
        "signal, %d failed, in %.1f s",
        measured,
        skipped_no_tissue,
        failed,
        elapsed,
    )
    logger.info("  %s", surface.describe())
    if not surface.licensed:
        logger.warning(
            "The survey did not produce a usable surface, so this acquisition will "
            "choose each tile's Z exactly as it does today. This is a safe outcome, "
            "not an error -- but if it repeats, either the survey needs more points "
            "or this sample is not planar."
        )
    elif not surface.seeding:
        logger.info(
            "The surface checks autofocus results but does not seed tiles yet: tiles "
            "start from the nearest autofocus result until both tilts are determined."
        )


def _log_focus_surface_summary(ctx: "AcquisitionContext") -> None:
    """Report what the focus surface found, so an observe run is readable afterwards.

    An observe-mode run exists to be read: the only product is this summary plus the
    per-tile disagreement lines, so it has to say how many results the surface would
    have overruled and out of how many.
    """
    surface = getattr(ctx, "focus_surface", None)
    if surface is None or not surface.active:
        return
    logger = ctx.logger
    logger.info("=== FOCUS SURFACE ===")
    logger.info("  %s", surface.describe())
    summary = surface.summary()
    checks = summary.get("checks", 0)
    flagged = summary.get("would_reject", 0)
    if checks:
        logger.info(
            "  %d of %d autofocus results (%.1f%%) disagreed with the surface by more "
            "than the gate%s",
            flagged,
            checks,
            100.0 * flagged / checks,
            (
                " and were replaced by its prediction"
                if surface.mode == "enforce"
                else " and were kept anyway (observe mode)"
            ),
        )
    if summary.get("resurfaces"):
        logger.warning(
            "  the surface reset onto new measurements %d time(s) -- the sample moved, "
            "or the stage frame did",
            summary["resurfaces"],
        )
    logger.info("  focus surface summary: %s", summary)
    _write_focus_surface_record(ctx, surface)


def _write_focus_surface_record(ctx: "AcquisitionContext", surface) -> None:
    """Write the region's fitted surface to ``focus_surface.json`` beside its tiles.

    QPSC reads it after the region and keeps a licensed one as the slide's focus surface.
    Best effort: a failure here is logged and never fails the acquisition.
    """
    record = surface.to_record()
    output_path = getattr(ctx, "output_path", None)
    if record is None or not output_path:
        return
    try:
        target = Path(str(output_path)) / "focus_surface.json"
        with open(target, "w", encoding="utf-8") as fh:
            json.dump(record, fh, indent=2)
        ctx.logger.info("  focus surface written to %s", target)
    except Exception as exc:  # noqa: BLE001 - reporting only
        ctx.logger.warning("  could not write focus_surface.json: %s", exc)


def _last_peak_prominence(hardware) -> Optional[float]:
    """Peak prominence of the Z the last ``hardware.autofocus`` call committed, or None.

    The focus surface uses it to tell a clear peak from a faint one. None when the last
    call committed nothing, or the hardware does not keep its validation.
    """
    validation = getattr(hardware, "last_autofocus_validation", None)
    if not isinstance(validation, dict):
        return None
    value = validation.get("peak_prominence")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if np.isfinite(value) else None


def _vet_autofocus_result(
    ctx: "AcquisitionContext", pos, af_z: float, af_type: str, quality: Optional[float] = None
) -> Tuple[float, bool]:
    """Check one autofocus result against the fitted focus surface.

    Returns ``(z_to_adopt, learnable)``.

    ``z_to_adopt`` is the measurement, or -- when the surface is enforcing and the
    measurement disagrees with it beyond the gate -- the surface's prediction, with the
    stage moved there.

    ``quality`` is the result's peak prominence (None for a drift sweep). Two results
    at different places whose peaks are clearer than every peak the surface rests on,
    and that agree on how far it is off, reset the surface instead of being
    overridden; see ``FocusSurface.check``.

    ``learnable`` is False only for an overridden result, and that matters more than it
    looks. The substituted Z came from the surface, so feeding it back would have the
    surface learning its own output: inlier RMS shrinks and inlier fraction rises with
    no new evidence behind either, and the fit becomes progressively harder to dislodge
    by exactly the measurements that disagree with it. A rejected measurement must
    contribute nothing, in either direction.

    This is the point of the whole mechanism. Measured over ten PPM regions, a wide
    standard autofocus lands more than 5 um off the surface 25% of the time and more
    than 15 um off 21% of the time, worst case 73 um; the narrow drift sweep does so
    1.2% of the time. The wide search is what runs at the first tissue tile of every
    region and after every jump, and until now its answer was appended to the seed
    list unexamined and then handed to every tile around it. One bad result at the
    start of a region put the whole region out of focus, unrecoverably, with nothing
    in the log to say so.
    """
    surface = ctx.focus_surface
    if surface is None or not surface.active:
        return af_z, True
    logger = ctx.logger
    verdict = surface.check(pos.x, pos.y, af_z, quality)
    if verdict.predicted_z is None:
        logger.debug("  Focus surface has no opinion yet: %s", verdict.reason)
        return af_z, True
    if not verdict.would_reject:
        logger.debug(
            "  Focus surface agrees: %s AF gave %.2f um, surface predicts %.2f um "
            "(%.2f um apart)",
            af_type,
            af_z,
            verdict.predicted_z,
            verdict.residual_um,
        )
        return af_z, True

    if not verdict.enforced:
        # Observe mode: say exactly what enforcement would have done, and do nothing to
        # the acquisition -- this tile keeps the Z autofocus found and the stage is not
        # moved.
        #
        # But the SURFACE must behave as it would under enforcement, which is why this
        # returns learnable=False: a result enforcement would have rejected is one
        # observe must not learn either. Otherwise the two modes build different
        # surfaces from the same run, and an observe report stops predicting what
        # enforcing would do -- which is the only reason observe exists. Caught by
        # replaying both modes over 51 real regions and noticing the numbers could only
        # match by accident.
        logger.warning(
            "  FOCUS SURFACE DISAGREES (observe mode, result kept): %s AF gave "
            "%.2f um, surface predicts %.2f um -- %s. In enforce mode this tile "
            "would have used the prediction.",
            af_type,
            af_z,
            verdict.predicted_z,
            verdict.reason,
        )
        return af_z, False

    logger.warning(
        "  FOCUS SURFACE OVERRIDE: %s AF gave %.2f um, using the surface's %.2f um "
        "instead -- %s",
        af_type,
        af_z,
        verdict.predicted_z,
        verdict.reason,
    )
    try:
        ctx.hardware.move_to_position(Position(z=verdict.predicted_z))
    except Exception as move_err:
        logger.error(
            "  Focus surface override could not move Z to %.2f um (%s) -- keeping the "
            "autofocus result %.2f um for this tile",
            verdict.predicted_z,
            move_err,
            af_z,
        )
        return af_z, True
    return float(verdict.predicted_z), False


def _handle_tile_autofocus(
    ctx: AcquisitionContext,
    pos_idx: int,
    pos,
    filename: str,
) -> Tuple[bool, str, float, bool, bool]:
    """Decide if AF is needed, move stage, and run AF.

    Returns (needs_af, af_type, drift, af_failed, xy_move_pending).

    Mutates ctx: last_af_pos_idx, completed_af_positions, dynamic_af_positions,
    deferred_af_positions, first_tissue_autofocus_done, exposure_90.
    """
    from microscope_control.autofocus.strategies import StrategyFailureMode
    from microscope_control.hardware.base import AutofocusAborted

    logger = ctx.logger
    hardware = ctx.hardware
    params = ctx.params
    af_type_for_this_tile = "none"
    drift_for_this_tile = 0.0
    af_failed_for_this_tile = False

    # Determine the best Z for this tile position.
    needs_af = pos_idx in ctx.dynamic_af_positions

    # AF method benchmark: --af-benchmark makes every tile run BOTH sweep
    # and streaming AF (timed, neither result applied). Force needs_af so
    # the blocking XYZ move happens and the "not needs_af" early return is
    # bypassed; the benchmark branch after the stage move returns before
    # the normal AF logic.
    af_benchmark = bool(params.get("af_benchmark"))
    if af_benchmark:
        needs_af = True

    # Skip AF on the last tile -- the corrected Z has no downstream
    # snap to benefit from it, and even a successful drift update
    # would never be applied. Saves ~3-5s per acquisition for free.
    # The benchmark wants every tile, including the last.
    if needs_af and not af_benchmark and pos_idx == len(ctx.positions) - 1:
        logger.info(
            "  Skipping AF at final position %d/%d (no downstream tiles to use the result)",
            pos_idx,
            len(ctx.positions) - 1,
        )
        needs_af = False

    # Safety net 1: index gap check
    index_gap_threshold = ctx.af_gap_index_multiplier * ctx.af_n_tiles
    if not needs_af and ctx.last_af_pos_idx >= 0:
        gap = pos_idx - ctx.last_af_pos_idx
        if gap > index_gap_threshold:
            needs_af = True
            logger.info(
                "  Forcing AF: index gap of %d positions since last AF " "(threshold: %d = %dx%d)",
                gap,
                index_gap_threshold,
                ctx.af_gap_index_multiplier,
                ctx.af_n_tiles,
            )

    # Safety net 2: spatial gap check
    spatial_gap_threshold = ctx.af_gap_spatial_multiplier * ctx.af_min_distance
    if not needs_af and ctx.completed_af_positions:
        tile_xy = np.array([[pos.x, pos.y]])
        af_xy = np.array([(ax, ay) for ax, ay, _ in ctx.completed_af_positions])
        nearest_af_dist = float(np.min(_cdist_scipy(tile_xy, af_xy)))
        if nearest_af_dist > spatial_gap_threshold:
            needs_af = True
            logger.info(
                "  Forcing AF: spatial distance %.0f um to nearest AF "
                "exceeds threshold %.0f um (%.1fx af_min_distance)",
                nearest_af_dist,
                spatial_gap_threshold,
                ctx.af_gap_spatial_multiplier,
            )

    # The client's allow-list has the last word: no search on a tile its macro image
    # shows as glass, whatever the plan or the nets above asked for. A search due here
    # is owed to the next tissue tile instead.
    needs_af, glass_af_type, ctx.af_wanted_since_glass, allow_note = _apply_tissue_allow_list(
        pos_idx, needs_af, ctx.af_tissue_tiles, ctx.af_wanted_since_glass, af_benchmark
    )
    if glass_af_type is not None:
        af_type_for_this_tile = glass_af_type
    if allow_note:
        logger.info(allow_note)

    # Seed Z from the spatially NEAREST already-focused tile -- for EVERY tile
    # that has one, including tiles that will themselves run AF. A per-tile
    # drift sweep is a narrow (+/-15 um) search that only corrects drift from
    # its starting Z. Seeding an AF tile from the last raster tile's Z instead
    # (the old behaviour) breaks after a row wrap or a jump to a new region:
    # the last tile can sit at a very different tissue height, the true focus
    # falls outside the sweep window, and the tile is silently acquired out of
    # focus. Seeding from the nearest focused tile keeps the sweep's start near
    # the local tissue height so the narrow window suffices. nearest_af_dist
    # also drives the full-AF fallback below (a jump with no nearby focused
    # tile to trust as a seed).
    # The band the slide's reference points allow at this tile (None without a reference).
    band = _tile_z_band(ctx, pos.x, pos.y)
    nearest_af_dist = float("inf")
    if ctx.completed_af_positions:
        tile_xy = np.array([[pos.x, pos.y]])
        af_xy = np.array([(ax, ay) for ax, ay, _ in ctx.completed_af_positions])
        dists = _cdist_scipy(tile_xy, af_xy)[0]
        nearest_idx = int(np.argmin(dists))
        nearest_af_dist = float(dists[nearest_idx])
        nearest_z = ctx.completed_af_positions[nearest_idx][2]
        # Prefer the fitted focus surface over the single nearest measurement when one
        # is licensed. Nearest-neighbour holds a neighbour's Z across the gap to this
        # tile, so on a tilted slide its error is the tilt times that gap -- 8 um/mm
        # over a 250 um pitch is tolerable, but the same hold across a row wrap or a
        # region jump is not. The surface interpolates instead, and it is also the only
        # one of the two that a single bad measurement cannot poison.
        seed_z = nearest_z
        seed_source = "nearest AF"
        # Seeding has its own licence (both tilts determined), stricter than checking.
        surface_z = ctx.focus_surface.seed_z(pos.x, pos.y) if ctx.focus_surface else None
        if surface_z is not None and ctx.focus_surface.enforcing:
            seed_z = surface_z
            seed_source = "focus surface"
        elif surface_z is not None:
            logger.debug(
                "  Focus surface would seed %.2f um here; nearest AF says %.2f um "
                "(observe mode -- using nearest AF)",
                surface_z,
                nearest_z,
            )
        seed_z = _clamp_into_band(logger, seed_z, band, f"Position {pos_idx} {seed_source}")
        pos.z = seed_z
        if not needs_af:
            # Non-AF tile: this Z is the final focus for this tile, so move Z now;
            # the XY move below is issued no-wait.
            current_z = hardware.get_current_position().z
            if abs(seed_z - current_z) > 0.1:
                hardware.move_to_position(Position(z=seed_z))
                logger.debug(
                    "  %s Z correction: %.2f -> %.2f um "
                    "(nearest AF at X=%.0f, Y=%.0f, dist=%.0f um)",
                    seed_source,
                    current_z,
                    seed_z,
                    ctx.completed_af_positions[nearest_idx][0],
                    ctx.completed_af_positions[nearest_idx][1],
                    nearest_af_dist,
                )
        # AF tiles: the seed Z rides along in the move_to_position(pos) below,
        # then the drift sweep refines from this nearest-AF starting point.
    else:
        pos.z = _clamp_into_band(
            logger, hardware.get_current_position().z, band, f"Position {pos_idx} current"
        )

    # Stage move with retry
    logger.debug(f"Moving to position: X={pos.x}, Y={pos.y}, Z={pos.z}")
    t0 = time.perf_counter()
    move_succeeded = False
    last_move_error = None
    for move_attempt in range(3):
        try:
            if needs_af:
                hardware.move_to_position(pos)
            else:
                hardware.move_xy_no_wait(pos.x, pos.y)
            move_succeeded = True
            break
        except Exception as move_err:
            last_move_error = move_err
            if move_attempt < 2:
                logger.warning(
                    f"Stage move failed (attempt {move_attempt + 1}/3): {move_err} "
                    f"-- retrying in 2s"
                )
                time.sleep(2.0)
            else:
                logger.error(
                    f"Stage move failed after 3 attempts: {move_err} "
                    f"-- requesting user intervention"
                )

    if not move_succeeded:
        if ctx.request_hardware_error_recovery is not None:
            error_detail = (
                str(last_move_error) if last_move_error else "Stage move failed after 3 attempts"
            )
            logger.info("Pausing acquisition for user to resolve stage error")
            user_choice = ctx.request_hardware_error_recovery(error_detail)
            if user_choice == "cancel":
                logger.warning("User cancelled acquisition during stage error recovery")
                raise _AcquisitionCancelled()
            elif user_choice == "skip":
                logger.info(f"User chose to skip position {pos_idx}")
                # Return with af_type="skipped" so caller knows to skip
                return needs_af, "skipped", drift_for_this_tile, True, False
            # "retry" -- try one more time after user intervention
            try:
                if needs_af:
                    hardware.move_to_position(pos)
                else:
                    hardware.move_xy_no_wait(pos.x, pos.y)
            except Exception as final_err:
                raise RuntimeError(f"Stage move still failing after user intervention: {final_err}")
        else:
            raise RuntimeError("Stage move failed after 3 attempts")

    xy_move_pending = not needs_af
    log_timing(logger, "Stage XY movement command", t0)

    # AF method benchmark: run sweep + streaming, time both, apply neither,
    # then return before the normal AF logic. The stage is left at z0 so
    # the tile capture proceeds at the pre-AF Z.
    if af_benchmark:
        af_type_for_this_tile = _run_af_benchmark(ctx, pos_idx, pos)
        return (True, af_type_for_this_tile, 0.0, False, False)

    if not needs_af:
        return (
            needs_af,
            af_type_for_this_tile,
            drift_for_this_tile,
            af_failed_for_this_tile,
            xy_move_pending,
        )

    # Perform autofocus
    logger.info(f"Checking for autofocus at position {pos_idx}: X={pos.x}, Y={pos.y}, Z={pos.z}")

    # Dedicated focus channel (opt-in). Applied per tile because the acquisition loop
    # leaves the LAST acquired channel on the light path.
    apply_af_channel_state(ctx)

    # For rotation modalities, always autofocus at the configured angle
    if ctx.mod_config.autofocus_angle is not None and hasattr(hardware, "set_psg_ticks"):
        af_angle = ctx.mod_config.autofocus_angle
        t_rot = time.perf_counter()
        hardware.set_psg_ticks(af_angle)
        t_rot = log_timing(logger, "Rotation to %.0fdeg for autofocus" % af_angle, t_rot)
        logger.info("Set rotation to %.0f deg for autofocus", af_angle)
        if af_angle in params["angles"]:
            angle_idx = params["angles"].index(af_angle)
            if angle_idx < len(params["exposures"]):
                ctx.exposure_90 = params["exposures"][angle_idx]

        # Exposure + gains for tissue detection. set_af_exposure keeps the JAI's
        # per-channel exposure ratio, which is half of what balances that camera; the
        # gains alone are not enough. See set_af_exposure for what collapsing them cost.
        t_exp = time.perf_counter()
        set_af_exposure(
            hardware, ctx, ctx.exposure_90, logger=logger, why="90 deg tissue detection"
        )
        t_exp = log_timing(logger, "Set exposure for tissue detection", t_exp)

    # Take a quick image to assess tissue content
    t_snap = time.perf_counter()
    test_img, _ = hardware.snap_image()
    t_snap = log_timing(logger, "Snap test image for tissue detection", t_snap)

    if test_img.dtype in [np.float32, np.float64]:
        if test_img.max() <= 1.0 and test_img.min() >= 0.0:
            test_img = (test_img * 255).astype(np.uint8)
        else:
            test_img = np.clip(test_img, 0, 255).astype(np.uint8)

    # Brightness safety check (strategy-aware)
    af_brightness_attempts = 0
    while af_brightness_attempts < 4:
        bright_ok, bright_stats = ctx.af_strategy.brightness_acceptable(test_img)
        if bright_ok:
            break
        af_ms = _double_af_exposure(ctx, hardware, logger)
        logger.warning(
            f"AF drift-check image brightness_check failed ({bright_stats}), "
            f"doubling exposure to {af_ms:.2f}ms"
        )
        test_img, _ = hardware.snap_image()
        if test_img.dtype in [np.float32, np.float64]:
            if test_img.max() <= 1.0 and test_img.min() >= 0.0:
                test_img = (test_img * 255).astype(np.uint8)
            else:
                test_img = np.clip(test_img, 0, 255).astype(np.uint8)
        af_brightness_attempts += 1
    if af_brightness_attempts > 0:
        logger.info(
            f"AF drift-check exposure adjusted to {af_ms:.2f}ms "
            f"(strategy={ctx.af_strategy_name})"
        )

    # Re-apply the per-run AF saturation reduction (the per-angle exposure
    # was just reset above, so the remembered scale must be re-applied).
    _guard_af_saturation(ctx, hardware, logger)

    # Strategy-aware validity check
    signal_valid, strategy_stats = ctx.af_strategy.is_valid(test_img, logger_=logger)

    failure_mode = ctx.af_strategy.on_failure
    should_run_af = signal_valid or failure_mode is StrategyFailureMode.PROCEED

    if should_run_af:
        logger.info(
            f"Running drift-check AF (strategy={ctx.af_strategy_name}, "
            f"valid={signal_valid}, stats={strategy_stats})"
        )

        # Use a full (wide-range) autofocus rather than a narrow drift sweep
        # when there is no nearby already-focused tile to seed the sweep from:
        # the first tissue tile, or any tile whose nearest completed AF is more
        # than ~1.5 AF-grid spacings away (a jump to new/uncovered tissue, e.g.
        # the first tiles of a fresh annotation). A +/-15 um sweep seeded from a
        # distant tile's Z can miss focus entirely; a full search does not
        # depend on the seed. The extra time is worth it -- an out-of-focus tile
        # is unrecoverable, a slower AF is not. Guarded off on small grids
        # (af_min_distance == 0), which already AF every tile and skip the sweep.
        full_af_gap_um = 1.5 * ctx.af_min_distance
        seed_too_far = full_af_gap_um > 0 and nearest_af_dist > full_af_gap_um
        if not ctx.first_tissue_autofocus_done or seed_too_far:
            if not ctx.first_tissue_autofocus_done:
                logger.info("  First tissue position - using STANDARD autofocus for accuracy")
            else:
                logger.info(
                    "  No nearby focused tile (nearest AF %.0f um > %.0f um) -- "
                    "using STANDARD autofocus instead of drift sweep",
                    nearest_af_dist,
                    full_af_gap_um,
                )
            t_af = time.perf_counter()
            tile_outcome: dict = {}
            new_z = autofocus_with_manual_fallback(
                hardware=hardware,
                logger=logger,
                request_manual_focus=ctx.request_manual_focus,
                prompt_operator=_prompts_operator(ctx),
                max_retries=3,
                fallback_z=band.predicted_z if band is not None else _skip_fallback_z(ctx),
                z_band=band,
                outcome=tile_outcome,
                should_abort=ctx.is_cancelled,
                move_stage_to_estimate=True,
                # The same widening budget as the initial AF: a far-off window can then
                # follow the trend toward focus instead of failing in place.
                edge_retries=ctx.af_edge_retries,
                n_steps=ctx.af_n_steps,
                search_range=ctx.af_search_range,
                interp_strength=ctx.af_interp_strength,
                interp_kind=ctx.af_interp_kind,
                score_metric=ctx.af_score_metric,
                channel_reduction=ctx.af_channel_reduction,
                diagnostic_output_path=ctx.output_path,
                position_index=pos_idx,
            )
            t_af = log_timing(logger, "STANDARD autofocus", t_af)
            ctx.first_tissue_autofocus_done = True
            af_type_for_this_tile = (
                "standard_skipped" if tile_outcome.get("skipped") else "standard"
            )
            logger.info(f"  Standard autofocus :: New Z {new_z}")
            if tile_outcome.get("skipped") and band is not None:
                ctx.af_band_fallback_positions.append(pos_idx)
            _note_band_evidence(ctx, pos.x, pos.y, band, tile_outcome, new_z)
        else:
            SMALL_GRID_SKIP_DRIFT_MAX_TILES = 9
            if len(ctx.positions) <= SMALL_GRID_SKIP_DRIFT_MAX_TILES:
                z_before_adaptive = hardware.get_current_position().z
                logger.info(
                    "  Small grid (%d tiles <= %d) - skipping sweep drift check, "
                    "reusing Z=%.2f um from initial AF",
                    len(ctx.positions),
                    SMALL_GRID_SKIP_DRIFT_MAX_TILES,
                    z_before_adaptive,
                )
                new_z = z_before_adaptive
                af_type_for_this_tile = "skip_small_grid"
                drift_for_this_tile = 0.0
            else:
                z_before_adaptive = hardware.get_current_position().z
                logger.info("  Subsequent tissue position - using SWEEP drift check for speed")
                t_af = time.perf_counter()
                sweep_outcome: dict = {}
                sweep_kwargs = {}
                if band is not None:
                    sweep_kwargs["z_bounds"] = band.bounds
                try:
                    new_z = hardware.autofocus_sweep_drift_check(
                        range_um=ctx.af_sweep_range_um,
                        n_steps=ctx.af_sweep_n_steps,
                        score_metric=ctx.af_score_metric_name,
                        max_retries=ctx.af_edge_retries,
                        should_abort=ctx.is_cancelled,
                        outcome_out=sweep_outcome,
                        **sweep_kwargs,
                    )
                except AutofocusAborted as e:
                    raise _AcquisitionCancelled("Cancelled during the drift check") from e
                except ValueError as e:
                    # A Z beyond the stage travel ends this check, not the acquisition.
                    if "out of range" not in str(e).lower():
                        raise
                    new_z = hardware.get_current_position().z
                    sweep_outcome["held"] = f"the sweep left the stage travel ({e})"
                if band is not None and not sweep_outcome.get("held"):
                    side = band.side_of(new_z)
                    if side is not None:
                        sweep_outcome["held"] = (
                            f"focus at {new_z:.2f} um is beyond the band's {side} edge"
                        )
                if band is not None and sweep_outcome.get("held"):
                    # A check that found no focus in the band images at the prediction.
                    new_z = band.predicted_z
                    hardware.move_to_position(Position(z=new_z))
                    ctx.af_band_fallback_positions.append(pos_idx)
                    _mark_band_fallback(logger, new_z, band, sweep_outcome["held"])
                t_af = log_timing(logger, "SWEEP drift check", t_af)
                drift = new_z - z_before_adaptive
                af_type_for_this_tile = "sweep"
                drift_for_this_tile = drift
                logger.info(f"  Sweep drift check :: New Z {new_z} (drift: {drift:+.2f} um)")
                if sweep_outcome.get("held"):
                    # The sweep found no focus and left Z where it started: not a measurement.
                    af_type_for_this_tile = "sweep_held"
                    af_failed_for_this_tile = True
                    ctx.af_held_positions.append(pos_idx)
                    logger.warning(
                        "  Drift check found no focus at position %d (%s); this tile is taken "
                        "at Z %.2f um, which may be out of focus",
                        pos_idx,
                        sweep_outcome["held"],
                        new_z,
                    )

        # Track this position as the last AF position
        ctx.last_af_pos_idx = pos_idx
        af_z = hardware.get_current_position().z
        if af_type_for_this_tile == "sweep_held":
            pass  # not recorded: neighbouring tiles must not be seeded from it
        elif af_type_for_this_tile == "sweep" and abs(drift_for_this_tile) < 0.05:
            logger.info(
                "  Sweep produced no drift -- not recording "
                "in AF map (prevents stale Z propagation)"
            )
        elif af_type_for_this_tile == "standard_skipped":
            ctx.af_skip_count += 1
            af_failed_for_this_tile = True
            logger.warning(
                "  Autofocus skipped; Z %.2f um is a fallback, not a measurement -- not "
                "recording in AF map so neighbouring tiles do not inherit it",
                af_z,
            )
        else:
            af_quality = (
                _last_peak_prominence(hardware) if af_type_for_this_tile == "standard" else None
            )
            af_z, learnable = _vet_autofocus_result(
                ctx, pos, af_z, af_type_for_this_tile, af_quality
            )
            if af_type_for_this_tile in ("standard", "sweep"):
                ctx.last_accepted_af_z = af_z
            # The seed list records where the stage actually is, overridden or not, so
            # the nearest-neighbour fallback stays truthful. The surface learns only
            # from a Z that a measurement put there.
            ctx.completed_af_positions.append((pos.x, pos.y, af_z))
            if ctx.focus_surface is not None and learnable:
                ctx.focus_surface.add(pos.x, pos.y, af_z, af_quality)
    else:
        # Strategy rejected this tile
        af_failed_for_this_tile = True
        logger.warning(
            f"Strategy {ctx.af_strategy_name} rejected tile {pos_idx} "
            f"(on_failure={failure_mode.value}, stats={strategy_stats}) - deferring autofocus"
        )

        ctx.dynamic_af_positions.discard(pos_idx)
        ctx.deferred_af_positions.add(pos_idx)

        next_af_pos = AutofocusUtils.defer_autofocus_to_next_tile(
            current_pos_idx=pos_idx,
            original_af_positions=ctx.af_positions,
            total_positions=len(ctx.positions),
            af_min_distance=ctx.af_min_distance,
            positions=ctx.xy_positions,
            logger=logger,
        )
        next_af_pos = _next_tissue_tile_for_deferral(
            pos_idx,
            next_af_pos,
            ctx.af_tissue_tiles,
            ctx.xy_positions,
            ctx.af_min_distance,
            logger,
        )
        if next_af_pos is not None and next_af_pos < len(ctx.positions):
            ctx.dynamic_af_positions.add(next_af_pos)
            logger.info(f"Added position {next_af_pos} to autofocus queue")
        else:
            logger.warning("Could not find suitable position to defer autofocus to")

    # Drain pending background TIFF writes
    if ctx.write_pool is not None and ctx.write_pool.pending_count > 0:
        t_drain = time.perf_counter()
        n_drained = ctx.write_pool.pending_count
        failed = ctx.write_pool.drain()
        log_timing(logger, f"Drain {n_drained} pending writes ({failed} failed)", t_drain)

    # NOTE: No WB restore needed here. The angle loop's first iteration
    # calls apply_jai_calibration_for_angle (per_angle mode) or
    # camera.apply_settings (simple mode), which re-enables per-channel
    # mode as part of its operation. The previous explicit restore was
    # redundant and cost ~1.3s per AF tile (614 duplicate calls = 13 min
    # wasted in a 2,399-tile acquisition, April 2026 log analysis).

    return (
        needs_af,
        af_type_for_this_tile,
        drift_for_this_tile,
        af_failed_for_this_tile,
        xy_move_pending,
    )


def _append_af_benchmark_row(
    ctx: "AcquisitionContext",
    pos_idx: int,
    x: float,
    y: float,
    z0: float,
    sweep_z,
    sweep_ms: float,
    sweep_status: str,
    stream_z,
    stream_ms: float,
    stream_status: str,
    stream_reason: str,
) -> None:
    """Append one row to af_benchmark.csv in the acquisition output dir.

    Header is written once on first call. Status/reason text is sanitized
    so embedded commas/newlines cannot corrupt the CSV.
    """
    csv_path = ctx.output_path / "af_benchmark.csv"

    def _clean(s) -> str:
        return str(s).replace(",", ";").replace("\n", " ").replace("\r", " ").strip()

    def _fmt(v) -> str:
        return f"{v:.3f}" if isinstance(v, (int, float)) else ""

    try:
        write_header = not csv_path.exists()
        with open(csv_path, "a", encoding="utf-8", newline="") as f:
            if write_header:
                f.write(
                    "tile_idx,x_um,y_um,z0_um,"
                    "sweep_z_um,sweep_ms,sweep_status,"
                    "stream_z_um,stream_ms,stream_status,stream_reason\n"
                )
            f.write(
                f"{pos_idx},{x:.1f},{y:.1f},{z0:.3f},"
                f"{_fmt(sweep_z)},{sweep_ms:.1f},{_clean(sweep_status)},"
                f"{_fmt(stream_z)},{stream_ms:.1f},{_clean(stream_status)},"
                f"{_clean(stream_reason)}\n"
            )
    except Exception as e:
        ctx.logger.warning("AF-BENCHMARK could not write CSV row: %s", e)


def _run_af_benchmark(ctx: "AcquisitionContext", pos_idx: int, pos) -> str:
    """Run sweep AND streaming AF on one tile, time both, apply neither.

    Used by --af-benchmark mode to compare the two autofocus mechanisms
    inside a real acquisition loop. The stage is restored to its pre-AF Z
    (z0) after each method, so both always start from the same Z and the
    tile capture proceeds at z0 (results are recorded, not applied). Each
    method is timed end-to-end -- both move the stage to their result Z
    internally, so the timings are symmetric ("search + arrive"). The
    streaming timing includes its ROI crop and restore-to-full-sensor.

    Appends one row to af_benchmark.csv. Returns the af_type string.
    """
    from microscope_command_server.server.handlers.streaming_focus import (
        run_streaming_focus_inprocess,
    )

    logger = ctx.logger
    hardware = ctx.hardware
    z0 = hardware.get_current_position().z
    logger.info(
        "AF-BENCHMARK tile %d (X=%.0f Y=%.0f): z0=%.3f -- running sweep + streaming",
        pos_idx,
        pos.x,
        pos.y,
        z0,
    )

    # --- Sweep drift check (production per-tile settings) ---
    sweep_z = None
    sweep_status = "ok"
    t = time.perf_counter()
    try:
        sweep_z = hardware.autofocus_sweep_drift_check(
            range_um=ctx.af_sweep_range_um,
            n_steps=ctx.af_sweep_n_steps,
            score_metric=ctx.af_score_metric_name,
            max_retries=ctx.af_edge_retries,
        )
    except Exception as e:
        sweep_status = f"error: {e}"
        logger.warning("AF-BENCHMARK sweep failed: %s", e)
    sweep_ms = (time.perf_counter() - t) * 1000.0
    try:
        hardware.move_to_position(Position(z=z0))
    except Exception as e:
        logger.warning("AF-BENCHMARK could not restore z0 after sweep: %s", e)

    # --- Streaming AF (single attempt, like production tile-AF) ---
    t = time.perf_counter()
    stream = run_streaming_focus_inprocess(
        hardware,
        ctx.ppm_settings,
        str(ctx.params["yaml_file_path"]),
        objective=ctx.params.get("objective"),
        modality=ctx.modality,
        max_attempts=1,
    )
    stream_ms = (time.perf_counter() - t) * 1000.0
    try:
        hardware.move_to_position(Position(z=z0))
    except Exception as e:
        logger.warning("AF-BENCHMARK could not restore z0 after streaming: %s", e)

    stream_status = stream.get("status", "unknown")
    stream_z = stream.get("final_z")
    stream_reason = stream.get("reason", "")

    logger.info(
        "AF-BENCHMARK tile %d :: sweep %.0f ms (z=%s, %s) | " "streaming %.0f ms (z=%s, %s)",
        pos_idx,
        sweep_ms,
        f"{sweep_z:.3f}" if isinstance(sweep_z, (int, float)) else "n/a",
        sweep_status,
        stream_ms,
        f"{stream_z:.3f}" if isinstance(stream_z, (int, float)) else "n/a",
        stream_status,
    )

    _append_af_benchmark_row(
        ctx,
        pos_idx,
        pos.x,
        pos.y,
        z0,
        sweep_z,
        sweep_ms,
        sweep_status,
        stream_z,
        stream_ms,
        stream_status,
        stream_reason,
    )
    return "af_benchmark"


TIME_PROJECTIONS = ("mean", "max", "min", "sum", "std")

# Folders whose pixels are axial angles (LC-PolScope slow-axis orientation, and the color
# image drawn from it). An arithmetic mean of 179 and 1 deg is 90 deg, perpendicular to
# both, so these keep their timepoints instead of being averaged.
_AXIAL_FOLDERS = ("orientation", "orientation_color")

_TIMEPOINT_DIR = re.compile(r"^t\d{3}$")


TIME_ORDERS = ("region", "position", "plane")


def _resolve_time_order(raw, n_timepoints: int, z_stack: bool, keep_planes: bool, logger) -> str:
    """Where the timepoint loop sits; see AcquisitionContext.t_order.

    "plane" acquires one Z plane at a time, so a Z projection (which needs every plane of a
    timepoint together) cannot run: it is refused rather than silently changed. Without a
    Z-stack, "plane" is the same as "position".
    """
    name = "region" if raw is None else str(raw).strip().lower() or "region"
    if name not in TIME_ORDERS:
        raise ValueError(f"Unknown --t-order '{raw}' (expected one of {', '.join(TIME_ORDERS)})")
    if n_timepoints <= 1:
        return "region"
    if name == "plane" and not z_stack:
        logger.info("--t-order plane without a Z-stack: running each position's timepoints")
        return "position"
    if name == "plane" and not keep_planes:
        raise ValueError(
            "--t-order plane keeps every Z plane (each plane's timepoints are taken before the"
            " next plane), so it needs --z-projection none"
        )
    return name


def _resolve_time_projection(raw, n_timepoints: int, logger) -> Optional[str]:
    """The time projection to apply, or None to keep every timepoint."""
    if raw is None or n_timepoints <= 1:
        return None
    name = str(raw).strip().lower()
    if name in ("", "none"):
        return None
    if name not in TIME_PROJECTIONS:
        logger.warning(
            "Unknown --t-projection '%s' (expected one of %s or none); keeping every timepoint",
            raw,
            ", ".join(TIME_PROJECTIONS),
        )
        return None
    return name


def _project_timepoints(ctx: AcquisitionContext, pixel_size_um=None) -> None:
    """Reduce each tile's timepoints to one image, like a Z projection reduces planes.

    Reads ``{group}/t{tt}/{tile}`` for every timepoint and writes the projection to
    ``{group}/{tile}`` (``{group}/z{zz}/{tile}`` when Z planes are kept), which the stitcher
    takes as a single-timepoint tile set. The timepoint folders are then moved under the
    raw folder when raw tiles are kept, and removed otherwise, as Z planes are; a group
    whose projection fails keeps them. Axial folders (LC-PolScope orientation) are not
    averaged and keep their timepoints.

    Stops on cancel between tiles: the group being projected loses its partial projection
    and keeps its timepoints, and the groups not reached keep theirs. A whole-slide
    projection runs for tens of minutes, and a cancel that waited for it was never
    acknowledged (PPM 2026-11-13).
    """
    name = ctx.t_projection
    if ctx.n_timepoints <= 1 or not name:
        return

    def cancelled() -> bool:
        return bool(getattr(ctx, "is_cancelled", None) and ctx.is_cancelled())

    import tifffile

    from microscope_command_server.acquisition.projections import get_projection

    logger = ctx.logger
    project = get_projection(name)
    root = ctx.output_path
    raw_root = ctx.output_path.parent / "Raw" / ctx.output_path.name
    # Read before the microscope was parked (it may be off by now); asked again only when the
    # caller did not pass it.
    pixel_size = pixel_size_um if pixel_size_um is not None else ctx.hardware.get_pixel_size_um()
    # Mean/Sum: PPM birefringence from the averaged angles, written before the timepoints go.
    biref_dir = _biref_from_mean_angles(ctx) if name in ("mean", "sum") else None
    groups = [root] + sorted(
        d for d in root.iterdir() if d.is_dir() and not _TIMEPOINT_DIR.match(d.name)
    )
    for group_dir in groups:
        if cancelled():
            logger.warning(
                "Time projection (%s) stopped by cancel before %s; it and the folders after it "
                "keep their timepoints",
                name,
                group_dir,
            )
            return
        t_dirs = sorted(
            d for d in group_dir.iterdir() if d.is_dir() and _TIMEPOINT_DIR.match(d.name)
        )
        if not t_dirs:
            continue
        if group_dir.name in _AXIAL_FOLDERS:
            logger.warning(
                "Time projection: %s holds orientations, which cannot be averaged as numbers; "
                "keeping its %d timepoints",
                group_dir.name,
                len(t_dirs),
            )
            continue
        tiles = sorted(
            {
                p.relative_to(t)
                for t in t_dirs
                for p in t.rglob("*")
                if p.is_file() and p.suffix.lower() in (".tif", ".tiff")
            }
        )
        if group_dir == biref_dir:
            # Already written from the averaged angles; only its timepoints are left to clear.
            tiles = []
        written = []
        try:
            for rel in tiles:
                if cancelled():
                    for out in written:
                        out.unlink(missing_ok=True)
                    logger.warning(
                        "Time projection (%s) stopped by cancel in %s after %d of %d tiles; "
                        "the partial projection was removed and the timepoints are kept",
                        name,
                        group_dir,
                        len(written),
                        len(tiles),
                    )
                    return
                frames = [tifffile.imread(t / rel) for t in t_dirs if (t / rel).exists()]
                out = group_dir / rel
                out.parent.mkdir(parents=True, exist_ok=True)
                ome_tiff_writer(filename=str(out), pixel_size_um=pixel_size, data=project(frames))
                written.append(out)
        except Exception as e:
            logger.error(
                "Time projection (%s) failed in %s, keeping its timepoints: %s", name, group_dir, e
            )
            continue
        for t in t_dirs:
            if ctx.save_raw_tiles:
                target = raw_root / t.relative_to(root)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(t), str(target))
            else:
                shutil.rmtree(t)
        logger.info(
            "Time projection (%s) of %d timepoints: %d tile(s) in %s%s",
            name,
            len(t_dirs),
            len(tiles),
            group_dir,
            "; timepoints moved to the raw folder" if ctx.save_raw_tiles else "",
        )


def _biref_from_mean_angles(ctx: AcquisitionContext) -> Optional[Path]:
    """Writes ``{pos angle}.biref/[z{zz}/]{tile}`` for a Mean or Sum time projection: the
    birefringence of the time-averaged positive and negative angle tiles.

    Birefringence is a magnitude, so averaging each timepoint's would keep its noise as a
    positive floor; averaging the angles first lets the noise cancel before the magnitude.
    Both were tested on PPM 40x runs: same structure, about 18% lower background floor this
    way. Sum uses the mean frames too (the normalized difference is scale-free, and the
    dark-region threshold is on single-frame intensities). Returns the folder, or None when
    there is no angle pair or it failed (logged; the per-timepoint average is then used).
    """
    params = getattr(ctx, "params", None) or {}
    angles = [float(a) for a in (params.get("angles") or [])]
    positive = [a for a in angles if 0 < a != 90]
    negative = [a for a in angles if a < 0]
    if not positive or not negative:
        return None
    pos_angle, neg_angle = min(positive), max(negative)
    root = ctx.output_path
    pos_dir, neg_dir = root / str(pos_angle), root / str(neg_angle)
    pos_t = (
        sorted(d for d in pos_dir.iterdir() if d.is_dir() and _TIMEPOINT_DIR.match(d.name))
        if pos_dir.is_dir()
        else []
    )
    neg_t = (
        sorted(d for d in neg_dir.iterdir() if d.is_dir() and _TIMEPOINT_DIR.match(d.name))
        if neg_dir.is_dir()
        else []
    )
    if not pos_t or not neg_t:
        return None
    import numpy as np
    import tifffile
    from ppm_library.imaging.writer import TifWriterUtils as PpmWriterUtils

    out_root = root / f"{pos_angle}.biref"
    tiles = sorted(
        {
            p.relative_to(t)
            for t in pos_t
            for p in t.rglob("*")
            if p.is_file() and p.suffix.lower() in (".tif", ".tiff")
        }
    )
    pixel_size = ctx.hardware.get_pixel_size_um()
    try:
        for rel in tiles:
            pos_frames = [tifffile.imread(t / rel) for t in pos_t if (t / rel).exists()]
            neg_frames = [tifffile.imread(t / rel) for t in neg_t if (t / rel).exists()]
            if not pos_frames or not neg_frames:
                continue
            pos_mean = np.mean(np.stack(pos_frames).astype(np.float32), axis=0)
            neg_mean = np.mean(np.stack(neg_frames).astype(np.float32), axis=0)
            out_dir = out_root / rel.parent
            out_dir.mkdir(parents=True, exist_ok=True)
            PpmWriterUtils.create_normalized_birefringence_tile(
                pos_image=pos_mean,
                neg_image=neg_mean,
                output_dir=out_dir,
                filename=rel.name,
                pixel_size_um=pixel_size,
                tile_config_source=None,
                logger=ctx.logger,
                min_intensity=params.get("biref_min_intensity", 0),
                input_max=getattr(ctx, "ppm_high_bit_input_max", None),
            )
    except Exception as e:
        ctx.logger.error("Birefringence from the averaged angles failed: %s", e)
        return None
    config = pos_dir / "TileConfiguration.txt"
    if config.exists():
        shutil.copy2(config, out_root / "TileConfiguration.txt")
    ctx.logger.info(
        "Birefringence from the time-averaged %s/%s deg tiles: %d tile(s) in %s",
        pos_angle,
        neg_angle,
        len(tiles),
        out_root,
    )
    return out_root


def _tile_dir(ctx: AcquisitionContext, group: Optional[str], base: Optional[Path] = None) -> Path:
    """Folder one tile image is written to: ``{base}/[{group}/][t{tt}/]``.

    ``base`` defaults to the acquisition's output folder. A time-lapse writes each
    timepoint to its own ``t{tt}/`` folder, the layout the stitcher reads as a time series
    (and the time projection reads back); without it every timepoint overwrote the same
    tile and a 30-timepoint run left only the last (2026-11-11). Created when missing.
    """
    folder = ctx.output_path if base is None else base
    if group is not None:
        folder = folder / group
    if getattr(ctx, "n_timepoints", 1) > 1:
        folder = folder / f"t{ctx.current_timepoint:03d}"
        folder.mkdir(parents=True, exist_ok=True)
    return folder


def _timepoint_filename(ctx: AcquisitionContext, filename: str) -> str:
    """``t{tt}/{filename}`` in a time-lapse, else ``filename``, for writers that add their own folder."""
    if getattr(ctx, "n_timepoints", 1) > 1:
        return f"t{ctx.current_timepoint:03d}/{filename}"
    return filename


def _copy_tile_configuration_once(source: Optional[Path], group_dir: Path) -> None:
    """Puts the TileConfiguration.txt at the top of a derived group, once."""
    group_dir.mkdir(parents=True, exist_ok=True)
    target = group_dir / "TileConfiguration.txt"
    if source is not None and source.exists() and not target.exists():
        shutil.copy2(source, target)


def _z_planes(ctx: AcquisitionContext) -> List[Tuple[int, float]]:
    """The (z index, z offset) pairs a tile visits: every plane, or the one plane the
    "plane" time order is on."""
    plane_only = getattr(ctx, "z_plane_only", None)
    if plane_only is not None:
        return [plane_only]
    return list(enumerate(ctx.z_offsets))


def _stack_center_for_run(params: dict, z_stack_enabled: bool, logger) -> Optional[float]:
    """The stage Z the client asked every stack to be centered on, or None.

    Used only for a Z-stack with autofocus off: with autofocus on, each stack is centered
    on the focus found at its tile.
    """
    center = params.get("z_center")
    if center is None or not z_stack_enabled:
        return None
    if not params.get("af_disabled"):
        logger.info(
            "Z-stack center Z=%.2f um ignored: autofocus is on, so each stack is centered on "
            "the focus found at its tile.",
            center,
        )
        return None
    offsets = (params.get("z_start"), params.get("z_end"))
    logger.info(
        "Z-stack centered on stage Z=%.2f um (planes from %.2f to %.2f um), set in the "
        "acquisition dialog; autofocus is off.",
        center,
        center + (offsets[0] or 0.0),
        center + (offsets[1] or 0.0),
    )
    return float(center)


def _move_to_stack_center(ctx: AcquisitionContext, revisit: bool, needs_af: bool) -> None:
    """Before a tile's images: put Z on the stack center the client set, when there is one.

    Skipped on a revisit (Z is already there) and on a tile that was just autofocused.
    """
    center = getattr(ctx, "z_center", None)
    if center is None or revisit or needs_af:
        return
    ctx.hardware.move_to_position(Position(z=center))


def _return_to_stack_center(ctx: AcquisitionContext, center_z: float) -> None:
    """Move Z back to the plane a tile's stack was centered on.

    The sweep ends on its last plane. The next tile or timepoint takes the Z it finds as its
    center, so without this every stack sits higher than the one before.
    """
    if ctx.z_stack_enabled:
        ctx.hardware.move_to_position(Position(z=center_z))


def _z_plane_count(ctx: AcquisitionContext) -> int:
    """Planes in the whole stack (for log lines), whichever one is being visited."""
    return len(ctx.z_offsets)


def _plane_path(ctx: AcquisitionContext, group: Optional[str], z_idx: int, filename: str):
    """Output path for one individual Z-plane.

    Layout: ``{output}/[{group}/][t{tt}/]z{zz}/{filename}``. The ``{group}``
    segment is the angle tick (PPM) or channel id (widefield), omitted for
    single-FOV brightfield. The ``t{tt}`` segment is added only when preserving
    a true time series (n_timepoints > 1), so single-timepoint output stays at
    ``{group}/z{zz}/`` -- byte-identical to the existing save-raw layout. The
    stitcher derives z/t from these directory names.
    """
    base = ctx.output_path
    if group is not None:
        base = base / group
    if ctx.preserve_z_planes and ctx.n_timepoints > 1:
        base = base / f"t{ctx.current_timepoint:03d}"
    return base / f"z{z_idx:03d}" / filename


def _submit_biref_planes(
    ctx: AcquisitionContext, z_stack_images: dict, filename: str, params
) -> bool:
    """Birefringence for every kept Z-plane of a tile, laid out like the angle planes.

    With ``z_projection`` none every plane is kept for a 5D mosaic, and no per-angle
    image exists for the tile, so the projected-image birefringence never ran and a PPM
    Z-stack produced no biref at all. Each plane pair (smallest positive angle, largest
    negative angle) now gives ``{pos}.biref/[t{tt}/]z{zz}/{filename}``, with the
    positive angle's TileConfiguration.txt at the top of ``{pos}.biref`` so the
    stitcher assembles it like the angles.

    Returns False when the tile lacks a positive or negative angle.
    """
    positive = [a for a in z_stack_images if a > 0 and a != 90 and z_stack_images[a]]
    negative = [a for a in z_stack_images if a < 0 and z_stack_images[a]]
    if not positive or not negative:
        return False
    pos_angle = min(positive)
    neg_angle = max(negative)
    pos_planes = z_stack_images[pos_angle]
    neg_planes = z_stack_images[neg_angle]
    group = f"{pos_angle}.biref"
    biref_root = ctx.output_path / group
    biref_root.mkdir(parents=True, exist_ok=True)
    tile_config_source = ctx.output_path / str(pos_angle) / "TileConfiguration.txt"
    tile_config_target = biref_root / "TileConfiguration.txt"
    if tile_config_source.exists() and not tile_config_target.exists():
        shutil.copy2(tile_config_source, tile_config_target)

    from ppm_library.imaging.writer import TifWriterUtils as PpmWriterUtils

    pixel_size = ctx.hardware.get_pixel_size_um()
    # The "plane" time order passes one plane at a time; its index is the plane's own.
    plane_only = getattr(ctx, "z_plane_only", None)
    z_base = plane_only[0] if plane_only is not None else 0
    for z_idx in range(min(len(pos_planes), len(neg_planes))):
        plane_dir = _plane_path(ctx, group, z_base + z_idx, filename).parent
        plane_dir.mkdir(parents=True, exist_ok=True)
        ctx.write_pool.submit(
            PpmWriterUtils.create_normalized_birefringence_tile,
            pos_image=pos_planes[z_idx],
            neg_image=neg_planes[z_idx],
            output_dir=plane_dir,
            filename=filename,
            pixel_size_um=pixel_size,
            tile_config_source=None,
            logger=ctx.logger,
            min_intensity=params.get("biref_min_intensity", 0),
            input_max=ctx.ppm_high_bit_input_max,
        )
    return True


def _acquire_tile_angles_angle_outer(
    ctx: AcquisitionContext,
    pos_idx: int,
    pos,
    filename: str,
    current_stage_pos,
    xy_move_pending: bool,
) -> Tuple[dict, dict, dict, bool]:
    """Angle-outer / z-inner variant of PPM acquisition.

    Each angle sweeps its full z-stack before rotating to the next, so the
    rotation-stage move + WB/JAI-calibration block runs once per angle per
    tile instead of once per (angle, z, tile). For a 5-z x 4-angle field
    this is 4 rotation moves per tile instead of 20.

    Used when --inner-axis z is set. The post-sweep birefringence creation,
    z-stack projection, and saturation/stats aggregation semantics match
    the default _acquire_tile_angles body.
    """
    logger = ctx.logger
    hardware = ctx.hardware
    params = ctx.params
    tile_worst_sat = {"R": 0.0, "G": 0.0, "B": 0.0}
    tile_role_sat = {
        SATURATION_ROLE_LOW: 0.0,
        SATURATION_ROLE_HIGH: 0.0,
        SATURATION_ROLE_NORMAL: 0.0,
    }
    tile_stats: dict = {}

    center_z = current_stage_pos.z
    z_stack_images: dict = {}
    angle_images: dict = {}

    for angle_idx, angle in enumerate(params["angles"]):
        if ctx.is_cancelled():
            raise _AcquisitionCancelled()

        angle_start = time.perf_counter()
        t_rot = time.perf_counter()
        hardware.set_psg_ticks_no_wait(angle)
        t_exp = time.perf_counter()

        # Per-angle hardware setup: WB / JAI calibration / exposure. Hoisted
        # outside the z loop so it runs once per angle per tile, not once
        # per (angle, z, tile) the way the default z-outer body does.
        if ctx.wb_mode == "camera_awb":
            if angle_idx < len(params["exposures"]):
                exposure_ms = params["exposures"][angle_idx]
                hardware.set_exposure(exposure_ms)
            angle_name = angle_to_name(angle, modality=ctx.modality)
            if ctx.camera_awb_gains and angle_name in ctx.camera_awb_gains:
                try:
                    gain_val = ctx.camera_awb_gains[angle_name]
                    hardware.camera.set_unified_gain(gain_val)
                    logger.info(f"  Camera AWB: unified gain={gain_val:.2f} for {angle_name}")
                except Exception as e:
                    logger.debug(f"Could not set unified gain: {e}")
        elif ctx.wb_mode == "simple" and ctx.simple_wb_data:
            angle_name = angle_to_name(angle, modality=ctx.modality)
            sw_angles = ctx.simple_wb_data.get("angles", {})
            if angle_name in sw_angles:
                angle_sw = sw_angles[angle_name]
                try:
                    exp_r = angle_sw["r"]
                    exp_g = angle_sw["g"]
                    exp_b = angle_sw["b"]
                    is_unified = abs(exp_r - exp_g) < 0.01 and abs(exp_g - exp_b) < 0.01
                    sw_gain = angle_sw.get("unified_gain", 1.0)
                    hardware.camera.apply_settings(
                        exposures=(
                            {"all": exp_g} if is_unified else {"r": exp_r, "g": exp_g, "b": exp_b}
                        ),
                        unified_gain=sw_gain,
                        analog_red=ctx.simple_wb_analog_red,
                        analog_blue=ctx.simple_wb_analog_blue,
                        individual_exposure=not is_unified,
                    )
                    logger.debug(
                        "  Simple WB: R=%.1fms, G=%.1fms, B=%.1fms "
                        "(scale=%sx, gain=%.2f, aR=%.3f, aB=%.3f)",
                        exp_r,
                        exp_g,
                        exp_b,
                        angle_sw.get("scale", "?"),
                        sw_gain,
                        ctx.simple_wb_analog_red,
                        ctx.simple_wb_analog_blue,
                    )
                except Exception as e:
                    logger.warning(f"Simple WB failed for {angle_name}: {e}")
                    if angle_idx < len(params["exposures"]):
                        hardware.set_exposure(params["exposures"][angle_idx])
            else:
                logger.info(f"  Simple WB: no data for {angle_name}, using calibration with scale")
                if ctx.jai_calibration is not None:
                    applied, _ = apply_jai_calibration_for_angle(
                        hardware=hardware,
                        jai_calibration=ctx.jai_calibration,
                        angle=angle,
                        per_angle=False,
                        logger=logger,
                    )
                    if not applied and angle_idx < len(params["exposures"]):
                        hardware.set_exposure(params["exposures"][angle_idx])
                elif angle_idx < len(params["exposures"]):
                    hardware.set_exposure(params["exposures"][angle_idx])
        elif ctx.wb_mode == "simple" and ctx.jai_calibration is not None:
            applied, _ = apply_jai_calibration_for_angle(
                hardware=hardware,
                jai_calibration=ctx.jai_calibration,
                angle=angle,
                per_angle=False,
                logger=logger,
            )
            if not applied and angle_idx < len(params["exposures"]):
                hardware.set_exposure(params["exposures"][angle_idx])
        elif ctx.jai_calibration is not None:
            applied, _ = apply_jai_calibration_for_angle(
                hardware=hardware,
                jai_calibration=ctx.jai_calibration,
                angle=angle,
                per_angle=ctx.white_balance_per_angle,
                logger=logger,
            )
            if not applied and angle_idx < len(params["exposures"]):
                try:
                    hardware.camera.disable_individual_exposure()
                    hardware.camera.disable_individual_gain()
                    hardware.camera.set_rb_analog_gains(analog_red=1.0, analog_blue=1.0)
                except Exception:
                    pass
                exposure_ms = params["exposures"][angle_idx]
                hardware.set_exposure(exposure_ms)
                logger.info(f"  JAI calibration failed, using single exposure: {exposure_ms}ms")
        elif angle_idx < len(params["exposures"]):
            exposure_ms = params["exposures"][angle_idx]
            hardware.set_exposure(exposure_ms)
        t_exp = log_timing(logger, f"Set exposure for angle {angle}deg", t_exp)

        hardware.wait_for_rotation()
        t_rot = log_timing(logger, f"Rotation to {angle}deg", t_rot)

        # Inner z-loop: each plane snaps + saves under the current angle.
        for z_idx, z_offset in _z_planes(ctx):
            if ctx.is_cancelled():
                raise _AcquisitionCancelled()

            if ctx.z_stack_enabled and z_offset != 0.0:
                target_z = center_z + z_offset
                hardware.move_to_position(Position(z=target_z))
                logger.debug(
                    "Angle %sdeg Z-stack: plane %d/%d, Z=%.2f (offset=%+.1f)",
                    angle,
                    z_idx + 1,
                    _z_plane_count(ctx),
                    target_z,
                    z_offset,
                )

            if xy_move_pending:
                hardware.wait_for_xy()
                xy_move_pending = False

            t_snap = time.perf_counter()
            image, metadata = hardware.snap_image(debayering=False)
            t_snap = log_timing(
                logger,
                f"Snap image at {angle}deg z{z_idx} (includes camera+USB+internal processing)",
                t_snap,
            )

            if image is None:
                logger.error(f"Failed to acquire image at angle {angle} z{z_idx}")
                continue

            t_stats = time.perf_counter()
            img_mean = image.mean((0, 1))
            t_stats = log_timing(logger, f"Calculate image stats at {angle}deg z{z_idx}", t_stats)
            logger.debug(f"  Image shape: {image.shape}, mean: {img_mean}")

            sat_warn_threshold = 101.0 if ctx.sat_monitor.should_suppress_warnings(angle) else 1.0
            sat_result = _check_saturation(
                image,
                f"tile {filename} at {angle}deg z{z_idx}",
                logger,
                threshold_pct=sat_warn_threshold,
            )
            if sat_result:
                for ch in ("R", "G", "B"):
                    if sat_result.get(ch, 0) > tile_worst_sat[ch]:
                        tile_worst_sat[ch] = sat_result[ch]
                role = _saturation_role_for(ctx.modality, angle)
                worst_this_angle = max(sat_result.values()) if sat_result else 0.0
                if worst_this_angle > tile_role_sat.get(role, 0.0):
                    tile_role_sat[role] = worst_this_angle

            try:
                _accumulate_tile_stats(tile_stats, _compute_tile_stats(image))
            except Exception as stats_err:
                logger.debug(f"  Stats compute failed at {angle}deg z{z_idx}: {stats_err}")

            if ctx.sat_monitor.check_tile(
                sat_result,
                angle,
                pos_idx,
                filename,
                stage_x=current_stage_pos.x,
                stage_y=current_stage_pos.y,
                stage_z=current_stage_pos.z,
            ):
                ctx.sat_monitor.log_summary()
                if not _resolve_saturation_abort(ctx, logger):
                    raise RuntimeError(ctx.sat_monitor.abort_reason)

            # Save raw image
            if ctx.save_raw_tiles:
                raw_output_path = ctx.output_path.parent / "Raw" / ctx.output_path.name
                raw_image_path = _tile_dir(ctx, str(angle), base=raw_output_path) / filename
                t_mkdir = time.perf_counter()
                if not raw_image_path.parent.exists():
                    raw_image_path.parent.mkdir(parents=True, exist_ok=True)
                t_mkdir = log_timing(logger, f"Create directories at {angle}deg z{z_idx}", t_mkdir)
                try:
                    write_position_metadata(
                        ctx.metadata_txt_for_positions,
                        raw_image_path,
                        hardware,
                        ctx.modality,
                    )
                    raw_pixel_size = hardware.get_pixel_size_um()
                    ctx.write_pool.submit(
                        ome_tiff_writer,
                        filename=str(raw_image_path),
                        pixel_size_um=raw_pixel_size,
                        data=image,
                    )
                    logger.info(f"  Queued raw image write: {raw_image_path}")
                except Exception as e:
                    logger.warning(f"  Failed to queue raw image: {e}")

            image = ctx.flatfield.apply(image)

            # Background correction (same as default body).
            if (
                ctx.background_correction_enabled
                and angle in ctx.background_images
                and angle not in ctx.background_disabled_angles
            ):
                bg_img = ctx.background_images[angle]
                logger.debug(f"  Applying background correction for {angle} degrees")
                logger.debug(
                    f"    Background stats: mean={bg_img.mean():.1f}, std={bg_img.std():.1f}"
                )
                t_bg = time.perf_counter()
                image = BackgroundCorrectionUtils.apply_flat_field_correction(
                    image,
                    ctx.background_images[angle],
                    ctx.background_scaling_factors[angle],
                    method=ctx.background_correction_method,
                )
                t_bg = log_timing(logger, f"Background correction at {angle}deg z{z_idx}", t_bg)
                logger.debug(
                    f"    Correction applied with method: {ctx.background_correction_method}"
                )
                logger.debug(f"    Post-correction RGB means: {image.mean(axis=(0,1))}")
                if not ctx.sat_monitor._is_uncrossed(angle):
                    _check_saturation(
                        image,
                        f"post-correction tile {filename} at {angle}deg z{z_idx}",
                        logger,
                    )
            elif ctx.background_correction_enabled and angle in ctx.background_disabled_angles:
                logger.info(
                    f"  Background correction SKIPPED for {angle} deg "
                    "(disabled by acquisition parameters - exposure mismatch or missing background)"
                )
            elif ctx.background_correction_enabled and angle not in ctx.background_images:
                logger.info(
                    f"  Background correction SKIPPED for {angle} deg "
                    "(no background image available)"
                )

            # Software white balance (skip when hardware WB is active).
            if (
                ctx.white_balance_enabled
                and ctx.jai_calibration is None
                and ctx.wb_mode not in ("camera_awb", "simple")
            ):
                if angle in ctx.angles_wb:
                    wb_profile = ctx.angles_wb[angle]
                else:
                    wb_profile = [1.0, 1.0, 1.0]
                    logger.warning(f"    No white balance profile for {angle} deg, using neutral")
                t_wb = time.perf_counter()
                gain = calculate_luminance_gain(*wb_profile)
                image = hardware.white_balance(image, white_balance_profile=wb_profile, gain=gain)
                t_wb = log_timing(logger, f"White balance at {angle}deg z{z_idx}", t_wb)
                logger.info(
                    f"  Applied software white balance: R={wb_profile[0]:.2f}, "
                    f"G={wb_profile[1]:.2f}, B={wb_profile[2]:.2f}"
                )
            elif ctx.white_balance_enabled and (
                ctx.jai_calibration is not None or ctx.wb_mode in ("camera_awb", "simple")
            ):
                logger.debug(
                    f"  Software WB skipped (hardware WB active for {angle} deg, mode={ctx.wb_mode})"
                )

            # Save (2D) or accumulate (z-stack).
            if not ctx.z_stack_enabled:
                image_path = _tile_dir(ctx, str(angle)) / filename
                if image_path.parent.exists():
                    proc_pixel_size = hardware.get_pixel_size_um()
                    ctx.write_pool.submit(
                        ome_tiff_writer,
                        filename=str(image_path),
                        pixel_size_um=proc_pixel_size,
                        data=image,
                    )
                    angle_images[angle] = image
                else:
                    logger.error(f"Failed to save {image_path} - parent directory missing")
            else:
                z_stack_images.setdefault(angle, []).append(image)
                if ctx.save_raw_tiles or ctx.preserve_z_planes:
                    z_plane_path = _plane_path(ctx, str(angle), z_idx, filename)
                    z_plane_path.parent.mkdir(parents=True, exist_ok=True)
                    ctx.write_pool.submit(
                        ome_tiff_writer,
                        filename=str(z_plane_path),
                        pixel_size_um=hardware.get_pixel_size_um(),
                        data=image,
                    )

            ctx.image_count += 1
            ctx.update_progress(ctx.image_count, ctx.total_images)

        angle_elapsed_ms = (time.perf_counter() - angle_start) * 1000
        logger.debug(
            f"  [TIMING] Total for angle {angle}deg (all z planes): {angle_elapsed_ms:.1f}ms"
        )

    # Z-stack projection -- identical to the default body, just runs after
    # the angle-outer sweep finishes. Populates angle_images for birefringence.
    if ctx.z_stack_enabled and ctx.projection_fn is not None:
        for angle in params["angles"]:
            if angle in z_stack_images and len(z_stack_images[angle]) > 0:
                projected = ctx.projection_fn(z_stack_images[angle])
                angle_images[angle] = projected
                image_path = _tile_dir(ctx, str(angle)) / filename
                if image_path.parent.exists():
                    ctx.write_pool.submit(
                        ome_tiff_writer,
                        filename=str(image_path),
                        pixel_size_um=hardware.get_pixel_size_um(),
                        data=projected,
                    )
        logger.info(
            "Z-stack projection (%s) computed for %d angles (z-inner mode)",
            params.get("z_projection", "max"),
            len(z_stack_images),
        )
    _return_to_stack_center(ctx, center_z)

    # Birefringence creation -- identical to the default body.
    positive_angles = [a for a in angle_images if a > 0 and a != 90]
    negative_angles = [a for a in angle_images if a < 0]
    logger.debug(
        f"Biref check: angle_images keys={list(angle_images.keys())}, "
        f"positive={positive_angles}, negative={negative_angles}"
    )

    if positive_angles and negative_angles:
        pos_angle = min(positive_angles)
        neg_angle = max(negative_angles)
        biref_dir = _tile_dir(ctx, f"{pos_angle}.biref")
        tile_config_source = ctx.output_path / str(pos_angle) / "TileConfiguration.txt"
        if ctx.n_timepoints > 1:
            # The TileConfiguration belongs at the top of the group, not in t{tt}/.
            _copy_tile_configuration_once(
                tile_config_source, ctx.output_path / f"{pos_angle}.biref"
            )
            tile_config_source = None

        from ppm_library.imaging.writer import TifWriterUtils as PpmWriterUtils

        biref_pixel_size = hardware.get_pixel_size_um()
        biref_pos_img = angle_images[pos_angle]
        biref_neg_img = angle_images[neg_angle]
        ctx.write_pool.submit(
            PpmWriterUtils.create_normalized_birefringence_tile,
            pos_image=biref_pos_img,
            neg_image=biref_neg_img,
            output_dir=biref_dir,
            filename=filename,
            pixel_size_um=biref_pixel_size,
            tile_config_source=tile_config_source,
            logger=logger,
            min_intensity=params.get("biref_min_intensity", 0),
            input_max=ctx.ppm_high_bit_input_max,
        )
    elif ctx.preserve_z_planes and _submit_biref_planes(ctx, z_stack_images, filename, params):
        pass
    else:
        logger.warning(
            f"Skipping birefringence for tile {filename}: "
            f"need both positive (>0, !=90) and negative (<0) angles "
            f"but got angles={list(angle_images.keys())}"
        )

    tile_stats.pop("__counts__", None)
    return tile_worst_sat, tile_role_sat, tile_stats, xy_move_pending


def _acquire_tile_angles(
    ctx: AcquisitionContext,
    pos_idx: int,
    pos,
    filename: str,
    current_stage_pos,
    xy_move_pending: bool,
) -> Tuple[dict, dict, dict, bool]:
    """Acquire all angles (and Z-planes) for a single tile position.

    Returns (tile_worst_sat, tile_role_sat, tile_stats, xy_move_pending updated).
    tile_role_sat collects worst-pct broken down by SaturationRole so the
    QuPath measurement table can filter PPM tiles where small-angle (low
    signal) channels saturated, ignoring uncrossed (90 deg) which is
    intentionally bright. tile_stats collects p1/p99/mean/std/dynamic_range
    per channel, aggregated across angles -- p1 is min seen, p99 + dynamic
    range are max seen, mean and std are angle-averaged.

    Dispatches on the per-acquisition --inner-axis flag (parsed into
    ctx.params["inner_axis"]):
      - "angle" (default, current behavior): z-outer / angle-inner. Every
        angle is re-acquired at each z plane before z advances. Tight
        per-z registration across angles.
      - "z": angle-outer / z-inner. Each angle sweeps its full z-stack
        before rotating to the next angle. Fewer rotation-stage moves per
        tile (angles instead of angles x z_planes); faster when z-stacking
        thicker tissue slides on a 40x objective.
    """
    inner_axis = ctx.params.get("inner_axis") or "angle"
    if inner_axis == "z":
        return _acquire_tile_angles_angle_outer(
            ctx, pos_idx, pos, filename, current_stage_pos, xy_move_pending
        )
    # Fall through to the default z-outer / angle-inner body below for
    # inner_axis in {"angle", None, anything-else}. Preserves byte-identical
    # behavior for callers that don't set --inner-axis.

    logger = ctx.logger
    hardware = ctx.hardware
    params = ctx.params
    tile_worst_sat = {"R": 0.0, "G": 0.0, "B": 0.0}
    tile_role_sat = {
        SATURATION_ROLE_LOW: 0.0,
        SATURATION_ROLE_HIGH: 0.0,
        SATURATION_ROLE_NORMAL: 0.0,
    }
    tile_stats: dict = {}

    center_z = current_stage_pos.z
    z_stack_images = {}
    angle_images = {}

    for z_idx, z_offset in _z_planes(ctx):
        if ctx.z_stack_enabled and z_offset != 0.0:
            target_z = center_z + z_offset
            hardware.move_to_position(Position(z=target_z))
            logger.debug(
                "Z-stack: plane %d/%d, Z=%.2f (offset=%+.1f)",
                z_idx + 1,
                _z_plane_count(ctx),
                target_z,
                z_offset,
            )

        for angle_idx, angle in enumerate(params["angles"]):
            if ctx.is_cancelled():
                raise _AcquisitionCancelled()

            angle_start = time.perf_counter()
            t_rot = time.perf_counter()
            hardware.set_psg_ticks_no_wait(angle)
            t_exp = time.perf_counter()

            if ctx.wb_mode == "camera_awb":
                if angle_idx < len(params["exposures"]):
                    exposure_ms = params["exposures"][angle_idx]
                    hardware.set_exposure(exposure_ms)
                angle_name = angle_to_name(angle, modality=ctx.modality)
                if ctx.camera_awb_gains and angle_name in ctx.camera_awb_gains:
                    try:
                        gain_val = ctx.camera_awb_gains[angle_name]
                        hardware.camera.set_unified_gain(gain_val)
                        logger.info(f"  Camera AWB: unified gain={gain_val:.2f} for {angle_name}")
                    except Exception as e:
                        logger.debug(f"Could not set unified gain: {e}")

            elif ctx.wb_mode == "simple" and ctx.simple_wb_data:
                angle_name = angle_to_name(angle, modality=ctx.modality)
                sw_angles = ctx.simple_wb_data.get("angles", {})
                if angle_name in sw_angles:
                    angle_sw = sw_angles[angle_name]
                    try:
                        exp_r = angle_sw["r"]
                        exp_g = angle_sw["g"]
                        exp_b = angle_sw["b"]
                        is_unified = abs(exp_r - exp_g) < 0.01 and abs(exp_g - exp_b) < 0.01
                        sw_gain = angle_sw.get("unified_gain", 1.0)
                        hardware.camera.apply_settings(
                            exposures=(
                                {"all": exp_g}
                                if is_unified
                                else {"r": exp_r, "g": exp_g, "b": exp_b}
                            ),
                            unified_gain=sw_gain,
                            analog_red=ctx.simple_wb_analog_red,
                            analog_blue=ctx.simple_wb_analog_blue,
                            individual_exposure=not is_unified,
                        )
                        logger.debug(
                            "  Simple WB: R=%.1fms, G=%.1fms, B=%.1fms "
                            "(scale=%sx, gain=%.2f, aR=%.3f, aB=%.3f)",
                            exp_r,
                            exp_g,
                            exp_b,
                            angle_sw.get("scale", "?"),
                            sw_gain,
                            ctx.simple_wb_analog_red,
                            ctx.simple_wb_analog_blue,
                        )
                    except Exception as e:
                        logger.warning(f"Simple WB failed for {angle_name}: {e}")
                        if angle_idx < len(params["exposures"]):
                            hardware.set_exposure(params["exposures"][angle_idx])
                else:
                    logger.info(
                        f"  Simple WB: no data for {angle_name}, using calibration with scale"
                    )
                    if ctx.jai_calibration is not None:
                        applied, _ = apply_jai_calibration_for_angle(
                            hardware=hardware,
                            jai_calibration=ctx.jai_calibration,
                            angle=angle,
                            per_angle=False,
                            logger=logger,
                        )
                        if not applied and angle_idx < len(params["exposures"]):
                            hardware.set_exposure(params["exposures"][angle_idx])
                    elif angle_idx < len(params["exposures"]):
                        hardware.set_exposure(params["exposures"][angle_idx])

            elif ctx.wb_mode == "simple" and ctx.jai_calibration is not None:
                applied, _ = apply_jai_calibration_for_angle(
                    hardware=hardware,
                    jai_calibration=ctx.jai_calibration,
                    angle=angle,
                    per_angle=False,
                    logger=logger,
                )
                if not applied and angle_idx < len(params["exposures"]):
                    hardware.set_exposure(params["exposures"][angle_idx])

            elif ctx.jai_calibration is not None:
                applied, _ = apply_jai_calibration_for_angle(
                    hardware=hardware,
                    jai_calibration=ctx.jai_calibration,
                    angle=angle,
                    per_angle=ctx.white_balance_per_angle,
                    logger=logger,
                )
                if not applied and angle_idx < len(params["exposures"]):
                    try:
                        hardware.camera.disable_individual_exposure()
                        hardware.camera.disable_individual_gain()
                        hardware.camera.set_rb_analog_gains(analog_red=1.0, analog_blue=1.0)
                    except Exception:
                        pass
                    exposure_ms = params["exposures"][angle_idx]
                    hardware.set_exposure(exposure_ms)
                    logger.info(f"  JAI calibration failed, using single exposure: {exposure_ms}ms")
            elif angle_idx < len(params["exposures"]):
                exposure_ms = params["exposures"][angle_idx]
                hardware.set_exposure(exposure_ms)
            t_exp = log_timing(logger, f"Set exposure for angle {angle}deg", t_exp)

            hardware.wait_for_rotation()
            t_rot = log_timing(logger, f"Rotation to {angle}deg", t_rot)

            if xy_move_pending:
                hardware.wait_for_xy()
                xy_move_pending = False

            t_snap = time.perf_counter()
            image, metadata = hardware.snap_image(debayering=False)
            t_snap = log_timing(
                logger,
                f"Snap image at {angle}deg (includes camera+USB+internal processing)",
                t_snap,
            )

            if image is None:
                logger.error(f"Failed to acquire image at angle {angle}")
                continue

            t_stats = time.perf_counter()
            img_mean = image.mean((0, 1))
            t_stats = log_timing(logger, f"Calculate image stats at {angle}deg", t_stats)
            logger.debug(f"  Image shape: {image.shape}, mean: {img_mean}")

            sat_warn_threshold = 101.0 if ctx.sat_monitor.should_suppress_warnings(angle) else 1.0
            sat_result = _check_saturation(
                image,
                f"tile {filename} at {angle}deg",
                logger,
                threshold_pct=sat_warn_threshold,
            )
            if sat_result:
                for ch in ("R", "G", "B"):
                    if sat_result.get(ch, 0) > tile_worst_sat[ch]:
                        tile_worst_sat[ch] = sat_result[ch]
                # Per-role saturation aggregation: track the worst per-channel
                # pct seen at any angle that classifies into each role. PPM
                # uncrossed (~90 deg) hits role_high; crossed/positive/negative
                # hit role_low. Non-PPM modalities collapse all into role_normal.
                role = _saturation_role_for(ctx.modality, angle)
                worst_this_angle = max(sat_result.values()) if sat_result else 0.0
                if worst_this_angle > tile_role_sat.get(role, 0.0):
                    tile_role_sat[role] = worst_this_angle

            # Per-tile percentile / mean / std stats, aggregated across angles.
            # P1 catches under-exposure (low p99) -- the same QuPath measurement
            # table now surfaces both saturation and dim-tile failure modes.
            try:
                _accumulate_tile_stats(tile_stats, _compute_tile_stats(image))
            except Exception as stats_err:
                logger.debug(f"  Stats compute failed at {angle}deg: {stats_err}")

            if ctx.sat_monitor.check_tile(
                sat_result,
                angle,
                pos_idx,
                filename,
                stage_x=current_stage_pos.x,
                stage_y=current_stage_pos.y,
                stage_z=current_stage_pos.z,
            ):
                ctx.sat_monitor.log_summary()
                if not _resolve_saturation_abort(ctx, logger):
                    raise RuntimeError(ctx.sat_monitor.abort_reason)

            # Save raw image
            if ctx.save_raw_tiles:
                raw_output_path = ctx.output_path.parent / "Raw" / ctx.output_path.name
                raw_image_path = _tile_dir(ctx, str(angle), base=raw_output_path) / filename
                t_mkdir = time.perf_counter()
                if not raw_image_path.parent.exists():
                    raw_image_path.parent.mkdir(parents=True, exist_ok=True)
                t_mkdir = log_timing(logger, f"Create directories at {angle}deg", t_mkdir)
                try:
                    write_position_metadata(
                        ctx.metadata_txt_for_positions,
                        raw_image_path,
                        hardware,
                        ctx.modality,
                    )
                    raw_pixel_size = hardware.get_pixel_size_um()
                    ctx.write_pool.submit(
                        ome_tiff_writer,
                        filename=str(raw_image_path),
                        pixel_size_um=raw_pixel_size,
                        data=image,
                    )
                    logger.info(f"  Queued raw image write: {raw_image_path}")
                except Exception as e:
                    logger.warning(f"  Failed to queue raw image: {e}")

            image = ctx.flatfield.apply(image)

            # Apply background correction
            if (
                ctx.background_correction_enabled
                and angle in ctx.background_images
                and angle not in ctx.background_disabled_angles
            ):
                bg_img = ctx.background_images[angle]
                logger.debug(f"  Applying background correction for {angle} degrees")
                logger.debug(
                    f"    Background stats: mean={bg_img.mean():.1f}, std={bg_img.std():.1f}"
                )
                t_bg = time.perf_counter()
                image = BackgroundCorrectionUtils.apply_flat_field_correction(
                    image,
                    ctx.background_images[angle],
                    ctx.background_scaling_factors[angle],
                    method=ctx.background_correction_method,
                )
                t_bg = log_timing(logger, f"Background correction at {angle}deg", t_bg)
                logger.debug(
                    f"    Correction applied with method: {ctx.background_correction_method}"
                )
                logger.debug(f"    Post-correction RGB means: {image.mean(axis=(0,1))}")
                if not ctx.sat_monitor._is_uncrossed(angle):
                    _check_saturation(
                        image, f"post-correction tile {filename} at {angle}deg", logger
                    )
            elif ctx.background_correction_enabled and angle in ctx.background_disabled_angles:
                logger.info(
                    f"  Background correction SKIPPED for {angle} deg "
                    "(disabled by acquisition parameters - exposure mismatch or missing background)"
                )
            elif ctx.background_correction_enabled and angle not in ctx.background_images:
                logger.info(
                    f"  Background correction SKIPPED for {angle} deg "
                    "(no background image available)"
                )

            # Apply white balance (software-only, skip when hardware WB active)
            if (
                ctx.white_balance_enabled
                and ctx.jai_calibration is None
                and ctx.wb_mode not in ("camera_awb", "simple")
            ):
                if angle in ctx.angles_wb:
                    wb_profile = ctx.angles_wb[angle]
                else:
                    wb_profile = [1.0, 1.0, 1.0]
                    logger.warning(f"    No white balance profile for {angle} deg, using neutral")
                t_wb = time.perf_counter()
                gain = calculate_luminance_gain(*wb_profile)
                image = hardware.white_balance(image, white_balance_profile=wb_profile, gain=gain)
                t_wb = log_timing(logger, f"White balance at {angle}deg", t_wb)
                logger.info(
                    f"  Applied software white balance: R={wb_profile[0]:.2f}, G={wb_profile[1]:.2f}, B={wb_profile[2]:.2f}"
                )
            elif ctx.white_balance_enabled and (
                ctx.jai_calibration is not None or ctx.wb_mode in ("camera_awb", "simple")
            ):
                logger.debug(
                    f"  Software WB skipped (hardware WB active for {angle} deg, mode={ctx.wb_mode})"
                )

            # Save or accumulate image depending on Z-stack mode
            if not ctx.z_stack_enabled:
                image_path = _tile_dir(ctx, str(angle)) / filename
                if image_path.parent.exists():
                    proc_pixel_size = hardware.get_pixel_size_um()
                    ctx.write_pool.submit(
                        ome_tiff_writer,
                        filename=str(image_path),
                        pixel_size_um=proc_pixel_size,
                        data=image,
                    )
                    angle_images[angle] = image
                else:
                    logger.error(f"Failed to save {image_path} - parent directory missing")
            else:
                z_stack_images.setdefault(angle, []).append(image)
                if ctx.save_raw_tiles or ctx.preserve_z_planes:
                    z_plane_path = _plane_path(ctx, str(angle), z_idx, filename)
                    z_plane_path.parent.mkdir(parents=True, exist_ok=True)
                    ctx.write_pool.submit(
                        ome_tiff_writer,
                        filename=str(z_plane_path),
                        pixel_size_um=hardware.get_pixel_size_um(),
                        data=image,
                    )

            ctx.image_count += 1
            ctx.update_progress(ctx.image_count, ctx.total_images)

            angle_elapsed_ms = (time.perf_counter() - angle_start) * 1000
            logger.debug(f"  [TIMING] Total for angle {angle}deg: {angle_elapsed_ms:.1f}ms")

    # Z-stack projection
    if ctx.z_stack_enabled and ctx.projection_fn is not None:
        for angle in params["angles"]:
            if angle in z_stack_images and len(z_stack_images[angle]) > 0:
                projected = ctx.projection_fn(z_stack_images[angle])
                angle_images[angle] = projected
                image_path = _tile_dir(ctx, str(angle)) / filename
                if image_path.parent.exists():
                    ctx.write_pool.submit(
                        ome_tiff_writer,
                        filename=str(image_path),
                        pixel_size_um=hardware.get_pixel_size_um(),
                        data=projected,
                    )
        logger.info(
            "Z-stack projection (%s) computed for %d angles",
            params.get("z_projection", "max"),
            len(z_stack_images),
        )
    _return_to_stack_center(ctx, center_z)

    # Create birefringence image
    positive_angles = [a for a in angle_images if a > 0 and a != 90]
    negative_angles = [a for a in angle_images if a < 0]
    logger.debug(
        f"Biref check: angle_images keys={list(angle_images.keys())}, "
        f"positive={positive_angles}, negative={negative_angles}"
    )

    if positive_angles and negative_angles:
        pos_angle = min(positive_angles)
        neg_angle = max(negative_angles)
        biref_dir = _tile_dir(ctx, f"{pos_angle}.biref")
        tile_config_source = ctx.output_path / str(pos_angle) / "TileConfiguration.txt"
        if ctx.n_timepoints > 1:
            # The TileConfiguration belongs at the top of the group, not in t{tt}/.
            _copy_tile_configuration_once(
                tile_config_source, ctx.output_path / f"{pos_angle}.biref"
            )
            tile_config_source = None

        from ppm_library.imaging.writer import TifWriterUtils as PpmWriterUtils

        biref_pixel_size = hardware.get_pixel_size_um()
        biref_pos_img = angle_images[pos_angle]
        biref_neg_img = angle_images[neg_angle]
        ctx.write_pool.submit(
            PpmWriterUtils.create_normalized_birefringence_tile,
            pos_image=biref_pos_img,
            neg_image=biref_neg_img,
            output_dir=biref_dir,
            filename=filename,
            pixel_size_um=biref_pixel_size,
            tile_config_source=tile_config_source,
            logger=logger,
            min_intensity=params.get("biref_min_intensity", 0),
            input_max=ctx.ppm_high_bit_input_max,
        )
    elif ctx.preserve_z_planes and _submit_biref_planes(ctx, z_stack_images, filename, params):
        pass
    else:
        logger.warning(
            f"Skipping birefringence for tile {filename}: "
            f"need both positive (>0, !=90) and negative (<0) angles "
            f"but got angles={list(angle_images.keys())}"
        )

    tile_stats.pop("__counts__", None)
    return tile_worst_sat, tile_role_sat, tile_stats, xy_move_pending


def _acquire_tile_channels_z_outer(
    ctx: AcquisitionContext, pos, filename: str, current_stage_pos
) -> Tuple[dict, dict, dict]:
    """Z-outer / channel-inner variant of widefield acquisition.

    Acquires every channel at each Z plane, then steps Z. Used when
    --inner-axis channel is set. Trades hardware-switch cost (now
    channels x z_planes filter changes per tile instead of channels)
    for tight per-channel z registration -- right for live or
    drifting samples where channels acquired minutes apart at the
    same nominal z would otherwise decorrelate.

    Mirrors the saturation, projection and metadata semantics of the
    default _acquire_tile_channels body, but accumulators live outside
    the z loop so projection runs once at the end per channel.
    """
    logger = ctx.logger
    hardware = ctx.hardware
    # See _acquire_tile_channels: final 2D image per channel, retained only
    # for modalities that combine channels into a derived product.
    channel_images: dict = {}
    tile_worst_sat = {}
    tile_role_sat = {
        SATURATION_ROLE_LOW: 0.0,
        SATURATION_ROLE_HIGH: 0.0,
        SATURATION_ROLE_NORMAL: 0.0,
    }
    tile_stats: dict = {}

    CHANNEL_SAT_RUNAWAY_N = 3
    CHANNEL_SAT_PCT_THRESHOLD = 5.0

    channel_plan = resolve_channel_plan(
        ctx.ppm_settings,
        ctx.params.get("scan_type", ""),
        ctx.params.get("channels", []) or [],
        ctx.params.get("channel_exposures", []) or [],
        channel_intensity_overrides=ctx.params.get("channel_intensities") or None,
    )

    center_z = current_stage_pos.z

    # Per-channel state retained outside the z loop so projection and
    # saturation aggregation happen after the full sweep completes.
    per_channel_state: dict = {}
    for ch_entry in channel_plan:
        ch_id = ch_entry["id"]
        per_channel_state[ch_id] = {
            "entry": ch_entry,
            "z_stack_planes": [],
            "worst_sat_for_channel": {},
        }

    for z_idx, z_offset in _z_planes(ctx):
        if ctx.z_stack_enabled and z_offset != 0.0:
            target_z = center_z + z_offset
            hardware.move_to_position(Position(z=target_z))
            logger.debug(
                "Z-outer: plane %d/%d, Z=%.2f (offset=%+.1f)",
                z_idx + 1,
                _z_plane_count(ctx),
                target_z,
                z_offset,
            )

        for ch_entry in channel_plan:
            ch_id = ch_entry["id"]
            state = per_channel_state[ch_id]

            # Re-apply per-channel hardware on every visit -- the previous
            # channel at this z plane changed cube / light source. Exposure
            # is per-channel and must be re-set too.
            apply_channel_hardware_state(
                hardware, ch_entry, logger, preset_cache=ctx.channel_preset_cache
            )
            exposure_ms = float(ch_entry.get("exposure_ms") or 0)
            if exposure_ms > 0:
                hardware.set_exposure(exposure_ms)
                confirm_exposure(hardware, exposure_ms, f"channel {ch_entry['id']}")
                logger.debug("Channel %s: set exposure to %.2f ms", ch_id, exposure_ms)
            # After the exposure: the first call records the camera as the states are taken.
            _record_lc_state_readback(ctx, hardware, ch_entry, logger)

            image, metadata = hardware.snap_image()

            # Per-channel flat-field correction (same as the default path).
            # Skipped for LC-PolScope, whose backgrounds are applied in Stokes
            # space by the reconstruction rather than by dividing raw tiles.
            if (
                ctx.channel_background_images
                and ch_id in ctx.channel_background_images
                and not _uses_stokes_background(ctx)
            ):
                try:
                    image = BackgroundCorrectionUtils.apply_flat_field_correction(
                        image,
                        ctx.channel_background_images[ch_id],
                        scaling_factor=1.0,
                        method=ctx.background_correction_method or "divide",
                    )
                    logger.debug(
                        "  Applied %s background for channel %s",
                        ctx.background_correction_method or "divide",
                        ch_id,
                    )
                except Exception as bg_e:
                    logger.warning("  Channel %s background correction failed: %s", ch_id, bg_e)

            sat_result = _check_saturation(image, f"tile[{ch_id}]", logger)
            ctx.sat_monitor.record_channel(sat_result, ch_id)
            if sat_result:
                for ch_key, pct in sat_result.items():
                    if pct > state["worst_sat_for_channel"].get(ch_key, 0):
                        state["worst_sat_for_channel"][ch_key] = pct
                worst_this_channel = max(sat_result.values()) if sat_result else 0.0
                if worst_this_channel > tile_role_sat[SATURATION_ROLE_NORMAL]:
                    tile_role_sat[SATURATION_ROLE_NORMAL] = worst_this_channel

            try:
                _accumulate_tile_stats(tile_stats, _compute_tile_stats(image))
            except Exception as stats_err:
                logger.debug(f"  Stats compute failed for {ch_id}: {stats_err}")

            # After the checks above, which must see what the detector recorded
            image = ctx.flatfield.apply(image, ch_id)

            if not ctx.z_stack_enabled:
                # 2D mode: save directly. (Z-outer collapses to the same
                # write path as the default mode here -- no projection.)
                channel_images[ch_id] = image
                image_path = _tile_dir(ctx, str(ch_id)) / filename
                if image_path.parent.exists():
                    bf_pixel_size = hardware.get_pixel_size_um()
                    ctx.write_pool.submit(
                        ome_tiff_writer,
                        filename=str(image_path),
                        pixel_size_um=bf_pixel_size,
                        data=image,
                    )
                    ctx.image_count += 1
                    ctx.update_progress(ctx.image_count, ctx.total_images)
                try:
                    write_position_metadata(
                        ctx.metadata_txt_for_positions,
                        image_path,
                        hardware,
                        ctx.modality,
                    )
                except Exception as e:
                    logger.warning(
                        f"  Failed to write position text {ctx.metadata_txt_for_positions}: {e}"
                    )
            else:
                # Z-stack: accumulate planes for end-of-sweep projection.
                state["z_stack_planes"].append(image)
                if ctx.save_raw_tiles or ctx.preserve_z_planes:
                    z_plane_path = _plane_path(ctx, str(ch_id), z_idx, filename)
                    z_plane_path.parent.mkdir(parents=True, exist_ok=True)
                    ctx.write_pool.submit(
                        ome_tiff_writer,
                        filename=str(z_plane_path),
                        pixel_size_um=hardware.get_pixel_size_um(),
                        data=image,
                    )
                ctx.image_count += 1
                ctx.update_progress(ctx.image_count, ctx.total_images)

    # Restore Z to the tile center. The z-sweep leaves the stage parked at
    # the last plane (the top offset); without this the next tile reads the
    # current stage Z as its new center_z and the z-stack ratchets up one
    # z-step per tile until it runs past the stage limit. The channel-outer
    # path restores per-channel for the same reason.
    if ctx.z_stack_enabled:
        hardware.move_to_position(Position(z=center_z))

    # Post-sweep: per-channel projection (z-stack only).
    if ctx.z_stack_enabled and ctx.projection_fn is not None:
        for ch_entry in channel_plan:
            ch_id = ch_entry["id"]
            planes = per_channel_state[ch_id]["z_stack_planes"]
            if not planes:
                continue
            projected = ctx.projection_fn(planes)
            channel_images[ch_id] = projected
            image_path = _tile_dir(ctx, str(ch_id)) / filename
            if image_path.parent.exists():
                ctx.write_pool.submit(
                    ome_tiff_writer,
                    filename=str(image_path),
                    pixel_size_um=hardware.get_pixel_size_um(),
                    data=projected,
                )
            logger.info(
                "Channel %s Z-stack projection (%s) computed for %d planes (z-outer mode)",
                ch_id,
                ctx.params.get("z_projection", "max"),
                len(planes),
            )
            try:
                write_position_metadata(
                    ctx.metadata_txt_for_positions, image_path, hardware, ctx.modality
                )
            except Exception as e:
                logger.warning(
                    f"  Failed to write position text {ctx.metadata_txt_for_positions}: {e}"
                )

    # Per-channel saturation aggregation + runaway detection. Same logic
    # as the default path but applied once after the full sweep.
    for ch_entry in channel_plan:
        ch_id = ch_entry["id"]
        worst_sat_for_channel = per_channel_state[ch_id]["worst_sat_for_channel"]
        if worst_sat_for_channel:
            for ch_key, pct in worst_sat_for_channel.items():
                key = f"{ch_id}/{ch_key}"
                if pct > tile_worst_sat.get(key, 0):
                    tile_worst_sat[key] = pct
            worst_channel_sat = max(worst_sat_for_channel.values(), default=0.0)
            if worst_channel_sat > CHANNEL_SAT_PCT_THRESHOLD:
                ctx.channel_consecutive_saturated[ch_id] = (
                    ctx.channel_consecutive_saturated.get(ch_id, 0) + 1
                )
                if ctx.channel_consecutive_saturated[ch_id] == CHANNEL_SAT_RUNAWAY_N:
                    logger.error(
                        "CHANNEL SATURATION RUNAWAY: channel %s has "
                        "exceeded %.1f%% worst-channel saturation on "
                        "%d consecutive tiles (current: %.1f%%). "
                        "Consider cancelling and lowering the %s "
                        "intensity before more imaging time is wasted.",
                        ch_id,
                        CHANNEL_SAT_PCT_THRESHOLD,
                        CHANNEL_SAT_RUNAWAY_N,
                        worst_channel_sat,
                        ch_id,
                    )
            else:
                ctx.channel_consecutive_saturated[ch_id] = 0
        else:
            ctx.channel_consecutive_saturated[ch_id] = 0

    _maybe_reconstruct_lcpolscope_tile(
        ctx,
        channel_plan,
        channel_images,
        filename,
        {cid: st["z_stack_planes"] for cid, st in per_channel_state.items()},
    )

    tile_stats.pop("__counts__", None)
    return tile_worst_sat, tile_role_sat, tile_stats


def _write_derived_polscope_tile(*, filename, pixel_size_um, data, channel_name, map_annotations):
    """Write one derived LC-PolScope tile with its provenance in the OME-XML.

    Not ome_tiff_writer: that adapter replaces the OME description with a
    version string, so there is nowhere for the metadata to live. Retardance
    and especially orientation carry constraints a reader cannot infer from
    the pixels -- orientation is axial, and is measured in the image frame --
    and losing them is how an orientation channel gets averaged or mirrored
    into a plausible-looking wrong answer.
    """
    from microscope_imageprocessing.io.ome_writer import StackWriter

    arr = np.asarray(data)
    writer = StackWriter(
        filename,
        size_t=1,
        size_z=1,
        size_c=1,
        size_y=int(arr.shape[0]),
        size_x=int(arr.shape[1]),
        dtype=arr.dtype,
        pixel_size_um=pixel_size_um,
        channel_names=[channel_name],
        map_annotations=map_annotations,
        granularity="single",
        bigtiff=False,
        # The orientation colour image is (Y, X, 3) RGB; the others are scalar.
        photometric="rgb" if arr.ndim == 3 else "minisblack",
    )
    try:
        writer.write_frame(arr, t=0, z=0, c=0)
    finally:
        writer.close()


def _check_lcpolscope_background(
    modality, background_dir, settings, params, channel_background_images, logger
) -> Dict[str, Any]:
    """LC-PolScope only: validate the loaded background states, dropping them if they do not fit.

    Returns the background's provenance (empty when none is used). On a fatal
    mismatch the backgrounds are REMOVED from ``channel_background_images`` and
    the run reconstructs uncorrected, with an ERROR saying why: an uncorrected
    retardance map is honest, one corrected against the wrong polarization
    states is quietly wrong everywhere.
    """
    import json

    from microscope_command_server.modality.lcpolscope import (
        BACKGROUND_PROVENANCE_FILE,
        LCPOLSCOPE_CONFIG,
        background_problems,
    )

    if get_modality_config(modality) is not LCPOLSCOPE_CONFIG:
        return {}
    provenance: Dict[str, Any] = {}
    path = Path(background_dir) / BACKGROUND_PROVENANCE_FILE
    if path.is_file():
        try:
            provenance = json.loads(path.read_text())
        except Exception as exc:
            logger.warning("Could not read %s: %s", path, exc)
    recon = (((settings or {}).get("modalities", {}) or {}).get("lcpolscope", {}) or {}).get(
        "reconstruction"
    ) or {}
    exposures = {}
    for cid, ms in zip(params.get("channels") or [], params.get("channel_exposures") or []):
        try:
            exposures[str(cid)] = float(ms)
        except (TypeError, ValueError):
            continue
    fatal, advisory = background_problems(provenance, recon, exposures)
    if fatal:
        for message in fatal:
            logger.error(
                "LC-PolScope background in %s NOT used: %s This run reconstructs WITHOUT "
                "background correction.",
                background_dir,
                message,
            )
        channel_background_images.clear()
        return {}
    for message in advisory:
        logger.warning("LC-PolScope background: %s", message)
    provenance = dict(provenance)
    provenance["folder"] = str(background_dir)
    logger.info(
        "LC-PolScope background from %s: collected %s under the LC calibration of %s, %s frames "
        "per state",
        background_dir,
        provenance.get("collected_at", "?"),
        provenance.get("lc_calibrated_at", "?"),
        provenance.get("frames", "?"),
    )
    return provenance


def _preserve_lcpolscope_record(modality, output_path, settings, provenance, logger):
    """LC-PolScope only: keep the run's background and calibration with its tiles."""
    from microscope_command_server.modality.lcpolscope import (
        LCPOLSCOPE_CONFIG,
        preserve_run_record,
    )

    try:
        if get_modality_config(modality) is not LCPOLSCOPE_CONFIG:
            return {}
        recon = (((settings or {}).get("modalities", {}) or {}).get("lcpolscope", {}) or {}).get(
            "reconstruction"
        ) or {}
        return preserve_run_record(output_path, recon, provenance, logger)
    except Exception as exc:
        logger.warning("LC-PolScope run record not kept (non-fatal): %s", exc)
        return {}


def _setup_lcpolscope_drift(ctx):
    """LC-PolScope only: the drift correction's record for this run, or None when it is off.

    Off unless the acquisition dialog's checkbox (``--bg-drift``) or ``reconstruction.drift_correction``
    asks for it, and off (with a warning) without a
    measured background, which the leftover is measured against. A bad block is reported at
    ERROR and the run goes on without it: the retardance and orientation tiles do not depend on
    it, only the extra corrected copies do.
    """
    from microscope_command_server.modality.lcpolscope import LCPOLSCOPE_CONFIG, PROTECTED_FOLDER
    from microscope_command_server.modality.lcpolscope_drift import (
        DRIFT_FOLDER,
        DriftLog,
        background_spot,
        drift_settings_for_run,
        parse_time,
    )

    if get_modality_config(ctx.modality) is not LCPOLSCOPE_CONFIG:
        return None
    modalities = (ctx.ppm_settings or {}).get("modalities", {}) or {}
    recon = (modalities.get("lcpolscope") or {}).get("reconstruction") or {}
    run_choice = (ctx.params or {}).get("bg_drift")
    try:
        settings = drift_settings_for_run(
            recon, run_choice, (ctx.params or {}).get("bg_drift_interval_min")
        )
    except (TypeError, ValueError) as exc:
        ctx.logger.error(
            "reconstruction.drift_correction NOT used: %s. The run goes on without drift correction.",
            exc,
        )
        return None
    if settings is None:
        if run_choice is False:
            ctx.logger.info("LC-PolScope drift correction off for this run (acquisition dialog).")
        return None
    if (recon.get("estimated_background") or {}).get("enabled") is True:
        ctx.logger.error(
            "reconstruction.drift_correction NOT used: reconstruction.estimated_background is also "
            "enabled, and its per-tile fit already removes a uniform leftover, so the drift "
            "correction would subtract it twice. Enable one of them."
        )
        return None
    provenance = ctx.lcps_background_provenance or {}
    if not ctx.channel_background_images or not provenance:
        ctx.logger.warning(
            "LC-PolScope drift correction is on in the YAML but this run has no measured "
            "background to measure the drift against; it is skipped."
        )
        return None
    exposure_ratio = 1.0
    taken = provenance.get("exposure_ms") or {}
    for cid, ms in zip(ctx.params.get("channels") or [], ctx.params.get("channel_exposures") or []):
        try:
            if taken.get(str(cid)):
                exposure_ratio = float(ms) / float(taken[str(cid)])
                break
        except (TypeError, ValueError):
            continue
    log = DriftLog(
        settings=settings,
        background_time=parse_time(provenance.get("collected_at")),
        reference_xyz=background_spot(provenance.get("folder")),
        exposure_ratio=exposure_ratio,
        # With the background and calibration the run used: tile cleanup keeps _protected.
        folder=ctx.output_path / PROTECTED_FOLDER / DRIFT_FOLDER,
    )
    if settings.reference_interval_min > 0 and log.reference_xyz is None:
        ctx.logger.warning(
            "Drift correction: the background folder has no stage position "
            "(background_settings.yml context.stage_xy_um / stage_z_um), so the background "
            "spot cannot be revisited; tile glass only."
        )
    ctx.logger.info(
        "LC-PolScope drift correction on: %s; background taken %s at %s",
        settings.describe(),
        provenance.get("collected_at", "?"),
        log.reference_xyz,
    )
    return log


def _maybe_visit_drift_reference(ctx, final: bool = False) -> None:
    """Step B of the drift correction: when a visit is due, take the five states at the spot
    where the background was taken, record the leftover there, and come back.

    XY moves at the current Z (where the tiles are), then Z to the background's Z; the return
    reverses that, ending exactly where the stage was. A failure is logged and the run goes on.
    """
    drift = getattr(ctx, "lcps_drift", None)
    if drift is None or drift.reference_xyz is None or drift.settings.reference_interval_min <= 0:
        return
    if not final and not drift.reference_due(time.time()):
        return
    from microscope_command_server.modality.lcpolscope import measure_drift_reference
    from microscope_command_server.modality.lcpolscope_drift import (
        FIRST_VISIT_FOLDER,
        LAST_VISIT_FOLDER,
    )

    if ctx.is_cancelled():
        raise _AcquisitionCancelled()
    logger = ctx.logger
    hardware = ctx.hardware
    here = hardware.get_current_position()
    x, y, z = drift.reference_xyz
    t_visit = time.perf_counter()
    try:
        hardware.move_to_position(Position(x, y))
        hardware.move_to_position(Position(z=z))
        channel_plan = resolve_channel_plan(
            ctx.ppm_settings,
            ctx.params.get("scan_type", ""),
            ctx.params.get("channels", []) or [],
            ctx.params.get("channel_exposures", []) or [],
            channel_intensity_overrides=ctx.params.get("channel_intensities") or None,
        )
        images = {}
        times = []
        for ch_entry in channel_plan:
            apply_channel_hardware_state(
                hardware, ch_entry, logger, preset_cache=ctx.channel_preset_cache
            )
            exposure_ms = float(ch_entry.get("exposure_ms") or 0)
            if exposure_ms > 0:
                hardware.set_exposure(exposure_ms)
                confirm_exposure(hardware, exposure_ms, f"channel {ch_entry['id']}")
            frames = []
            for _ in range(drift.settings.reference_frames):
                times.append(time.time())
                frames.append(np.asarray(hardware.snap_image()[0], dtype=np.float32))
            images[ch_entry["id"]] = np.mean(frames, axis=0)
        modalities = (ctx.ppm_settings or {}).get("modalities", {}) or {}
        recon = (modalities.get("lcpolscope") or {}).get("reconstruction") or {}
        vx, vy, n = measure_drift_reference(
            images, [e["id"] for e in channel_plan], recon, ctx.channel_background_images
        )
        # The first and the last visit keep their state images; the rest only their numbers.
        kept = None
        if final:
            kept = drift.save_reference_images(LAST_VISIT_FOLDER, images)
        elif not drift.references:
            kept = drift.save_reference_images(FIRST_VISIT_FOLDER, images)
        drift.add_reference(float(np.mean(times)), vx, vy, n, images_folder=kept)
        logger.info(
            "Drift reference at the background spot: %.3f nm (%s visit, %.1f s)",
            float(np.hypot(vx, vy)),
            "last" if final else "scheduled",
            time.perf_counter() - t_visit,
        )
    except _AcquisitionCancelled:
        raise
    except Exception as exc:
        logger.warning("Drift reference visit failed (the run goes on): %s", exc)
    finally:
        try:
            hardware.move_to_position(Position(z=here.z))
            hardware.move_to_position(Position(here.x, here.y))
        except Exception as exc:
            logger.error("Could not return the stage after the drift reference visit: %s", exc)
            raise


def _apply_lcpolscope_drift(ctx) -> None:
    """Step C of the drift correction: model the leftover and write the corrected copies.
    Never fails the acquisition: the original tiles are complete without it."""
    drift = getattr(ctx, "lcps_drift", None)
    if drift is None:
        return
    from microscope_command_server.modality.lcpolscope import apply_drift_correction

    try:
        summary = apply_drift_correction(
            ctx.output_path, drift, _write_derived_polscope_tile, ctx.logger
        )
        record = ctx.params.get("polscope_record")
        if isinstance(record, dict):
            record["drift_correction"] = {k: v for k, v in summary.items() if k != "per_tile"}
    except Exception as exc:
        ctx.logger.error(
            "LC-PolScope drift correction failed (originals unaffected): %s", exc, exc_info=True
        )


def _uses_stokes_background(ctx) -> bool:
    """True when this acquisition corrects background in Stokes space.

    LC-PolScope must NOT have its raw state tiles flat-field divided: QLIPP
    applies the background inside the inversion, using the background state
    intensities. Dividing first is a different operation that biases
    retardance and orientation with no visible symptom, so the channel
    acquisition paths skip the divide and hand the loaded per-channel
    backgrounds to the reconstruction instead.
    """
    from microscope_command_server.modality.lcpolscope import LCPOLSCOPE_CONFIG

    return get_modality_config(ctx.modality) is LCPOLSCOPE_CONFIG


def _record_lc_state_readback(ctx, hardware, ch_entry, logger) -> None:
    """LC-PolScope only: read the crystals back the first time each state is applied.

    The work lives in the modality module (``lcpolscope.record_state_readback``)
    so it can be tested without importing this one; this is the call site.
    """
    from microscope_command_server.modality.lcpolscope import record_state_readback

    record_state_readback(ctx, hardware, ch_entry, logger)


def _maybe_reconstruct_lcpolscope_tile(
    ctx, channel_plan, channel_images, filename, plane_images=None
) -> None:
    """Queue LC-PolScope birefringence reconstruction once a tile's states are in hand.

    ``plane_images`` (channel id -> list of Z planes, in ``_z_planes`` order) is used when a
    Z-stack keeps its planes instead of projecting them, so ``channel_images`` is empty: each
    plane is reconstructed on its own and written as ``{retardance,...}/[t{tt}/]z{zz}/{filename}``,
    the layout of the raw state planes, so the derived outputs stitch as Z-stacks too.

    No-op for every other modality. The channel order comes from the resolved
    acquisition plan rather than dict iteration, because the states are
    consumed positionally and a permutation silently rotates or mirrors the
    orientation map.

    A refusal does not abort the run: the raw state images are already saved,
    so the acquisition is still usable and reconstruction can be re-run
    offline. It is logged once per acquisition rather than once per tile,
    since the conditions that cause it are set at acquisition start and would
    otherwise repeat for every position.
    """
    from microscope_command_server.modality.lcpolscope import (
        LCPOLSCOPE_CONFIG,
        ReconstructionRefused,
    )

    if get_modality_config(ctx.modality) is not LCPOLSCOPE_CONFIG:
        return

    modalities = (ctx.ppm_settings or {}).get("modalities", {}) or {}
    recon_cfg = (modalities.get("lcpolscope") or {}).get("reconstruction") or {}
    if ctx.params.get("display_colormap"):
        recon_cfg = {**recon_cfg, "display_colormap": ctx.params["display_colormap"]}
    if ctx.params.get("display_ceiling_nm"):
        recon_cfg = {
            **recon_cfg,
            "display_retardance_ceiling_nm": ctx.params["display_ceiling_nm"],
        }

    channel_order = [entry["id"] for entry in channel_plan]
    jobs = [(channel_images, _timepoint_filename(ctx, filename))]
    if plane_images and not any(cid in channel_images for cid in channel_order):
        counts = {len(plane_images.get(cid) or []) for cid in channel_order}
        if len(counts) == 1 and 0 not in counts:
            planes = _z_planes(ctx)[: counts.pop()]
            jobs = [
                (
                    {cid: plane_images[cid][k] for cid in channel_order},
                    # The raw planes' own layout, relative to the group folder.
                    _plane_path(ctx, None, z_idx, filename).relative_to(ctx.output_path).as_posix(),
                )
                for k, (z_idx, _offset) in enumerate(planes)
            ]
    try:
        for images, out_name in jobs:
            queued = _submit_lcpolscope_reconstruction(
                ctx, recon_cfg, channel_order, images, out_name
            )
            if queued is False:
                _mark_reconstruction_not_run(
                    ctx, "the reconstruction settings are incomplete (see the server log)"
                )
    except ReconstructionRefused as e:
        if not getattr(ctx, "_lcps_refusal_logged", False):
            ctx.logger.error(
                "LC-PolScope reconstruction refused (raw state images are still "
                "being saved, so this run can be reconstructed offline): %s",
                e,
            )
            ctx._lcps_refusal_logged = True
        _mark_reconstruction_not_run(ctx, str(e))


#: Written in a region's tile folder when its derived images were not made. QPSC asks the
#: operator before deleting tiles from a run that has one.
RECONSTRUCTION_NOT_RUN_FILE = "RECONSTRUCTION_NOT_RUN.txt"


def _mark_reconstruction_not_run(ctx, reason: str) -> None:
    """Write the marker once per acquisition; a failure to write is logged, never raised."""
    if getattr(ctx, "_reconstruction_marker_written", False) or ctx.output_path is None:
        return
    ctx._reconstruction_marker_written = True
    try:
        text = (reason or "").encode("ascii", errors="replace").decode("ascii")
        (Path(ctx.output_path) / RECONSTRUCTION_NOT_RUN_FILE).write_text(
            "Retardance and orientation were not computed for this run. The raw state images "
            "in this folder are the only copy they can be computed from.\nReason: " + text + "\n",
            encoding="ascii",
        )
    except OSError as e:
        ctx.logger.warning("Could not write %s: %s", RECONSTRUCTION_NOT_RUN_FILE, e)


def _submit_lcpolscope_reconstruction(ctx, recon_cfg, channel_order, images, out_name) -> bool:
    """One ``submit_tile_reconstruction`` call; False when it was skipped, not queued."""
    from microscope_command_server.modality.lcpolscope import submit_tile_reconstruction

    return submit_tile_reconstruction(
        channel_images=images,
        channel_order=channel_order,
        reconstruction_cfg=recon_cfg,
        output_path=ctx.output_path,
        # A time-lapse keeps each timepoint's derived tiles in t{tt}/ of each folder.
        filename=out_name,
        pixel_size_um=ctx.hardware.get_pixel_size_um(),
        write_pool=ctx.write_pool,
        ome_writer=_write_derived_polscope_tile,
        # The divide was skipped for this modality, so the tiles are raw.
        raw_tiles_flat_fielded=False,
        background_images=ctx.channel_background_images or None,
        lc_state_readback=getattr(ctx, "_lc_state_readback", None),
        camera=getattr(ctx, "_lc_camera", None),
        camera_problems=getattr(ctx, "_lc_camera_problems", None),
        lc_adapter_wavelength_nm=getattr(ctx, "_lc_adapter_wavelength_nm", None),
        background_provenance=ctx.lcps_background_provenance or None,
        drift_log=getattr(ctx, "lcps_drift", None),
        logger_=ctx.logger,
    )


def _acquire_tile_channels(
    ctx: AcquisitionContext, pos, filename: str, current_stage_pos
) -> Tuple[dict, dict, dict]:
    """Acquire all channels for a single tile position (widefield IF).

    Returns (tile_worst_sat, tile_role_sat, tile_stats).
    Channel-based modalities have no angle concept, so all saturation is
    reported under SaturationRole.SIGNAL_NORMAL.

    Dispatches on the per-acquisition --inner-axis flag (parsed into
    ctx.params["inner_axis"]):
      - "z" (default, current behavior): channel-outer / z-inner. One channel
        sweeps its full z-stack before the cube/light path switches to the
        next channel. Minimizes filter-cube changes; right for fixed slides.
      - "channel": z-outer / channel-inner. Every channel is re-acquired at
        each z plane before z advances. Tight per-channel z registration at
        the cost of channels x z_planes hardware switches per tile; right
        for live samples or anything where focus drift could decorrelate
        channels acquired minutes apart.
    """
    inner_axis = ctx.params.get("inner_axis") or "z"
    if inner_axis == "channel":
        return _acquire_tile_channels_z_outer(ctx, pos, filename, current_stage_pos)
    # Fall through to the default channel-outer / z-inner body below for
    # inner_axis in {"z", None, anything-else}. Preserves byte-identical
    # behavior for callers that don't set --inner-axis.

    logger = ctx.logger
    hardware = ctx.hardware
    tile_worst_sat = {}
    tile_role_sat = {
        SATURATION_ROLE_LOW: 0.0,
        SATURATION_ROLE_HIGH: 0.0,
        SATURATION_ROLE_NORMAL: 0.0,
    }
    tile_stats: dict = {}

    CHANNEL_SAT_RUNAWAY_N = 3
    CHANNEL_SAT_PCT_THRESHOLD = 5.0

    channel_plan = resolve_channel_plan(
        ctx.ppm_settings,
        ctx.params.get("scan_type", ""),
        ctx.params.get("channels", []) or [],
        ctx.params.get("channel_exposures", []) or [],
        channel_intensity_overrides=ctx.params.get("channel_intensities") or None,
    )

    center_z = current_stage_pos.z

    # Final 2D image per channel, retained only for modalities that combine the
    # channels into a derived product (LC-PolScope). Empty and unused otherwise.
    channel_images: dict = {}
    # Every channel's Z planes, for an LC-PolScope Z-stack that keeps planes (no projection).
    plane_images: dict = {}

    for ch_entry in channel_plan:
        apply_channel_hardware_state(
            hardware, ch_entry, logger, preset_cache=ctx.channel_preset_cache
        )
        exposure_ms = float(ch_entry.get("exposure_ms") or 0)
        if exposure_ms > 0:
            hardware.set_exposure(exposure_ms)
            confirm_exposure(hardware, exposure_ms, f"channel {ch_entry['id']}")
            logger.debug("Channel %s: set exposure to %.2f ms", ch_entry["id"], exposure_ms)
        # After the exposure: the first call records the camera as the states are taken.
        _record_lc_state_readback(ctx, hardware, ch_entry, logger)

        ch_id = ch_entry["id"]
        z_stack_planes = []  # accumulate Z planes when z_stack_enabled
        worst_sat_for_channel = {}

        for z_idx, z_offset in _z_planes(ctx):
            # Move Z if doing Z-stack (skip for single-plane 2D)
            if ctx.z_stack_enabled and z_offset != 0.0:
                target_z = center_z + z_offset
                hardware.move_to_position(Position(z=target_z))
                logger.debug(
                    "Channel %s Z-stack: plane %d/%d, Z=%.2f (offset=%+.1f)",
                    ch_id,
                    z_idx + 1,
                    _z_plane_count(ctx),
                    target_z,
                    z_offset,
                )

            image, metadata = hardware.snap_image()

            # Per-channel flat-field correction
            # Skipped for LC-PolScope, whose backgrounds are applied in Stokes
            # space by the reconstruction rather than by dividing raw tiles.
            if (
                ctx.channel_background_images
                and ch_id in ctx.channel_background_images
                and not _uses_stokes_background(ctx)
            ):
                try:
                    image = BackgroundCorrectionUtils.apply_flat_field_correction(
                        image,
                        ctx.channel_background_images[ch_id],
                        scaling_factor=1.0,
                        method=ctx.background_correction_method or "divide",
                    )
                    logger.debug(
                        "  Applied %s background for channel %s",
                        ctx.background_correction_method or "divide",
                        ch_id,
                    )
                except Exception as bg_e:
                    logger.warning("  Channel %s background correction failed: %s", ch_id, bg_e)

            sat_result = _check_saturation(image, f"tile[{ch_id}]", logger)
            ctx.sat_monitor.record_channel(sat_result, ch_id)
            if sat_result:
                for ch_key, pct in sat_result.items():
                    if pct > worst_sat_for_channel.get(ch_key, 0):
                        worst_sat_for_channel[ch_key] = pct
                # Channel-based: no per-angle distinction, accumulate into normal role
                worst_this_channel = max(sat_result.values()) if sat_result else 0.0
                if worst_this_channel > tile_role_sat[SATURATION_ROLE_NORMAL]:
                    tile_role_sat[SATURATION_ROLE_NORMAL] = worst_this_channel

            try:
                _accumulate_tile_stats(tile_stats, _compute_tile_stats(image))
            except Exception as stats_err:
                logger.debug(f"  Stats compute failed for {ch_id}: {stats_err}")

            # After the checks above, which must see what the detector recorded
            image = ctx.flatfield.apply(image, ch_id)

            if not ctx.z_stack_enabled:
                # 2D mode: save directly
                channel_images[ch_id] = image
                image_path = _tile_dir(ctx, str(ch_id)) / filename
                if image_path.parent.exists():
                    bf_pixel_size = hardware.get_pixel_size_um()
                    ctx.write_pool.submit(
                        ome_tiff_writer,
                        filename=str(image_path),
                        pixel_size_um=bf_pixel_size,
                        data=image,
                    )
                    ctx.image_count += 1
                    ctx.update_progress(ctx.image_count, ctx.total_images)
                try:
                    write_position_metadata(
                        ctx.metadata_txt_for_positions,
                        image_path,
                        hardware,
                        ctx.modality,
                    )
                except Exception as e:
                    logger.warning(
                        f"  Failed to write position text {ctx.metadata_txt_for_positions}: {e}"
                    )
            else:
                # Z-stack mode: accumulate for projection
                z_stack_planes.append(image)
                if ctx.save_raw_tiles or ctx.preserve_z_planes:
                    z_plane_path = _plane_path(ctx, str(ch_id), z_idx, filename)
                    z_plane_path.parent.mkdir(parents=True, exist_ok=True)
                    ctx.write_pool.submit(
                        ome_tiff_writer,
                        filename=str(z_plane_path),
                        pixel_size_um=hardware.get_pixel_size_um(),
                        data=image,
                    )
                ctx.image_count += 1
                ctx.update_progress(ctx.image_count, ctx.total_images)

        if ctx.z_stack_enabled and z_stack_planes:
            plane_images[ch_id] = z_stack_planes
        # Z-stack projection per channel: reduce planes to single 2D image
        if ctx.z_stack_enabled and ctx.projection_fn is not None and z_stack_planes:
            projected = ctx.projection_fn(z_stack_planes)
            channel_images[ch_id] = projected
            image_path = _tile_dir(ctx, str(ch_id)) / filename
            if image_path.parent.exists():
                ctx.write_pool.submit(
                    ome_tiff_writer,
                    filename=str(image_path),
                    pixel_size_um=hardware.get_pixel_size_um(),
                    data=projected,
                )
            logger.info(
                "Channel %s Z-stack projection (%s) computed for %d planes",
                ch_id,
                ctx.params.get("z_projection", "max"),
                len(z_stack_planes),
            )
            try:
                write_position_metadata(
                    ctx.metadata_txt_for_positions, image_path, hardware, ctx.modality
                )
            except Exception as e:
                logger.warning(
                    f"  Failed to write position text {ctx.metadata_txt_for_positions}: {e}"
                )

        # Restore Z to center for next channel
        if ctx.z_stack_enabled:
            hardware.move_to_position(Position(z=center_z))

        # Aggregate per-channel saturation into tile_worst_sat + runaway detection
        if worst_sat_for_channel:
            for ch_key, pct in worst_sat_for_channel.items():
                key = f"{ch_id}/{ch_key}"
                if pct > tile_worst_sat.get(key, 0):
                    tile_worst_sat[key] = pct
            worst_channel_sat = max(worst_sat_for_channel.values(), default=0.0)
            if worst_channel_sat > CHANNEL_SAT_PCT_THRESHOLD:
                ctx.channel_consecutive_saturated[ch_id] = (
                    ctx.channel_consecutive_saturated.get(ch_id, 0) + 1
                )
                if ctx.channel_consecutive_saturated[ch_id] == CHANNEL_SAT_RUNAWAY_N:
                    logger.error(
                        "CHANNEL SATURATION RUNAWAY: channel %s has "
                        "exceeded %.1f%% worst-channel saturation on "
                        "%d consecutive tiles (current: %.1f%%). "
                        "Consider cancelling and lowering the %s "
                        "intensity before more imaging time is wasted.",
                        ch_id,
                        CHANNEL_SAT_PCT_THRESHOLD,
                        CHANNEL_SAT_RUNAWAY_N,
                        worst_channel_sat,
                        ch_id,
                    )
            else:
                ctx.channel_consecutive_saturated[ch_id] = 0
        else:
            ctx.channel_consecutive_saturated[ch_id] = 0

    _maybe_reconstruct_lcpolscope_tile(ctx, channel_plan, channel_images, filename, plane_images)

    tile_stats.pop("__counts__", None)
    return tile_worst_sat, tile_role_sat, tile_stats


def _acquire_tile_single(
    ctx: AcquisitionContext, pos, filename: str, current_stage_pos
) -> Tuple[dict, dict, dict]:
    """Acquire image(s) for a non-rotation tile (BF, fluorescence).

    Supports Z-stack: when z_stack_enabled, iterates Z-offsets around
    center_z, accumulates planes, and saves a projected 2D image.

    Returns (tile_worst_sat, tile_role_sat, tile_stats). Single-acquisition
    modalities have no angle concept, so all saturation lands in
    SaturationRole.SIGNAL_NORMAL.
    """
    logger = ctx.logger
    hardware = ctx.hardware
    params = ctx.params
    tile_worst_sat = {"R": 0.0, "G": 0.0, "B": 0.0}
    tile_role_sat = {
        SATURATION_ROLE_LOW: 0.0,
        SATURATION_ROLE_HIGH: 0.0,
        SATURATION_ROLE_NORMAL: 0.0,
    }
    tile_stats: dict = {}

    # Set exposure explicitly from params
    if params.get("exposures"):
        exposure_ms = float(params["exposures"][0])
        hardware.set_exposure(exposure_ms)
        logger.debug("Single-image path: set exposure to %.2f ms", exposure_ms)

    center_z = current_stage_pos.z
    z_stack_planes = []  # accumulate Z planes when z_stack_enabled

    for z_idx, z_offset in _z_planes(ctx):
        # Move Z if doing Z-stack (skip for single-plane 2D)
        if ctx.z_stack_enabled and z_offset != 0.0:
            target_z = center_z + z_offset
            hardware.move_to_position(Position(z=target_z))
            logger.debug(
                "Z-stack: plane %d/%d, Z=%.2f (offset=%+.1f)",
                z_idx + 1,
                _z_plane_count(ctx),
                target_z,
                z_offset,
            )

        image, metadata = hardware.snap_image()

        # Background correction
        if ctx.background_correction_enabled and ctx.background_images:
            bg_key = 0.0
            if bg_key in ctx.background_images:
                try:
                    bg_scale = (
                        ctx.background_scaling_factors.get(bg_key, 1.0)
                        if ctx.background_scaling_factors
                        else 1.0
                    )
                    image = BackgroundCorrectionUtils.apply_flat_field_correction(
                        image,
                        ctx.background_images[bg_key],
                        scaling_factor=bg_scale,
                        method=ctx.background_correction_method,
                    )
                except Exception as e:
                    logger.warning("  Background correction failed: %s", e)

        # Saturation check
        sat_result = _check_saturation(image, "tile", logger)
        ctx.sat_monitor.record_channel(sat_result, "the image")
        if sat_result:
            for ch_key, pct in sat_result.items():
                if pct > tile_worst_sat.get(ch_key, 0):
                    tile_worst_sat[ch_key] = pct
            # Single-image modalities: no angle context, treat as normal
            worst_this_image = max(sat_result.values()) if sat_result else 0.0
            if worst_this_image > tile_role_sat[SATURATION_ROLE_NORMAL]:
                tile_role_sat[SATURATION_ROLE_NORMAL] = worst_this_image

        try:
            _accumulate_tile_stats(tile_stats, _compute_tile_stats(image))
        except Exception as stats_err:
            logger.debug(f"  Stats compute failed: {stats_err}")

        # After the checks above, which must see what the detector recorded
        image = ctx.flatfield.apply(image)

        if not ctx.z_stack_enabled:
            # 2D mode: save directly
            image_path = _tile_dir(ctx, None) / filename
            if image_path.parent.exists():
                bf_pixel_size = hardware.get_pixel_size_um()
                ctx.write_pool.submit(
                    ome_tiff_writer,
                    filename=str(image_path),
                    pixel_size_um=bf_pixel_size,
                    data=image,
                )
        else:
            # Z-stack mode: accumulate for projection
            z_stack_planes.append(image)
            if ctx.save_raw_tiles or ctx.preserve_z_planes:
                z_plane_path = _plane_path(ctx, None, z_idx, filename)
                z_plane_path.parent.mkdir(parents=True, exist_ok=True)
                ctx.write_pool.submit(
                    ome_tiff_writer,
                    filename=str(z_plane_path),
                    pixel_size_um=hardware.get_pixel_size_um(),
                    data=image,
                )

        ctx.image_count += 1
        ctx.update_progress(ctx.image_count, ctx.total_images)

    # Z-stack projection: reduce planes to single 2D image
    if ctx.z_stack_enabled and ctx.projection_fn is not None and z_stack_planes:
        projected = ctx.projection_fn(z_stack_planes)
        image_path = _tile_dir(ctx, None) / filename
        if image_path.parent.exists():
            ctx.write_pool.submit(
                ome_tiff_writer,
                filename=str(image_path),
                pixel_size_um=hardware.get_pixel_size_um(),
                data=projected,
            )
        logger.info(
            "Z-stack projection (%s) computed for %d planes",
            ctx.params.get("z_projection", "max"),
            len(z_stack_planes),
        )
    _return_to_stack_center(ctx, center_z)

    try:
        image_path = _tile_dir(ctx, None) / filename
        write_position_metadata(ctx.metadata_txt_for_positions, image_path, hardware, ctx.modality)
    except Exception as e:
        logger.warning(f"  Failed to write position text {ctx.metadata_txt_for_positions}: {e}")

    tile_stats.pop("__counts__", None)
    return tile_worst_sat, tile_role_sat, tile_stats


#: A settled stage readback further than this from the commanded XY is reported.
#: A Prior step is 1 um and readbacks of settled tiles land within ~0.2 um, so
#: 5 um is well clear of granularity while still a small fraction of any tile
#: overlap -- an offset this size would show as a seam.
TILE_POSITION_TOLERANCE_UM = 5.0

#: Pause before the one re-read made when a settled readback disagrees with the
#: commanded XY, in case the controller's position report lags its Busy flag.
_TILE_POSITION_REREAD_DELAY_S = 0.1


def _xy_offset_um(actual, commanded) -> Optional[float]:
    """Euclidean XY distance between two positions, or None if either is incomplete."""
    try:
        dx = float(actual.x) - float(commanded.x)
        dy = float(actual.y) - float(commanded.y)
    except (TypeError, ValueError, AttributeError):
        return None
    return (dx * dx + dy * dy) ** 0.5


def _record_settled_tile_position(
    ctx: AcquisitionContext, pos, filename: str, xy_move_pending: bool
):
    """Read the tile's stage position once XY has settled and record it.

    The reading feeds tile_manifest.csv, TileConfiguration_Stage.txt and the
    tile's z_um measurement, so it must be where the images were taken. A
    non-AF tile's XY move is issued no-wait; reading before ``wait_for_xy()``
    caught a Prior stage partway through a move (2026-10-19, LC-PolScope
    2x2: tile 3 recorded at X=9973.4 for a commanded 9697.0, while image
    registration showed the tile was taken at 9697).

    When the settled reading still disagrees with the commanded XY by more than
    ``TILE_POSITION_TOLERANCE_UM``, the stage is waited on and read once more;
    a disagreement that survives that is logged as a WARNING naming the tile
    and both positions, since it may be a real positioning failure. The
    reading is recorded either way -- it is what the stage reports.

    Returns the recorded Position.
    """
    logger = ctx.logger
    hardware = ctx.hardware
    if xy_move_pending:
        hardware.wait_for_xy()
    actual = hardware.get_current_position()
    offset = _xy_offset_um(actual, pos)
    if offset is not None and offset > TILE_POSITION_TOLERANCE_UM:
        logger.debug(
            "Tile %s: settled readback (%.2f, %.2f) is %.2f um from the commanded "
            "(%.2f, %.2f); waiting on the XY stage and reading again",
            filename,
            actual.x,
            actual.y,
            offset,
            pos.x,
            pos.y,
        )
        time.sleep(_TILE_POSITION_REREAD_DELAY_S)
        hardware.wait_for_xy()
        actual = hardware.get_current_position()
        offset = _xy_offset_um(actual, pos)
        if offset is not None and offset > TILE_POSITION_TOLERANCE_UM:
            logger.warning(
                "Tile %s: stage reports (%.2f, %.2f) um after settling but the commanded "
                "position was (%.2f, %.2f) um -- %.2f um apart (tolerance %.1f um). The "
                "stage may not have reached this tile; recording the reported position.",
                filename,
                actual.x,
                actual.y,
                pos.x,
                pos.y,
                offset,
                TILE_POSITION_TOLERANCE_UM,
            )
    ctx.stage_positions_collected.append((filename, actual.x, actual.y, actual.z))
    return actual


#: Tiles of one kind (with or without autofocus) compared at the start of a run.
SLOWDOWN_BASELINE_TILES = 3
#: Most recent tiles of one kind compared with the start.
SLOWDOWN_RECENT_TILES = 10
#: How many times slower the recent median must be to warn.
SLOWDOWN_FACTOR = 3.0


def progress_slowdown_message(measurements, af_skip_count=0, af_strategy_name=None):
    """Says whether tiles have slowed down, and whether autofocus is the reason, or None.

    Tiles with and without autofocus are compared separately, each against the first tiles of
    the same kind, using medians, so a run whose first tile happened to skip autofocus, or a
    single slow tile, does not look like a slowdown. Autofocus is named as the cause only when
    the autofocus tiles slowed down and the others did not.

    Args:
        measurements: the run's tile records so far, each with "tile_time_ms" and "af_performed".
        af_skip_count: autofocus attempts that failed and were skipped.
        af_strategy_name: the autofocus strategy in use, for the message.

    Returns:
        The warning text, or None when there is no slowdown.
    """

    def slowdown(tiles):
        times = [float(m.get("tile_time_ms") or 0) for m in tiles]
        n = SLOWDOWN_BASELINE_TILES
        if len(times) < n + 3:
            return None
        base = statistics.median(times[:n])
        recent = statistics.median(times[n:][-SLOWDOWN_RECENT_TILES:])
        if base <= 0 or recent <= SLOWDOWN_FACTOR * base:
            return None
        return base / 1000.0, recent / 1000.0, len(times[n:][-SLOWDOWN_RECENT_TILES:])

    plain = slowdown([m for m in measurements if not m.get("af_performed")])
    focused = slowdown([m for m in measurements if m.get("af_performed")])
    if plain:
        base, recent, n = plain
        text = (
            "tiles without autofocus now take %.1fs (median of the last %d), %.1fx the %.1fs of "
            "the first ones. The slowdown is outside autofocus: stage moves, the camera, saving "
            "to disk, or the computer under load. Check the server log's per-tile lines."
            % (recent, n, recent / base, base)
        )
        if focused:
            text += " Tiles with autofocus slowed down too."
        return text
    if focused:
        base, recent, n = focused
        text = (
            "tiles with autofocus now take %.1fs (median of the last %d), %.1fx the %.1fs of the first ones, while tiles without autofocus did not slow down. "
            % (
                recent,
                n,
                recent / base,
                base,
            )
        )
        if af_skip_count > 0:
            # Tissue checks pass but autofocus keeps failing: the strategy is doing its job
            # and the Z the searches start from is wrong.
            text += (
                "%d autofocus attempt(s) failed and were skipped while the tissue check passed, "
                "which points to a starting Z far from the focal plane rather than to the "
                "strategy (%s). If the live view is out of focus, refocus and restart."
                % (af_skip_count, af_strategy_name)
            )
        else:
            text += (
                "The autofocus strategy (%s) may be a poor match for the sample (e.g. "
                "dense_texture on sparse IF); if focus is good, it is only slower, not wrong."
                % af_strategy_name
            )
        return text
    return None


def _record_tile_measurement(
    ctx: AcquisitionContext,
    pos_idx: int,
    filename: str,
    tile_start: float,
    needs_af: bool,
    af_type: str,
    drift: float,
    af_failed: bool,
    tile_worst_sat: dict,
    current_stage_pos,
    tile_role_sat: Optional[dict] = None,
    tile_stats: Optional[dict] = None,
) -> None:
    """Record per-tile measurement data and stream to NDJSON."""
    logger = ctx.logger
    tile_elapsed_ms = (time.perf_counter() - tile_start) * 1000
    logger.info(
        "Tile %d/%d: %.1fs (%s)",
        pos_idx + 1,
        len(ctx.positions),
        tile_elapsed_ms / 1000,
        "AF" if needs_af else "no-AF",
    )

    # Progress sanity check: a slowdown, and where it is
    if not ctx.progress_warning_fired:
        message = progress_slowdown_message(
            ctx.tile_measurements, ctx.af_skip_count, ctx.af_strategy_name
        )
        if message:
            logger.warning("PROGRESS SANITY CHECK: %s", message)
            ctx.progress_warning_fired = True

    # Periodic progress summary
    if (pos_idx + 1) % 100 == 0 and pos_idx > 0:
        completed = pos_idx + 1
        elapsed_total_s = (
            sum(m["tile_time_ms"] for m in ctx.tile_measurements) / 1000 + tile_elapsed_ms / 1000
        )
        avg_s = elapsed_total_s / completed
        remaining = len(ctx.positions) - completed
        eta_s = remaining * avg_s
        eta_h = eta_s / 3600
        throughput = completed / (elapsed_total_s / 3600) if elapsed_total_s > 0 else 0
        logger.info(
            "[PROGRESS] %d/%d (%.1f%%) | avg %.1fs/tile | ETA %.1fh | %.0f tiles/hr",
            completed,
            len(ctx.positions),
            100 * completed / len(ctx.positions),
            avg_s,
            eta_h,
            throughput,
        )

    tile_role_sat = tile_role_sat or {}
    role_low_pct = round(tile_role_sat.get(SATURATION_ROLE_LOW, 0.0), 1)
    role_high_pct = round(tile_role_sat.get(SATURATION_ROLE_HIGH, 0.0), 1)
    role_normal_pct = round(tile_role_sat.get(SATURATION_ROLE_NORMAL, 0.0), 1)

    # The "primary" role for this tile is whichever non-zero role has the
    # worst saturation, biased toward the role that actually matters for
    # filtering (LOW > NORMAL > HIGH). PPM tiles always carry both LOW (small
    # angles) and HIGH (uncrossed) roles; we expose both as separate fields
    # below and tag the dominant concerning role here. role_label is the
    # filtering-friendly tag QuPath measurements / dialogs use.
    if role_low_pct > 0:
        role_label = SATURATION_ROLE_LOW
    elif role_normal_pct > 0:
        role_label = SATURATION_ROLE_NORMAL
    elif role_high_pct > 0:
        role_label = SATURATION_ROLE_HIGH
    else:
        # No saturation at all; tag with what role the modality would assign
        # to a default (0 deg) tile so downstream filters still see a label.
        role_label = _saturation_role_for(ctx.modality, 0.0)

    tile_measurement_entry = {
        "position_index": pos_idx,
        "filename": filename,
        "z_um": round(current_stage_pos.z, 2),
        "af_performed": needs_af,
        "af_type": af_type,
        "af_strategy": ctx.af_strategy_name,
        "af_drift_um": round(drift, 2),
        "af_failed": af_failed,
        # None when the client did not score the macro image; else whether this tile is
        # on the autofocus allow-list.
        "af_tissue": (None if ctx.af_tissue_tiles is None else (pos_idx in ctx.af_tissue_tiles)),
        "tile_time_ms": round(tile_elapsed_ms, 0),
        "saturation_R_pct": round(tile_worst_sat.get("R", tile_worst_sat.get("Gray", 0)), 1),
        "saturation_G_pct": round(tile_worst_sat.get("G", tile_worst_sat.get("Gray", 0)), 1),
        "saturation_B_pct": round(tile_worst_sat.get("B", tile_worst_sat.get("Gray", 0)), 1),
        "saturation_worst_pct": round(max(tile_worst_sat.values()) if tile_worst_sat else 0, 1),
        # Role-aggregate saturation: LOW = small-angle PPM (saturation is bad);
        # HIGH = uncrossed (~90 deg, intentionally bright, saturation OK);
        # NORMAL = single-image/channel modalities. role_label is the filter
        # tag for the QuPath measurement table.
        "saturation_role": role_label,
        "saturation_role_low_pct": role_low_pct,
        "saturation_role_high_pct": role_high_pct,
        "saturation_role_normal_pct": role_normal_pct,
        "acq_order_index": pos_idx,
        # tile_start is a perf_counter() reading, not a wall-clock time: convert via the elapsed time
        "acq_timestamp_iso": time.strftime(
            "%Y-%m-%dT%H:%M:%S", time.localtime(time.time() - tile_elapsed_ms / 1000.0)
        ),
    }
    # Per-channel percentile / mean / std stats (P1 metrics). Surfaces dim-tile
    # under-exposure in the same QuPath measurement table as saturation.
    if tile_stats:
        for k, v in tile_stats.items():
            tile_measurement_entry[k] = v
        tile_measurement_entry["underexposed"] = bool(_stats_underexposed(tile_stats, ctx.modality))
    ctx.tile_measurements.append(tile_measurement_entry)

    if ctx.tile_measurements_stream is not None:
        try:
            ctx.tile_measurements_stream.write(json.dumps(tile_measurement_entry) + "\n")
            ctx.tile_measurements_stream.flush()
        except Exception as e:
            logger.debug("Failed to stream NDJSON entry for tile %d: %s", pos_idx, e)


def write_position_metadata(metadata_txt_for_positions, raw_image_path, hardware, modality):
    pos_read = hardware.get_current_position()
    line = (
        f"filename = {raw_image_path} ; "
        f"(x,y,z) = ({pos_read.x},{pos_read.y},{round(pos_read.z, 3)}); "
    )

    mod_config = get_modality_config(modality)
    if mod_config.has_rotation and hasattr(hardware, "get_psg_ticks"):
        angle = hardware.get_psg_ticks()
        line += f"r = {angle} ; "

    line += f"exposure (ms) = {hardware.get_exposure()}\n"

    with open(metadata_txt_for_positions, "a") as f:
        f.write(line)


def angle_to_name(angle: float, modality: Optional[str] = None) -> str:
    """Convert numeric angle to canonical name using modality config.

    Looks up the angle in the modality's angle_names mapping.
    Falls back to fuzzy matching (within 2 degrees) and then a generic label.

    Args:
        angle: Rotation angle in degrees
        modality: Modality identifier for config lookup (optional)

    Returns:
        Angle name (e.g., 'uncrossed', 'crossed', 'positive', 'negative')
    """
    mod_config = get_modality_config(modality)

    # Exact match first
    if angle in mod_config.angle_names:
        return mod_config.angle_names[angle]

    # Fuzzy match: find closest named angle within 2 degrees
    best_name = None
    best_dist = float("inf")
    for named_angle, name in mod_config.angle_names.items():
        dist = abs(angle - named_angle)
        if dist < best_dist and dist <= 2.0:
            best_dist = dist
            best_name = name

    if best_name is not None:
        return best_name

    return f"angle_{angle}"


def get_default_target_intensity(modality: str, angle: float) -> float:
    """Get default target intensity for background acquisition.

    Uses the modality config's angle_intensity_targets for angle-specific
    targets, falling back to the modality's default_target_intensity.

    Args:
        modality: Modality identifier (e.g., "ppm", "brightfield")
        angle: Rotation angle in degrees

    Returns:
        Target grayscale intensity (0-255)
    """
    mod_config = get_modality_config(modality)
    return mod_config.get_target_intensity(angle)


def load_calibration_targets_from_yaml(config_path: Path) -> Optional[Dict[str, Any]]:
    """
    Load calibration targets from imageprocessing YAML file.

    Looks for the calibration_targets section which contains:
    - target_intensities: Per-angle default targets
    - background_exposures: Achieved intensities from prior background collection

    Args:
        config_path: Path to the main config file (config_PPM.yml)

    Returns:
        Dictionary with calibration_targets data or None if not found
    """
    config_path = Path(config_path)

    # Derive imageprocessing file path
    config_name = config_path.stem
    if config_name.startswith("config_"):
        microscope_name = config_name[7:]
        imageprocessing_name = f"imageprocessing_{microscope_name}.yml"
    else:
        imageprocessing_name = f"imageprocessing_{config_name}.yml"

    imageprocessing_path = config_path.parent / imageprocessing_name

    if not imageprocessing_path.exists():
        return None

    try:
        with open(imageprocessing_path, "r") as f:
            ip_data = yaml.safe_load(f) or {}
        return ip_data.get("calibration_targets")
    except Exception as e:
        logger.warning(f"Failed to load calibration targets from {imageprocessing_path}: {e}")
        return None


def get_target_intensity_for_angle(
    angle: float,
    modality: str = "ppm",
    config_path: Optional[Path] = None,
) -> Tuple[float, str]:
    """Get target intensity for a specific angle with YAML priority logic.

    Priority order:
    1. background_exposures.angles.{name}.achieved_intensity (from prior BG collection)
    2. calibration_targets.target_intensities.{name} (YAML configured)
    3. Modality config defaults (based on optical properties)

    This ensures white balance calibration uses the same target intensity
    as background collection, so white-balanced images match backgrounds.

    Args:
        angle: Rotation angle in degrees
        modality: Modality identifier (default: "ppm")
        config_path: Path to config file (optional, enables YAML lookup)

    Returns:
        Tuple of (target_intensity, source) where source describes where
        the value came from (e.g., "background_exposures", "yaml_config", "default")
    """
    angle_name = angle_to_name(angle, modality=modality)

    # Try YAML lookup if config_path provided
    if config_path is not None:
        cal_targets = load_calibration_targets_from_yaml(config_path)
        if cal_targets is not None:
            # Priority 1: Check background_exposures (achieved intensity from BG collection)
            bg_exposures = cal_targets.get("background_exposures", {})
            if bg_exposures and "angles" in bg_exposures:
                angle_data = bg_exposures["angles"].get(angle_name)
                if angle_data and "achieved_intensity" in angle_data:
                    return (
                        float(angle_data["achieved_intensity"]),
                        "background_exposures",
                    )

            # Priority 2: Check configured target_intensities
            target_intensities = cal_targets.get("target_intensities", {})
            if angle_name in target_intensities:
                return float(target_intensities[angle_name]), "yaml_config"
            # Also check for 'default' key
            if "default" in target_intensities:
                return float(target_intensities["default"]), "yaml_config_default"

    # Priority 3: Hardcoded defaults
    return get_default_target_intensity(modality, angle), "default"


def get_target_intensity_for_background(modality: str, angle: float) -> float:
    """
    Get target intensity for background acquisition based on modality and angle.

    This is a convenience wrapper around get_target_intensity_for_angle() that
    only returns the intensity value (not the source). Use this for backward
    compatibility with existing code.

    For new code that needs to know where the value came from (e.g., to log
    whether YAML or defaults are being used), use get_target_intensity_for_angle().

    Args:
        modality: Modality identifier (e.g., "ppm", "brightfield")
        angle: Rotation angle in degrees (for PPM)

    Returns:
        Target grayscale intensity (0-255)

    Examples:
        >>> get_target_intensity_for_background("brightfield", 0)
        250.0
        >>> get_target_intensity_for_background("ppm", 90)
        245.0
        >>> get_target_intensity_for_background("ppm", 5)
        160.0
        >>> get_target_intensity_for_background("ppm", -5)
        160.0
        >>> get_target_intensity_for_background("ppm", 0)
        125.0
    """
    # For backward compatibility, use defaults only (no YAML lookup)
    # Callers that want YAML lookup should use get_target_intensity_for_angle()
    return get_default_target_intensity(modality, angle)


def save_background_exposures_to_yaml(
    config_path: Path,
    final_exposures: Dict[float, float],
    achieved_intensities: Dict[float, float],
    modality: str = "ppm",
    objective: Optional[str] = None,
    detector: Optional[str] = None,
) -> bool:
    """
    Save background collection exposures and achieved intensities to YAML.

    Updates the calibration_targets.background_exposures section in the
    imageprocessing YAML file. This data becomes the source of truth for
    target intensities in white balance calibration.

    Args:
        config_path: Path to the main config file (config_PPM.yml)
        final_exposures: Dictionary mapping angles to final exposure times (ms)
        achieved_intensities: Dictionary mapping angles to achieved median intensity
        modality: Modality name (e.g., "ppm")
        objective: Objective LOCI ID (optional)
        detector: Detector LOCI ID (optional)

    Returns:
        True if successfully saved, False otherwise
    """
    from datetime import datetime

    config_path = Path(config_path)

    # Derive imageprocessing file path
    config_name = config_path.stem
    if config_name.startswith("config_"):
        microscope_name = config_name[7:]
        imageprocessing_name = f"imageprocessing_{microscope_name}.yml"
    else:
        imageprocessing_name = f"imageprocessing_{config_name}.yml"

    imageprocessing_path = config_path.parent / imageprocessing_name

    try:
        # Load existing file or create empty dict
        if imageprocessing_path.exists():
            with open(imageprocessing_path, "r") as f:
                ip_data = yaml.safe_load(f) or {}
        else:
            ip_data = {}

        # Ensure calibration_targets section exists
        if "calibration_targets" not in ip_data:
            ip_data["calibration_targets"] = {}

        # Build background_exposures data
        angles_data = {}
        for angle, exposure_ms in final_exposures.items():
            angle_name = angle_to_name(angle, modality=modality)
            angles_data[angle_name] = {
                "angle_degrees": angle,
                "exposure_ms": round(exposure_ms, 2),
                "achieved_intensity": round(achieved_intensities.get(angle, 0.0), 1),
            }

        ip_data["calibration_targets"]["background_exposures"] = {
            "last_calibrated": datetime.now().isoformat(),
            "modality": modality,
            "objective": objective,
            "detector": detector,
            "angles": angles_data,
        }

        # Also ensure target_intensities has defaults if not present
        if "target_intensities" not in ip_data["calibration_targets"]:
            ip_data["calibration_targets"]["target_intensities"] = {
                "uncrossed": 245.0,
                "positive": 160.0,
                "negative": 160.0,
                "crossed": 125.0,
                "default": 180.0,
            }

        # Save updated file
        with open(imageprocessing_path, "w") as f:
            yaml.dump(ip_data, f, default_flow_style=False, sort_keys=False)

        logger.info(f"Saved background exposures to {imageprocessing_path}")
        return True

    except Exception as e:
        logger.error(f"Failed to save background exposures to YAML: {e}")
        return False


def save_simple_wb_to_yaml(
    config_path: Path,
    simple_wb_results: Dict[str, Dict[str, float]],
    base_exposures: Dict[str, float],
    modality: str = "ppm",
    objective: Optional[str] = None,
    detector: Optional[str] = None,
    logger=None,
) -> bool:
    """
    Save simple WB (Mode 2) per-angle scaled exposures to imageprocessing YAML.

    Writes the simple_wb section under the detector profile so that acquisition
    can load pre-computed ratio-preserving per-angle exposures.

    Args:
        config_path: Path to main config file (config_PPM.yml)
        simple_wb_results: Dict mapping angle names to per-angle data, e.g.:
            {'uncrossed': {'scale': 1.0, 'unified_gain': 1.0, 'r': 0.66, 'g': 0.97, 'b': 4.76}, ...}
        base_exposures: Dict with base uncrossed R:G:B values ('r', 'g', 'b' keys)
        modality: Modality name
        objective: Objective LOCI ID
        detector: Detector LOCI ID
        logger: Optional logger

    Returns:
        True if saved successfully, False otherwise
    """
    from datetime import datetime

    config_path = Path(config_path)

    config_name = config_path.stem
    if config_name.startswith("config_"):
        microscope_name = config_name[7:]
        imageprocessing_name = f"imageprocessing_{microscope_name}.yml"
    else:
        imageprocessing_name = f"imageprocessing_{config_name}.yml"

    imageprocessing_path = config_path.parent / imageprocessing_name

    if not objective or not detector:
        if logger:
            logger.warning("Cannot save simple_wb: objective or detector not specified")
        return False

    try:
        if imageprocessing_path.exists():
            with open(imageprocessing_path, "r") as f:
                ip_data = yaml.safe_load(f) or {}
        else:
            ip_data = {}

        # Navigate/create to imaging_profiles.{modality}.{objective}.{detector}
        ip_data.setdefault("imaging_profiles", {})
        ip_data["imaging_profiles"].setdefault(modality, {})
        ip_data["imaging_profiles"][modality].setdefault(objective, {})
        ip_data["imaging_profiles"][modality][objective].setdefault(detector, {})

        detector_profile = ip_data["imaging_profiles"][modality][objective][detector]

        # Build simple_wb section
        detector_profile["simple_wb"] = {
            "last_calibrated": datetime.now().isoformat(),
            "base_angle": "uncrossed",
            "base_exposures_ms": {
                "r": round(base_exposures.get("r", 0), 2),
                "g": round(base_exposures.get("g", 0), 2),
                "b": round(base_exposures.get("b", 0), 2),
            },
            "base_gains": base_exposures.get("gains", {}),
            "angles": simple_wb_results,
        }

        # NOTE: Do NOT write wb_last_modified here. This function is called both
        # during WB calibration AND during background collection. Writing it during
        # BG collection would make the timestamp newer than the backgrounds, causing
        # the Java validator to report them as stale. wb_last_modified is written
        # by update_imageprocessing_config() in calibration.py during actual WB calibration.

        with open(imageprocessing_path, "w") as f:
            yaml.dump(ip_data, f, default_flow_style=False, sort_keys=False)

        if logger:
            logger.info(
                f"Saved simple_wb to {imageprocessing_path}: " f"{len(simple_wb_results)} angles"
            )
        return True

    except Exception as e:
        if logger:
            logger.error(f"Failed to save simple_wb to YAML: {e}")
        return False


def acquire_background_with_target_intensity(
    hardware: PycromanagerHardware,
    target_intensity: float,
    tolerance: float = 2.5,
    initial_exposure_ms: float = 100.0,
    max_iterations: int = 10,
    logger=None,
    preserve_analog_gains: bool = False,
) -> Tuple[np.ndarray, float]:
    """
    Acquire background image with adaptive exposure to reach target intensity.

    Uses proportional control to iteratively adjust exposure time until the
    median image intensity is within tolerance of the target value. Median is
    used instead of mean as it is more robust to outliers and hot pixels.

    Args:
        hardware: Microscope hardware interface
        target_intensity: Target median grayscale value (0-255)
        tolerance: Acceptable deviation from target (default +/-2.5)
        initial_exposure_ms: Starting exposure time in milliseconds
        max_iterations: Maximum adjustment iterations
        logger: Logger instance for tracking convergence
        preserve_analog_gains: If True, do not reset analog R/B gains to 1.0.
            Used by camera_awb mode where AWB corrections are stored in
            Gain_AnalogRed/Blue and must be preserved for correct color balance.

    Returns:
        Tuple of (image, final_exposure_ms)
            image: Acquired image at target intensity
            final_exposure_ms: Final exposure time used

    Raises:
        RuntimeError: If image acquisition fails
    """
    # Exposure bounds to prevent extreme values
    MIN_EXPOSURE_MS = 0.0001
    MAX_EXPOSURE_MS = 5000.0

    # Ensure per-channel mode is disabled before using unified set_exposure().
    # If per-channel mode is active (from calibration or previous operations),
    # hardware.set_exposure() would be silently ignored.
    try:
        hardware.camera.disable_individual_exposure()
        hardware.camera.disable_individual_gain()
        if preserve_analog_gains:
            # Camera AWB mode: preserve AWB corrections in Gain_AnalogRed/Blue.
            # These were set by one-shot AWB calibration and must remain active
            # so backgrounds match the WB state of tissue tiles.
            if logger:
                try:
                    cur_gains = hardware.camera.get_rb_analog_gains()
                    logger.info(
                        f"Preserving AWB analog gains: "
                        f"R={cur_gains['analog_red']:.3f}, B={cur_gains['analog_blue']:.3f}"
                    )
                except Exception:
                    logger.info("Preserving analog gains (could not read current values)")
        else:
            hardware.camera.set_rb_analog_gains(analog_red=1.0, analog_blue=1.0)
    except Exception:
        pass  # Not a JAI camera or module not available

    # Set initial exposure
    current_exposure = max(MIN_EXPOSURE_MS, min(MAX_EXPOSURE_MS, initial_exposure_ms))
    hardware.set_exposure(current_exposure)

    # Verify exposure was accepted by reading it back
    try:
        readback_exp = float(hardware.get_exposure())
        if logger:
            logger.info(
                f"Starting adaptive exposure: target={target_intensity:.1f}, "
                f"tolerance={tolerance:.1f}, initial_exposure={current_exposure:.1f}ms "
                f"(camera readback: {readback_exp:.1f}ms)"
            )
            if abs(readback_exp - current_exposure) > 1.0:
                logger.error(
                    f"EXPOSURE MISMATCH: set {current_exposure:.1f}ms "
                    f"but camera reports {readback_exp:.1f}ms! "
                    f"Exposure control may not be working."
                )
    except Exception:
        if logger:
            logger.info(
                f"Starting adaptive exposure: target={target_intensity:.1f}, "
                f"tolerance={tolerance:.1f}, initial_exposure={current_exposure:.1f}ms"
            )

    last_image = None
    last_exposure = current_exposure

    # Saturation limits are derived from the first image's dtype to support
    # both 8-bit (JAI, 0-255) and 16-bit (Hamamatsu, 0-65535) cameras.
    # Initialized on first snap, then fixed for all subsequent iterations.
    channel_sat_limit = None
    overall_sat_limit = None

    # Track recent exposures so we can detect plateau-convergence (the
    # exposure has stabilised at the camera's quantization limit and no
    # further proportional adjustment will move it). Without this, a
    # 16-bit camera holding median=51200 +/-20 with tolerance=2.5 counts
    # spins all 10 iterations and silently drops to the "last image"
    # fallback even though the result is correct -- the convergence
    # check is just tighter than the camera can physically resolve.
    PLATEAU_WINDOW = 3
    PLATEAU_FRACTION = 0.005  # 0.5% relative change considered "no movement"
    recent_exposures: list = []

    for iteration in range(max_iterations):
        # Snap image (debayering auto-detected based on camera type)
        image, metadata = hardware.snap_image()

        if image is None:
            raise RuntimeError(f"Failed to acquire image at iteration {iteration}")

        # Derive saturation limits from image dtype on first iteration.
        # Also scale target_intensity if it appears to be an 8-bit value on
        # a 16-bit camera (e.g., target=200 on uint16 -> target=51200).
        if channel_sat_limit is None:
            if image.dtype == np.uint16:
                channel_sat_limit = 64000
                overall_sat_limit = 64000
                if target_intensity <= 255:
                    old_target = target_intensity
                    target_intensity = target_intensity * 256.0
                    tolerance = tolerance * 256.0
                    if logger:
                        logger.info(
                            f"  16-bit camera detected: scaling target "
                            f"{old_target:.0f} -> {target_intensity:.0f}, "
                            f"tolerance -> {tolerance:.0f}"
                        )
            else:
                channel_sat_limit = 245
                overall_sat_limit = 254
            if logger:
                logger.info(
                    f"  Image dtype: {image.dtype}, saturation limits: "
                    f"channel={channel_sat_limit}, overall={overall_sat_limit}, "
                    f"target={target_intensity:.0f}"
                )

        # Calculate median intensity across all channels (more robust than mean)
        mean_intensity = float(np.median(image))

        # Check per-channel medians for saturation (RGB image expected)
        channel_saturated = False
        max_ch_median = mean_intensity
        max_ch_name = "all"
        if image.ndim == 3 and image.shape[2] >= 3:
            ch_names = ["R", "G", "B"]
            ch_medians = [float(np.median(image[:, :, c])) for c in range(3)]
            max_ch_idx = int(np.argmax(ch_medians))
            max_ch_median = ch_medians[max_ch_idx]
            max_ch_name = ch_names[max_ch_idx]
            channel_saturated = max_ch_median >= channel_sat_limit

        # Store for potential use if we don't converge
        last_image = image
        last_exposure = current_exposure

        if logger:
            ch_info = ""
            if image.ndim == 3 and image.shape[2] >= 3:
                ch_info = (
                    f", channels=[R={ch_medians[0]:.0f}, "
                    f"G={ch_medians[1]:.0f}, B={ch_medians[2]:.0f}]"
                )
            logger.info(
                f"  Iteration {iteration + 1}/{max_iterations}: "
                f"median={mean_intensity:.1f}, exposure={current_exposure:.1f}ms"
                f"{ch_info}"
            )

        # Per-channel saturation takes priority over convergence.
        # Even if overall median is on target, a saturated channel means
        # the exposure is too high and must be reduced.
        if channel_saturated:
            if max_ch_median >= (overall_sat_limit * 0.99):
                # Fully clipped -- no info about how far over, so halve.
                # Gets from 10ms to 0.6ms in ~4 iterations.
                reduction = 0.5
            else:
                # Partially saturated -- proportional reduction
                reduction = (channel_sat_limit * 0.90) / max_ch_median
            new_exposure = max(current_exposure * reduction, MIN_EXPOSURE_MS)
            if logger:
                logger.warning(
                    f"    {max_ch_name} channel saturated "
                    f"(median={max_ch_median:.0f} >= {channel_sat_limit}), "
                    f"reducing exposure {current_exposure:.1f}ms "
                    f"-> {new_exposure:.1f}ms"
                )
            current_exposure = new_exposure
            hardware.set_exposure(current_exposure)
            continue

        # Check convergence (only when no channel is saturated).
        # Effective tolerance is floored at 0.5% of target so a client
        # passing a strict absolute tolerance (e.g. 2.5 counts) on a
        # 16-bit target (e.g. 51200) doesn't ask for tighter precision
        # than the camera's exposure quantization can deliver. Without
        # the floor, the loop spins forever near target despite already
        # being well within shot noise.
        effective_tolerance = max(tolerance, 0.005 * target_intensity)
        intensity_error = abs(mean_intensity - target_intensity)
        if intensity_error <= effective_tolerance:
            if logger:
                logger.info(
                    f"Converged! Final: median={mean_intensity:.1f}, "
                    f"exposure={current_exposure:.1f}ms, iterations={iteration + 1} "
                    f"(error={intensity_error:.1f} <= tol={effective_tolerance:.1f})"
                )
            _check_saturation(image, "background", logger or logging.getLogger(__name__))
            return image, current_exposure

        # Plateau detection: if the exposure hasn't moved meaningfully
        # for PLATEAU_WINDOW iterations, the proportional controller has
        # bottomed out at the camera's resolution. Accept the current
        # image as long as we're within ~3x of the effective tolerance
        # (i.e. genuinely close to target, not just stuck at a wrong
        # exposure). This is the typical successful-but-noisy case.
        recent_exposures.append(current_exposure)
        if len(recent_exposures) > PLATEAU_WINDOW:
            recent_exposures.pop(0)
        if len(recent_exposures) == PLATEAU_WINDOW:
            lo = min(recent_exposures)
            hi = max(recent_exposures)
            plateau = (hi - lo) <= PLATEAU_FRACTION * max(lo, MIN_EXPOSURE_MS)
            if plateau and intensity_error <= 3.0 * effective_tolerance:
                if logger:
                    logger.info(
                        f"Exposure plateaued at {current_exposure:.2f}ms over "
                        f"{PLATEAU_WINDOW} iterations (median={mean_intensity:.1f}, "
                        f"error={intensity_error:.1f} <= 3x tol={3.0 * effective_tolerance:.1f}). "
                        f"Camera quantization reached -- accepting as converged."
                    )
                _check_saturation(image, "background", logger or logging.getLogger(__name__))
                return image, current_exposure

        # Calculate proportional adjustment
        # If image is too dark, increase exposure; if too bright, decrease
        if mean_intensity >= overall_sat_limit:
            # Image is saturated - decrease exposure aggressively
            # Proportional control alone is too slow when saturated
            new_exposure = max(current_exposure * 0.5, MIN_EXPOSURE_MS)
            if logger:
                logger.warning(
                    f"    Image saturated (median={mean_intensity:.1f}), halving exposure to {new_exposure:.1f}ms"
                )
            current_exposure = new_exposure
            hardware.set_exposure(current_exposure)
        elif mean_intensity > 0:
            adjustment_ratio = target_intensity / mean_intensity
            # Clamp adjustment to prevent overshooting into channel saturation.
            # If max channel is already close to the limit, cap the increase.
            if max_ch_median > 0 and adjustment_ratio > 1.0:
                max_safe_ratio = channel_sat_limit / max_ch_median
                if adjustment_ratio > max_safe_ratio:
                    adjustment_ratio = max_safe_ratio * 0.90
                    if logger:
                        logger.info(
                            f"    Capping exposure increase to avoid "
                            f"{max_ch_name} saturation "
                            f"(capped ratio={adjustment_ratio:.2f})"
                        )
                    if adjustment_ratio <= 1.0 + PLATEAU_FRACTION:
                        # The brightest channel already sits at its safe limit, so no
                        # longer exposure is possible: this is the best image. Normal on
                        # a color camera without white balance, where one channel (red,
                        # under the PPM lamp) fills first and the overall median stays
                        # below target. Waiting it out failed every Off collection
                        # (2026-10-21, 2026-11-11: median 173 against 200, R at 221).
                        if logger:
                            logger.info(
                                f"Exposure limited by the {max_ch_name} channel "
                                f"(median {max_ch_median:.0f}, safe limit "
                                f"{channel_sat_limit}): accepting median "
                                f"{mean_intensity:.1f} at {current_exposure:.2f}ms "
                                f"(target {target_intensity:.0f} is not reachable without "
                                f"saturating it)."
                            )
                        _check_saturation(
                            image, "background", logger or logging.getLogger(__name__)
                        )
                        return image, current_exposure
            new_exposure = current_exposure * adjustment_ratio

            # Clamp to bounds
            new_exposure = max(MIN_EXPOSURE_MS, min(MAX_EXPOSURE_MS, new_exposure))

            if logger:
                logger.info(
                    f"    Adjusting exposure: {current_exposure:.1f}ms -> {new_exposure:.1f}ms "
                    f"(ratio={adjustment_ratio:.2f})"
                )

            current_exposure = new_exposure
            hardware.set_exposure(current_exposure)
        else:
            # Image is completely black, increase exposure significantly
            new_exposure = min(current_exposure * 2.0, MAX_EXPOSURE_MS)
            if logger:
                logger.warning(
                    f"    Image completely black, doubling exposure to {new_exposure:.1f}ms"
                )
            current_exposure = new_exposure
            hardware.set_exposure(current_exposure)

    # Max iterations reached. Decide between "close enough" (accept the
    # last image, plateau-style) and "genuinely failed" (raise so the
    # caller can surface this as a failed background collection rather
    # than silently saving a wrong-exposure image).
    final_median = float(np.median(last_image)) if last_image is not None else 0.0
    final_error = abs(final_median - target_intensity)
    relaxed_tolerance = max(tolerance, 0.005 * target_intensity) * 3.0
    if final_error <= relaxed_tolerance:
        if logger:
            logger.warning(
                f"Did not strictly converge after {max_iterations} iterations, "
                f"but final median={final_median:.1f} is within 3x tolerance "
                f"({final_error:.1f} <= {relaxed_tolerance:.1f}); accepting result."
            )
        _check_saturation(last_image, "background", logger or logging.getLogger(__name__))
        return last_image, last_exposure

    # Genuinely off-target -- caller must NOT pretend this succeeded.
    msg = (
        f"Adaptive exposure failed to converge after {max_iterations} iterations: "
        f"median={final_median:.1f} target={target_intensity:.1f} "
        f"error={final_error:.1f} > acceptable={relaxed_tolerance:.1f} "
        f"(final exposure={last_exposure:.2f}ms). "
        f"Reposition to a uniform background and retry, or widen the target tolerance."
    )
    if logger:
        logger.error(msg)
    raise RuntimeError(msg)


def acquire_background_with_biref_matching(
    hardware: PycromanagerHardware,
    reference_image: np.ndarray,
    tolerance: float = 5.0,
    initial_exposure_ms: float = 100.0,
    max_iterations: int = 10,
    logger=None,
) -> Tuple[np.ndarray, float, float]:
    """
    Acquire background image optimized to minimize birefringence against reference.

    Instead of matching overall intensity, this directly minimizes the
    birefringence metric (sum of absolute channel differences) against
    a reference image (typically the positive angle background).

    This ensures that when birefringence is calculated as:
        |R_pos - R_neg| + |G_pos - G_neg| + |B_pos - B_neg|
    the result is minimized for background regions.

    Args:
        hardware: Microscope hardware interface
        reference_image: Reference image to match against (e.g., +7 deg background)
        tolerance: Target mean birefringence value (default 5.0, ideal is 0)
        initial_exposure_ms: Starting exposure time in milliseconds
        max_iterations: Maximum adjustment iterations
        logger: Logger instance for tracking convergence

    Returns:
        Tuple of (image, final_exposure_ms, mean_biref)
            image: Acquired image that minimizes birefringence
            final_exposure_ms: Final exposure time used
            mean_biref: Achieved mean birefringence value

    Raises:
        RuntimeError: If image acquisition fails
    """
    MIN_EXPOSURE_MS = 0.0001
    MAX_EXPOSURE_MS = 5000.0

    # Ensure per-channel mode is disabled before using unified set_exposure()
    try:
        hardware.camera.disable_individual_exposure()
        hardware.camera.disable_individual_gain()
        hardware.camera.set_rb_analog_gains(analog_red=1.0, analog_blue=1.0)
    except Exception:
        pass  # Not a JAI camera or module not available

    current_exposure = max(MIN_EXPOSURE_MS, min(MAX_EXPOSURE_MS, initial_exposure_ms))
    hardware.set_exposure(current_exposure)

    # Convert reference to int16 for signed arithmetic
    ref_i16 = reference_image.astype(np.int16)
    ref_mean = float(np.mean(reference_image))

    if logger:
        logger.info(
            f"Starting biref-matched exposure: target_biref<={tolerance:.1f}, "
            f"ref_mean={ref_mean:.1f}, initial_exposure={current_exposure:.1f}ms"
        )

    best_biref = float("inf")
    best_image = None
    best_exposure = current_exposure

    for iteration in range(max_iterations):
        image, metadata = hardware.snap_image()

        if image is None:
            raise RuntimeError(f"Failed to acquire image at iteration {iteration}")

        img_i16 = image.astype(np.int16)

        # Calculate birefringence metric (same as ppm_angle_difference)
        # This is: |R_ref - R_img| + |G_ref - G_img| + |B_ref - B_img| per pixel
        abs_diff = np.abs(ref_i16 - img_i16)
        biref_per_pixel = np.sum(abs_diff, axis=2)
        mean_biref = float(np.mean(biref_per_pixel))

        # Calculate signed mean difference to determine adjustment direction
        img_mean = float(np.mean(image))
        signed_diff = ref_mean - img_mean

        # Track best result
        if mean_biref < best_biref:
            best_biref = mean_biref
            best_image = image.copy()
            best_exposure = current_exposure

        if logger:
            logger.info(
                f"  Iteration {iteration + 1}/{max_iterations}: "
                f"biref={mean_biref:.1f}, img_mean={img_mean:.1f}, "
                f"signed_diff={signed_diff:+.1f}, exposure={current_exposure:.1f}ms"
            )

        # Check convergence
        if mean_biref <= tolerance:
            if logger:
                logger.info(
                    f"Converged! Final biref={mean_biref:.1f}, "
                    f"exposure={current_exposure:.1f}ms, iterations={iteration + 1}"
                )
            _check_saturation(image, "biref-background", logger or logging.getLogger(__name__))
            return image, current_exposure, mean_biref

        # Check if we can improve further with exposure adjustment
        # If images have similar overall intensity but high biref, it means
        # per-channel ratios differ - exposure alone cannot fix this
        if abs(signed_diff) < 2.0 and iteration > 0:
            if logger:
                logger.warning(
                    f"    Images have similar intensity (diff={signed_diff:+.1f}) "
                    f"but biref={mean_biref:.1f}. Per-channel differences may not be "
                    f"correctable by exposure adjustment alone."
                )
            # Continue trying a few more iterations in case we can improve
            if iteration >= 3:
                break

        # Proportional adjustment based on mean intensity difference
        if img_mean >= 254.0:
            # Image saturated - decrease aggressively
            new_exposure = max(current_exposure * 0.5, MIN_EXPOSURE_MS)
            if logger:
                logger.warning(f"    Image saturated, halving exposure to {new_exposure:.1f}ms")
        elif img_mean > 0:
            # Adjust to match reference intensity
            adjustment_ratio = ref_mean / img_mean
            new_exposure = current_exposure * adjustment_ratio
            new_exposure = max(MIN_EXPOSURE_MS, min(MAX_EXPOSURE_MS, new_exposure))

            if logger:
                logger.info(
                    f"    Adjusting: {current_exposure:.1f}ms -> {new_exposure:.1f}ms "
                    f"(ratio={adjustment_ratio:.3f})"
                )
        else:
            # Image completely black
            new_exposure = min(current_exposure * 2.0, MAX_EXPOSURE_MS)
            if logger:
                logger.warning(f"    Image black, doubling exposure to {new_exposure:.1f}ms")

        current_exposure = new_exposure
        hardware.set_exposure(current_exposure)

    # Return best result found
    if logger:
        logger.info(
            f"Max iterations reached. Using best result: "
            f"biref={best_biref:.1f}, exposure={best_exposure:.1f}ms"
        )
    _check_saturation(best_image, "biref-background", logger or logging.getLogger(__name__))

    return best_image, best_exposure, best_biref


def acquire_background_with_per_channel_adaptive(
    hardware: PycromanagerHardware,
    initial_exposures: Dict[str, float],
    target_intensity: float = 200.0,
    tolerance: float = 2.5,
    max_iterations: int = 10,
    logger=None,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Acquire background image using per-channel exposure mode with adaptive scaling.

    Unlike acquire_background_with_target_intensity which uses a single exposure,
    this function maintains per-channel exposure ratios (for white balance) while
    scaling all channels proportionally to reach the target intensity.

    Args:
        hardware: Microscope hardware interface
        initial_exposures: Dict with 'r', 'g', 'b' exposure values in ms
                          e.g., {'r': 45.0, 'g': 50.0, 'b': 55.0}
        target_intensity: Target median grayscale value (0-255)
        tolerance: Acceptable deviation from target (default +/-2.5)
        max_iterations: Maximum adjustment iterations
        logger: Logger instance for tracking convergence

    Returns:
        Tuple of (image, final_exposures)
            image: Acquired image at target intensity
            final_exposures: Dict with final per-channel exposures {'r': x, 'g': y, 'b': z}

    Raises:
        RuntimeError: If image acquisition fails
    """
    if not hardware.camera.supports_per_channel_exposure():
        if logger:
            logger.warning(
                "Camera does not support per-channel exposure - falling back to single exposure"
            )
        # Fall back to regular adaptive exposure
        image, final_exp = acquire_background_with_target_intensity(
            hardware=hardware,
            target_intensity=target_intensity,
            tolerance=tolerance,
            initial_exposure_ms=initial_exposures.get("g", 100.0),
            max_iterations=max_iterations,
            logger=logger,
        )
        return image, {"r": final_exp, "g": final_exp, "b": final_exp}

    # Exposure bounds
    MIN_EXPOSURE_MS = 0.01
    MAX_EXPOSURE_MS = 5000.0

    # Get initial per-channel exposures
    exp_r = max(MIN_EXPOSURE_MS, initial_exposures.get("r", 50.0))
    exp_g = max(MIN_EXPOSURE_MS, initial_exposures.get("g", 50.0))
    exp_b = max(MIN_EXPOSURE_MS, initial_exposures.get("b", 50.0))

    # Calculate ratios relative to green (reference channel)
    ratio_r = exp_r / exp_g
    ratio_b = exp_b / exp_g

    if logger:
        logger.info(
            f"Starting per-channel adaptive exposure: target={target_intensity:.1f}, "
            f"initial R={exp_r:.1f}ms, G={exp_g:.1f}ms, B={exp_b:.1f}ms"
        )
        logger.info(f"  Channel ratios (R:G:B) = {ratio_r:.3f}:1.000:{ratio_b:.3f}")

    # Apply initial per-channel exposures
    hardware.camera.set_channel_exposures(red=exp_r, green=exp_g, blue=exp_b, auto_enable=True)

    last_image = None
    last_exposures = {"r": exp_r, "g": exp_g, "b": exp_b}

    for iteration in range(max_iterations):
        # Snap image
        image, metadata = hardware.snap_image()

        if image is None:
            raise RuntimeError(f"Failed to acquire image at iteration {iteration}")

        # Calculate median intensity
        median_intensity = float(np.median(image))

        last_image = image
        last_exposures = {"r": exp_r, "g": exp_g, "b": exp_b}

        if logger:
            logger.info(
                f"  Iteration {iteration + 1}/{max_iterations}: "
                f"median={median_intensity:.1f}, G_exp={exp_g:.1f}ms"
            )

        # Check convergence
        if abs(median_intensity - target_intensity) <= tolerance:
            if logger:
                logger.info(
                    f"Converged! Final: median={median_intensity:.1f}, "
                    f"R={exp_r:.1f}ms, G={exp_g:.1f}ms, B={exp_b:.1f}ms"
                )
            return image, {"r": exp_r, "g": exp_g, "b": exp_b}

        # Calculate scale factor
        if median_intensity >= 254.0:
            # Saturated - reduce aggressively
            scale = 0.5
            if logger:
                logger.warning("    Image saturated, halving exposures")
        elif median_intensity > 0:
            scale = target_intensity / median_intensity
        else:
            # Black image - increase
            scale = 2.0
            if logger:
                logger.warning("    Image black, doubling exposures")

        # Scale all channel exposures proportionally (maintaining ratios)
        exp_g = max(MIN_EXPOSURE_MS, min(MAX_EXPOSURE_MS, exp_g * scale))
        exp_r = max(MIN_EXPOSURE_MS, min(MAX_EXPOSURE_MS, exp_g * ratio_r))
        exp_b = max(MIN_EXPOSURE_MS, min(MAX_EXPOSURE_MS, exp_g * ratio_b))

        if logger:
            logger.info(f"    Scaled exposures: R={exp_r:.1f}ms, G={exp_g:.1f}ms, B={exp_b:.1f}ms")

        # Apply scaled per-channel exposures
        hardware.camera.set_channel_exposures(red=exp_r, green=exp_g, blue=exp_b, auto_enable=True)

    # Max iterations reached
    if logger:
        logger.warning(
            f"Did not converge after {max_iterations} iterations. "
            f"Using last image: median={float(np.median(last_image)):.1f}"
        )

    return last_image, last_exposures


def _resolve_background_profile_key(
    modality: str,
    objective: str,
    hardware: PycromanagerHardware,
    logger,
) -> "str | None":
    """Resolve a background-collection modality + objective pair to a full
    acquisition_profiles key, for the camera Micro-Manager has active.

    Java sends --modality as the bare modality name ("Brightfield") and
    --objective as the full objective id ("0.5NA_AIR_10x" on OWS3, or
    "LOCI_OBJECTIVE_OLYMPUS_10X_POL_001" on PPM). The rule is
    ``microscope_control.config.resolve_profile_key``: only the active camera's
    profiles (and those naming no camera) are candidates; among them the first whose
    ``modality`` (ignoring case) and ``objective`` fields match, else the name rules
    (a key equal to the modality, the longest ``<modality>_<suffix>`` whose suffix is
    in the objective id, a case-insensitive prefix fallback). QPSC's
    MicroscopeConfigManager.resolveProfileKey applies the same rule; the two must stay
    identical so the --profile key Java sends and the one derived here agree.

    Returns the matched profile key, or None if no match is found (in
    which case the caller falls back to using the bare modality and lets
    apply_profile_illumination log its own "profile not found" warning).
    """
    from microscope_control.config import resolve_profile_key

    if not modality:
        return None
    try:
        profiles = hardware.settings.get("acquisition_profiles", {}) or {}
    except Exception:
        return None
    if not profiles:
        return None
    detector = getattr(hardware, "_active_detector_id", None)
    matched = resolve_profile_key(profiles, modality, objective, detector)
    if matched is not None:
        logger.info(
            "Resolved background profile: modality='%s' objective='%s' detector=%s -> '%s'",
            modality,
            objective,
            detector,
            matched,
        )
        return matched

    logger.warning(
        "Could not resolve background profile for modality='%s' objective='%s' "
        "detector=%s. Available profiles: %s",
        modality,
        objective,
        detector,
        sorted(profiles.keys()),
    )
    return None


def _channel_intensity_value(ch_entry):
    """Resolve a channel's illumination intensity from its intensity_property
    pointer ({device, property}) by looking up the matching device_properties
    entry. Returns the float value, or None if no intensity knob is declared."""
    ip = ch_entry.get("intensity_property")
    if not isinstance(ip, dict):
        return None
    dev = ip.get("device")
    prop = ip.get("property")
    if not (dev and prop):
        return None
    for p in ch_entry.get("device_properties") or []:
        if isinstance(p, dict) and p.get("device") == dev and p.get("property") == prop:
            try:
                return float(p.get("value"))
            except (TypeError, ValueError):
                return None
    return None


#: Largest (max - min) / mean of the LC-PolScope swing states' background means
#: (above the black level) that still looks like a clear field. Calibrated states
#: on glass agree to well under 1%; a specimen spreads them by tens of percent.
LC_BACKGROUND_MAX_SWING_SPREAD = 0.10

#: Block size, in pixels, for the swing states' field map (see _swing_field_variation).
LC_BACKGROUND_FIELD_BLOCK = 64

#: Above this, the swing states' balance changes enough across the field to mean something
#: is in it, calibrated or not. The demo microscope reads 0.13 on clear glass and 2.0 on
#: tissue; no rig value has been measured yet.
LC_BACKGROUND_MAX_FIELD_VARIATION = 0.25


def _block_means(arr, block=LC_BACKGROUND_FIELD_BLOCK):
    """Mean of each ``block`` x ``block`` square of a 2-D image (edges that do not fill one dropped)."""
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim > 2:
        a = a.mean(axis=-1)
    h = (a.shape[0] // block) * block
    w = (a.shape[1] // block) * block
    if h == 0 or w == 0:
        return a.reshape(1, 1, -1).mean(axis=-1)
    return a[:h, :w].reshape(h // block, block, w // block, block).mean(axis=(1, 3))


def _swing_field_variation(block_maps, black=0.0):
    """How much the swing states' balance changes across the field, as a fraction.

    For each swing state, its share of the swing states' mean is mapped block by block;
    the result is the largest (p95 - p5) / median of those maps. A uniform imbalance
    (states not calibrated for this light path) leaves every map flat, so this stays
    small however far apart the means are. Specimen or debris changes the balance
    where it sits, so this grows with it. None with fewer than two swing states.
    """
    maps = [np.maximum(np.asarray(m, dtype=np.float64) - black, 1e-9) for m in block_maps]
    if len(maps) < 2:
        return None
    mean_map = np.mean(maps, axis=0)
    worst = 0.0
    for m in maps:
        share = m / mean_map
        med = float(np.median(share))
        if med > 0:
            p5, p95 = np.percentile(share, [5, 95])
            worst = max(worst, float((p95 - p5) / med))
    return round(worst, 4)


def _swing_spread_message(spread, means, calibrated, field_variation):
    """The warning for a background whose swing states disagree, naming the likely cause."""
    field = (
        ""
        if field_variation is None
        else " Their balance varies by %.1f%% across the field." % (field_variation * 100)
    )
    patchy = field_variation is not None and field_variation > LC_BACKGROUND_MAX_FIELD_VARIATION
    if not calibrated and not patchy:
        return (
            "LC-PolScope background: the swing states differ by %.0f%% (means %s).%s No QPSC "
            "LC calibration is applied, so the states are not balanced for this light path and "
            "a spread like this is expected; the background correction removes a uniform one. "
            "Calibrate Liquid Crystals + Apply, then collect the background again."
            % (spread * 100, means, field)
        )
    return (
        "LC-PolScope background: the swing states differ by %.0f%% (means %s).%s On a clear "
        "field their balance is the same everywhere, and after a calibration they agree to a few "
        "percent, so this was probably taken on specimen or debris. Move to an empty area and "
        "collect it again." % (spread * 100, means, field)
    )


def _stage_position_record(hardware, logger):
    """Stage X/Y/Z (um) where a background is collected, or None if it cannot be read."""
    try:
        pos = hardware.get_current_position()
        return {
            "x_um": round(float(pos.x), 2),
            "y_um": round(float(pos.y), 2),
            "z_um": round(float(pos.z), 2),
        }
    except Exception as e:  # a background must not fail because the stage read did
        logger.warning("Background collection: could not read the stage position (%s)", e)
        return None


def _collect_channel_backgrounds(
    channels,
    output_folder_path,
    modality,
    profile_key,
    hardware,
    settings,
    update_progress,
    logger,
    applied_lamp_intensity,
    lamp_device_label,
):
    """Collect one background image per channel for a fluorescence profile.

    For each channel id the channel's hardware state is applied via the same
    apply_channel_hardware_state() path APPLYCH uses, the channel's profile
    exposure is set (no adaptive exposure -- the profile exposure is the
    intended acquisition exposure), an image is snapped and saved as
    <channelId>.tif. The caller (Java) has already applied the unused-channel
    rule, so every channel in `channels` is collected.

    Returns the same dict shape as simple_background_collection, with
    per-channel exposures/intensities populated instead of final_exposures.
    """
    output_path = Path(output_folder_path)
    output_path.mkdir(parents=True, exist_ok=True)

    profiles = (settings or {}).get("acquisition_profiles", {}) or {}
    # A two-camera config keeps one profile set per camera: use the active camera's
    # profile for the same modality and objective when the key names the other one.
    from microscope_control.config import sibling_for_detector

    active = getattr(hardware, "_active_detector_id", None)
    own_key = sibling_for_detector(profiles, profile_key, active)
    if own_key != profile_key:
        logger.info(
            "Background collection: profile '%s' is for the other camera; using '%s' (%s)",
            profile_key,
            own_key,
            active,
        )
        profile_key = own_key
    profile_cfg = profiles.get(profile_key) or {}
    modality_name = profile_cfg.get("modality") or modality
    modalities = (settings or {}).get("modalities", {}) or {}
    modality_cfg = modalities.get(modality_name) or {}
    library = modality_cfg.get("channels", []) or []
    overrides = profile_cfg.get("channel_overrides") or {}

    # The profile's camera. Collection does not run the profile's mode setup (it
    # must not move the stage or re-light the field), so on a scope with one
    # camera per modality the active camera can still be the last profile's.
    detector = profile_cfg.get("detector")
    if (
        detector
        and active is not None
        and detector != active
        and hasattr(hardware, "set_active_camera")
    ):
        try:
            hardware.set_active_camera(detector)
            logger.info("Background collection: switched to %s's camera %s", profile_key, detector)
        except Exception as exc:
            logger.warning(
                "Background collection: could not switch to camera %s: %s", detector, exc
            )

    channel_exposures = {}
    channel_intensities = {}
    total = len(channels)

    # LC-PolScope: the five states are a Stokes-space background, so they are
    # averaged (single-frame noise would be copied into every tile), taken
    # through a camera that is linear and not adjusting itself, and recorded
    # against the LC calibration they belong to.
    from microscope_command_server.modality.lcpolscope import LCPOLSCOPE_CONFIG

    is_lcps = get_modality_config(modality_name) is LCPOLSCOPE_CONFIG
    recon = (modality_cfg.get("reconstruction") or {}) if is_lcps else {}
    frames = 1
    lcps_state_stats: Dict[str, Any] = {}
    lcps_block_maps: Dict[str, Any] = {}
    camera_summary: Dict[str, Any] = {}
    lcps_camera_logged = False
    full_scale = None
    adapter_wavelength_nm = None
    if is_lcps:
        from microscope_command_server.calibration.camera_checks import (
            camera_setting_problems,
            camera_snapshot,
            describe_camera,
        )
        from microscope_command_server.modality.lcpolscope import DEFAULT_BACKGROUND_FRAMES

        try:
            frames = max(1, int(recon.get("background_frames", DEFAULT_BACKGROUND_FRAMES)))
        except (TypeError, ValueError):
            frames = DEFAULT_BACKGROUND_FRAMES
        camera_summary, camera_properties = camera_snapshot(hardware)
        bits = camera_summary.get("significant_bits", camera_summary.get("bit_depth"))
        full_scale = float(2**bits - 1) if isinstance(bits, int) and bits > 0 else None
        fatal, advisory = camera_setting_problems(camera_properties, bits)
        if fatal:
            raise RuntimeError(
                "LC-PolScope background refused: "
                + " ".join(fatal)
                + f" Camera: {describe_camera(camera_summary)}."
            )
        for message in advisory:
            logger.warning("LC-PolScope background camera: %s", message)

    for idx, channel_id in enumerate(channels):
        # Resolve the channel entry from the modality library and merge the
        # profile's channel_overrides (same logic as the APPLYCH handler).
        ch_entry = None
        for entry in library:
            if isinstance(entry, dict) and entry.get("id") == channel_id:
                ch_entry = dict(entry)
                break
        if ch_entry is None:
            logger.warning(
                "Channel background: channel '%s' not in modality library; skipping",
                channel_id,
            )
            continue
        if isinstance(overrides.get(channel_id), dict):
            for k, v in overrides[channel_id].items():
                if k == "device_properties" and isinstance(v, list):
                    base = list(ch_entry.get("device_properties") or [])
                    base.extend(v)
                    ch_entry["device_properties"] = base
                else:
                    ch_entry[k] = v

        exposure_ms = ch_entry.get("exposure_ms")
        if (
            isinstance(exposure_ms, bool)
            or not isinstance(exposure_ms, (int, float))
            or exposure_ms <= 0
        ):
            logger.error(
                "Channel background: channel '%s' has no exposure_ms (got %r) in modality '%s' "
                "or profile '%s'; no background collected for it. Set its exposure_ms and "
                "collect again.",
                channel_id,
                exposure_ms,
                modality_name,
                profile_key,
            )
            continue

        try:
            apply_channel_hardware_state(hardware, ch_entry, logger)
        except Exception as e:
            logger.error("Channel background: failed to apply state for '%s': %s", channel_id, e)
            continue

        try:
            hardware.set_exposure(float(exposure_ms))
        except Exception as e:
            logger.warning("Channel background: exposure write failed for '%s': %s", channel_id, e)
        # A background saved at another exposure than the one recorded with it is refused.
        confirm_exposure(hardware, float(exposure_ms), f"the background of channel {channel_id}")
        if is_lcps and not lcps_camera_logged:
            # The snapshot above predates this exposure; record the one the states are taken at.
            lcps_camera_logged = True
            try:
                camera_summary["exposure_ms"] = float(hardware.get_exposure())
            except Exception as e:
                logger.debug("Could not read the exposure for the background record: %s", e)
            logger.info(
                "LC-PolScope background: %d frames per state, camera %s",
                frames,
                describe_camera(camera_summary),
            )

        try:
            if frames > 1:
                total_frame = None
                for _ in range(frames):
                    frame, _ = hardware.snap_image()
                    frame = np.asarray(frame, dtype=np.float64)
                    total_frame = frame if total_frame is None else total_frame + frame
                image = (total_frame / frames).astype(np.float32)
            else:
                image, _ = hardware.snap_image()
        except Exception as e:
            logger.error("Channel background: snap failed for '%s': %s", channel_id, e)
            continue

        if is_lcps:
            if adapter_wavelength_nm is None:
                try:
                    adapter_wavelength_nm = float(
                        hardware.core.get_property("MeadowlarkLC", "Wavelength")
                    )
                except Exception as exc:
                    logger.debug("Could not read the LC adapter wavelength: %s", exc)
            arr = np.asarray(image, dtype=np.float64)
            saturated = float(np.mean(arr >= full_scale)) if full_scale is not None else None
            lcps_block_maps[channel_id] = _block_means(arr)
            lcps_state_stats[channel_id] = {
                "mean": round(float(arr.mean()), 3),
                "max": float(arr.max()),
                "saturated_fraction": saturated,
            }
            if saturated is not None and saturated > 0.001:
                logger.warning(
                    "LC-PolScope background %s: %.2f%% of pixels at the top of the camera's "
                    "range. A clipped background corrects every tile wrongly; lower the exposure "
                    "and collect again.",
                    channel_id,
                    saturated * 100,
                )

        background_path = output_path / f"{channel_id}.tif"
        ome_tiff_writer(
            filename=str(background_path),
            pixel_size_um=hardware.get_pixel_size_um(),
            data=image,
        )
        logger.info(
            "Saved channel background '%s' (exposure=%.2fms) -> %s",
            channel_id,
            float(exposure_ms),
            background_path,
        )

        channel_exposures[channel_id] = float(exposure_ms)
        ch_intensity = _channel_intensity_value(ch_entry)
        if ch_intensity is not None:
            channel_intensities[channel_id] = ch_intensity
        update_progress(idx + 1, total)

    if is_lcps:
        import json
        import time as _time

        from microscope_command_server.modality.lcpolscope import (
            BACKGROUND_PROVENANCE_FILE,
            EXTINCTION_CHANNEL_ID,
        )

        # A calibration matches the swing states' intensities on a clear field, so on
        # one their background means agree to a few percent. A specimen in the field
        # breaks that (one demo background taken on tissue spread 782..1285 counts) and
        # turns every corrected tile into nonsense, with nothing else to show for it.
        swing_spread = None
        black = float(recon.get("black_level") or 0.0)
        swing_means = [
            v["mean"] - black for k, v in lcps_state_stats.items() if k != EXTINCTION_CHANNEL_ID
        ]
        field_variation = _swing_field_variation(
            [m for k, m in lcps_block_maps.items() if k != EXTINCTION_CHANNEL_ID], black
        )
        if len(swing_means) >= 2 and np.mean(swing_means) > 0:
            swing_spread = round(
                float((max(swing_means) - min(swing_means)) / np.mean(swing_means)), 4
            )
            logger.info(
                "LC-PolScope background: swing states differ by %.1f%%; their balance varies by "
                "%s across the field",
                swing_spread * 100,
                "?" if field_variation is None else "%.1f%%" % (field_variation * 100),
            )
            if swing_spread > LC_BACKGROUND_MAX_SWING_SPREAD:
                logger.warning(
                    _swing_spread_message(
                        swing_spread,
                        {k: v["mean"] for k, v in lcps_state_stats.items()},
                        bool(recon.get("lc_calibrated_at")),
                        field_variation,
                    )
                )

        provenance = {
            "modality": modality_name,
            "profile": profile_key,
            "collected_at": _time.strftime("%Y-%m-%dT%H:%M:%S"),
            "frames": frames,
            "states": list(channel_exposures),
            "exposure_ms": channel_exposures,
            "state_stats": lcps_state_stats,
            "swing_state_spread": swing_spread,
            "swing_field_variation": field_variation,
            "lc_calibrated_at": recon.get("lc_calibrated_at"),
            "lc_calibration_file": recon.get("lc_calibration_file"),
            "lc_extinction_ratio": recon.get("lc_extinction_ratio"),
            "wavelength_nm": recon.get("wavelength_nm"),
            "lc_adapter_wavelength_nm": adapter_wavelength_nm,
            "black_level": recon.get("black_level"),
            "camera": camera_summary,
        }
        (output_path / BACKGROUND_PROVENANCE_FILE).write_text(json.dumps(provenance, indent=1))
        logger.info(
            "LC-PolScope background provenance written: calibration %s, %d frames, means %s",
            provenance["lc_calibrated_at"],
            frames,
            {k: v["mean"] for k, v in lcps_state_stats.items()},
        )
        if not recon.get("lc_calibrated_at"):
            logger.warning(
                "LC-PolScope background collected with no QPSC LC calibration applied; it will "
                "be refused once one is. Calibrate and Apply first, then collect the background."
            )

    logger.info(
        "=== PER-CHANNEL BACKGROUND COLLECTION COMPLETE: %d/%d channels ===",
        len(channel_exposures),
        total,
    )
    return {
        "final_exposures": {},
        "channel_exposures": channel_exposures,
        "channel_intensities": channel_intensities,
        "applied_lamp_intensity": applied_lamp_intensity,
        "lamp_device_label": lamp_device_label,
        "resolved_profile": profile_key,
    }


def _leave_camera_after_background(
    hardware, wb_mode, calibration, last_angle, is_jai_camera, logger
):
    """Leave the camera on a defined setting after a background collection.

    Per-angle: the calibration of the angle the stage ends on, so Live shows a balanced image.
    Simple: the last angle's settings, already applied by the loop. Camera AWB: unified mode,
    keeping the AWB analog gains. When the per-angle calibration cannot be applied, the old
    neutral state (unified exposure and gain, analog gains 1.0).

    Args:
        hardware: the microscope hardware
        wb_mode: "per_angle", "simple", "camera_awb" or "off"
        calibration: the per-angle calibration loaded for the run, or None
        last_angle: the rotation angle the stage was left at
        is_jai_camera: whether the camera has per-channel exposure
        logger: where to log
    """
    if not is_jai_camera or wb_mode == "off":
        return
    if wb_mode == "simple":
        logger.info(
            "Simple WB: camera left on the last angle's settings after background collection"
        )
        return
    if wb_mode == "per_angle" and calibration:
        try:
            applied, _ = apply_jai_calibration_for_angle(
                hardware, calibration, last_angle, per_angle=True, logger=logger
            )
        except Exception as e:
            logger.warning(f"Could not re-apply the {last_angle} deg calibration: {e}")
            applied = False
        if applied:
            logger.info(
                f"Camera left on the {last_angle} deg white balance calibration after background collection"
            )
            return
    try:
        hardware.camera.disable_individual_exposure()
        hardware.camera.disable_individual_gain()
        if wb_mode == "camera_awb":
            logger.info("Camera AWB: preserving analog gain corrections through cleanup")
        else:
            hardware.camera.set_rb_analog_gains(analog_red=1.0, analog_blue=1.0)
        hardware.camera.set_unified_gain(1.0)
        logger.info("Camera set to unified exposure and gain after background collection")
    except Exception as e:
        logger.warning(f"Could not reset the camera after background collection: {e}")


def simple_background_collection(
    yaml_file_path: str,
    output_folder_path: str,
    modality: str,
    angles_str: str,
    exposures_str: str,
    hardware: PycromanagerHardware,
    config_manager,
    logger,
    update_progress: Callable[[int, int], None],
    use_per_angle_wb: bool = False,
    wb_mode: str = None,
    objective: str = None,
    detector: str = None,
    target_intensity_override: float = None,
    profile: str = None,
    channels=None,
    wb_folder=None,
):
    """
    Simplified background collection for BackgroundCollectionWorkflow.

    ``wb_folder``: the background profile's folder whose ``white_balance.yml`` to apply
    before collecting (normally the output folder itself); None uses the scope-wide
    calibration.

    Acquires background images at current position using adaptive exposure
    to reach target intensities. Saves directly to correct folder structure
    for flat field correction.

    Args:
        yaml_file_path: Path to microscope configuration YAML
        output_folder_path: Base folder for backgrounds
        modality: Modality identifier (e.g., "ppm")
        angles_str: String of angles like "(0,90,5,-5)"
        exposures_str: String of initial exposure times like "(1.5,100,50,50)".
                      These are used as starting points for adaptive exposure.
        hardware: Microscope hardware interface
        config_manager: Configuration manager
        logger: Logger instance
        update_progress: Progress callback function
        use_per_angle_wb: Whether to apply per-angle white balance calibration
                         before acquiring each background image (legacy param)
        wb_mode: White balance mode string: "camera_awb", "simple", "per_angle", "off".
                 If None, derived from use_per_angle_wb for backward compatibility.
        objective: Objective ID for calibration lookup (e.g., "LOCI_OBJECTIVE_OLYMPUS_20X_POL_001").
                  Required for WB calibration data to be loaded from imageprocessing YAML.
        detector: Detector ID for calibration lookup (e.g., "LOCI_DETECTOR_JAI_001").
                 Required for WB calibration data to be loaded from imageprocessing YAML.

    Args (additional):
        profile: Acquisition profile key whose illumination_intensity is applied.
                 If None, the profile is resolved from modality + objective.
        channels: Optional list of channel ids for per-channel (fluorescence)
                  background collection. Reserved for the channel path.

    Returns:
        dict: {
            "final_exposures": Dict[float, float] angle -> exposure ms,
            "applied_lamp_intensity": float or None (value apply_profile_illumination returned),
            "lamp_device_label": str or None (illumination device label),
            "resolved_profile": str or None (acquisition profile key used),
        }
    """
    # Resolve wb_mode: require explicit choice, never silently pick a mode.
    # A per-channel collection (fluorescence, LC-PolScope) has no white balance
    # and the client sends none; it returns from the channel branch below
    # before any WB code runs, so it must not be refused here.
    if wb_mode is None and channels:
        wb_mode = "off"
    if wb_mode is None:
        if use_per_angle_wb:
            wb_mode = "per_angle"
        else:
            raise ValueError(
                "No wb_mode specified for background collection. "
                "White balance mode must be explicitly chosen by the user: "
                "camera_awb, simple, or per_angle. "
                "Update the client to always send --wb-mode."
            )
    # Keep use_per_angle_wb in sync for downstream code
    use_per_angle_wb = wb_mode == "per_angle"
    logger.info(f"Background collection wb_mode: {wb_mode}")
    logger.info("=== SIMPLE BACKGROUND COLLECTION STARTED ===")
    bg_stage = _stage_position_record(hardware, logger)
    if bg_stage is not None:
        logger.info(
            "Background collection stage position: X=%.2f Y=%.2f Z=%.2f um",
            bg_stage["x_um"],
            bg_stage["y_um"],
            bg_stage["z_um"],
        )

    # Lamp metadata captured so the caller can record it in background_settings.yml
    # and the Java side can later validate acquisition-vs-collection consistency.
    applied_lamp_intensity = None
    lamp_device_label = None
    resolved_profile = None

    try:
        # Stop live mode if running - JAI camera properties cannot be changed during live streaming
        # This is the same pattern used in calibration.py
        try:
            hardware.camera.stop_if_streaming()
            logger.info("Ensured camera not streaming before background collection")
        except Exception as e:
            logger.warning(f"Could not stop live/sequence mode: {e}")

        # Align lamp intensity with the acquisition profile before collecting
        # backgrounds. Without this, background collection uses whatever lamp
        # level the user left in the hardware (e.g. from the Live Viewer
        # Camera tab), while the subsequent tiled acquisition calls
        # apply_mode_setup() and overwrites the lamp with the profile's
        # illumination_intensity -- producing flat-fields that silently
        # correct for the wrong illumination pattern.
        #
        # This only touches lamp intensity -- it does NOT move stages,
        # switch detectors, or apply MM presets, so the user's manually
        # positioned blank area is preserved.
        # The Java client sends --modality as the bare modality name (e.g.
        # "Brightfield"), but acquisition_profiles in the YAML are keyed by
        # the enhanced form <modality>_<objective-suffix> (e.g. "Brightfield_10x").
        # Calling apply_profile_illumination("Brightfield") would fail the
        # lookup and silently leave whatever lamp level the Live Viewer last
        # used, producing flat-fields against the wrong intensity. Resolve
        # the full profile key here using both modality and objective.
        # Prefer the profile key the client resolved (Java mirror of
        # _resolve_background_profile_key); fall back to server-side resolution.
        resolved_profile = profile or _resolve_background_profile_key(
            modality, objective, hardware, logger
        )
        profile_to_apply = resolved_profile or modality
        try:
            applied_lamp_intensity = hardware.apply_profile_illumination(profile_to_apply)
            illum = getattr(hardware, "_illumination", None)
            if illum is not None:
                lamp_device_label = getattr(illum, "_label", None) or getattr(
                    illum, "_device", None
                )
            if applied_lamp_intensity is not None:
                logger.info(
                    f"Background collection aligned to profile '{profile_to_apply}' "
                    f"illumination intensity: {applied_lamp_intensity}"
                )
            else:
                logger.info(
                    f"Background collection: no profile illumination applied for '{profile_to_apply}' "
                    "(profile missing, no illumination_intensity, or no active illumination device)"
                )
        except Exception as e:
            logger.warning(f"Could not apply profile illumination for background collection: {e}")

        # Parse angles and exposures from client
        # Use client's exposures as initial values for adaptive exposure
        angles, exposures = parse_angles_exposures(angles_str, exposures_str)

        # Brightfield and other single-angle modalities send empty angles [].
        # Treat this as a single background at angle 0 (no rotation).
        # Track whether this was a non-rotation collection so we can save the
        # output file as background.tif instead of 0.0.tif -- the 0.0 is a
        # placeholder, not a real polarization angle, and saving it as a
        # numeric filename is confusing for monochrome / brightfield users.
        is_non_rotation_background = not angles
        if is_non_rotation_background:
            # Sentinel angle 0.0 keeps the per-iteration loop simple, but
            # we never use the value or write it into the log -- this is
            # a single-image collection on a non-rotation modality.
            angles = [0.0]
            exposures = [exposures[0] if exposures else 50.0]
            logger.info("Collecting single background image using adaptive exposure")
            logger.info(f"Initial exposure from client: {exposures[0]:.2f}ms")
        else:
            logger.info(f"Collecting backgrounds for angles: {angles} using adaptive exposure")
            logger.info(f"Initial exposures from client: {exposures}")

        # Load microscope configuration
        if not Path(yaml_file_path).exists():
            raise FileNotFoundError(f"YAML file {yaml_file_path} does not exist")

        # Load main configuration file
        settings = config_manager.load_config_file(yaml_file_path)

        # Load and merge LOCI resources (derive path from config file, not package)
        loci_rsc_file = str(Path(yaml_file_path).parent / "resources" / "resources_LOCI.yml")
        try:
            loci_resources = config_manager.load_config_file(loci_rsc_file)
            settings.update(loci_resources)
            logger.info("Loaded and merged LOCI resources for background collection")
        except FileNotFoundError:
            logger.warning(
                f"LOCI resources file not found at {loci_rsc_file}, continuing without device mappings"
            )

        hardware.settings = settings

        # Re-initialize microscope-specific methods with updated settings
        # This is critical for PPM rotation to work correctly
        if hasattr(hardware, "_initialize_microscope_methods"):
            hardware._initialize_microscope_methods()
            logger.info("Re-initialized hardware methods with updated settings")

        # Per-channel (fluorescence) background collection: when the client
        # sends --channels, collect one background per channel and return.
        # This bypasses the angle-based machinery below entirely.
        if channels:
            logger.info(
                "Per-channel background collection requested for %d channel(s): %s",
                len(channels),
                channels,
            )
            return _collect_channel_backgrounds(
                channels=channels,
                output_folder_path=output_folder_path,
                modality=modality,
                profile_key=resolved_profile or modality,
                hardware=hardware,
                settings=settings,
                update_progress=update_progress,
                logger=logger,
                applied_lamp_intensity=applied_lamp_intensity,
                lamp_device_label=lamp_device_label,
            )

        # Auto-detect JAI camera and load calibration automatically
        # For JAI cameras, per-channel white balance is REQUIRED for correct flat-field correction
        # because JAI uses different per-channel exposures for each angle during acquisition.
        # If backgrounds are captured without matching these exposures, flat-field correction
        # will over/under-correct the images.
        jai_calibration = None
        is_jai_camera = False
        try:
            camera_name = hardware.get_camera_name()
            is_jai_camera = hardware.camera.supports_per_channel_exposure()
            logger.info(f"Camera detected: {camera_name} (per_channel={is_jai_camera})")
        except Exception as e:
            logger.debug(f"Could not detect camera type: {e}")

        # Use target intensity override from Java UI if provided (non-RGB cameras only)
        if target_intensity_override is not None and target_intensity_override > 0:
            logger.info(
                "Using target intensity override from client: %.0f",
                target_intensity_override,
            )

        # Load calibration based on wb_mode
        # All modes except "off" need Mode 3 calibration data for reference
        should_load_calibration = wb_mode != "off" and (
            is_jai_camera or use_per_angle_wb or wb_mode in ("camera_awb", "simple")
        )

        # Resolve objective/detector for calibration lookup.
        # Prefer explicitly passed values (from BGACQUIRE --objective/--detector flags),
        # fall back to settings from config YAML (which may be null).
        if not objective:
            objective = settings.get("objective_in_use") or settings.get("objective")
        if not detector:
            detector = settings.get("detector_in_use") or settings.get("detector")

        if should_load_calibration:
            # Get objective and detector from settings or parse from output path
            # Output path structure: {base}/{detector}/{modality}/{magnification}
            # e.g., D:\data\background_tiles\LOCI_DETECTOR_JAI_001\ppm\20x

            # If not in settings, try to extract from output path
            if not detector or not objective:
                path_parts = Path(output_folder_path).parts
                # Look for detector pattern (LOCI_DETECTOR_*)
                for i, part in enumerate(path_parts):
                    if part.startswith("LOCI_DETECTOR_"):
                        detector = part
                        # Magnification is typically 2 parts after detector (detector/modality/mag)
                        if i + 2 < len(path_parts):
                            magnification = path_parts[i + 2]  # e.g., "20x"
                            # Find matching objective in imaging_profiles
                            try:
                                with open(
                                    Path(yaml_file_path).parent
                                    / f"imageprocessing_{Path(yaml_file_path).stem.replace('config_', '')}.yml",
                                    "r",
                                ) as f:
                                    ip_data = yaml.safe_load(f) or {}
                                modality_profiles = ip_data.get("imaging_profiles", {}).get(
                                    modality, {}
                                )
                                for obj_name in modality_profiles.keys():
                                    # Match magnification in objective name (e.g., "20X" in "LOCI_OBJECTIVE_OLYMPUS_20X_POL_001")
                                    if magnification.upper().replace("X", "") in obj_name.upper():
                                        objective = obj_name
                                        logger.info(
                                            f"Matched objective {objective} from magnification {magnification}"
                                        )
                                        break
                            except Exception as e:
                                logger.warning(f"Failed to find objective from path: {e}")
                        break

            logger.info(
                f"Looking up calibration for modality={modality}, objective={objective}, detector={detector}"
            )

            jai_calibration = load_jai_calibration_from_imageprocessing(
                config_path=Path(yaml_file_path),
                per_angle=True,
                modality=modality,
                objective=objective,
                detector=detector,
                logger=logger,
                wb_folder=wb_folder,
            )
            if jai_calibration:
                logger.info(
                    f"Per-angle calibration loaded for background collection (wb_mode={wb_mode})"
                )
                if wb_mode == "per_angle" and is_jai_camera:
                    if not use_per_angle_wb:
                        logger.info(
                            "JAI camera detected: automatically enabling per-channel WB for background collection"
                        )
                    use_per_angle_wb = True
            else:
                if is_jai_camera:
                    logger.warning(
                        "JAI camera detected but no calibration found! "
                        "Backgrounds may not match acquisition conditions. "
                        "Run 'White Balance Calibration' first for best results."
                    )
                else:
                    logger.warning("Per-angle white balance requested but no calibration found")

        # Clear any lingering AWB corrections for simple/per_angle modes.
        # These modes set explicit per-channel exposures + analog gains per tile;
        # residual AWB analog gain corrections would compound incorrectly.
        if wb_mode in ("simple", "per_angle") and is_jai_camera:
            try:
                hardware.camera.clear_awb_corrections()
            except Exception as e:
                logger.warning(f"Could not clear AWB corrections before {wb_mode} WB: {e}")

        # Camera AWB mode: disable per-channel exposure/gain, use unified controls.
        # The camera's built-in AWB applies corrections through an INTERNAL processing
        # pipeline -- NOT through Gain_AnalogRed/Gain_AnalogBlue registers (those
        # always read 1.0 regardless of AWB state). The AWB Continuous mode was run
        # during calibration and the internal corrections persist after setting Off.
        # Both backgrounds and tissue tiles see the same internal corrections.
        camera_awb_gains = {}
        if wb_mode == "camera_awb" and is_jai_camera:
            try:
                hardware.camera.disable_individual_exposure()
                hardware.camera.disable_individual_gain()
                logger.info(
                    "Camera AWB: using unified exposure/gain. "
                    "Internal AWB corrections applied via camera pipeline."
                )
            except Exception as e:
                logger.warning(f"Could not configure camera AWB mode: {e}")
            # Extract unified gains from Mode 3 calibration for brightness
            if jai_calibration and "angles" in jai_calibration:
                for angle_name, angle_data in jai_calibration["angles"].items():
                    gains = angle_data.get("gains", {})
                    camera_awb_gains[angle_name] = gains.get("unified_gain", 1.0)
                logger.info(f"Camera AWB unified gains for background: {camera_awb_gains}")
            # Don't use per-channel calibration in the per-angle loop
            jai_calibration = None

        # Simple WB mode: extract uncrossed R:G:B base ratios from Mode 3 calibration
        simple_wb_base = None
        if wb_mode == "simple" and jai_calibration and "angles" in jai_calibration:
            uncrossed_cal = jai_calibration["angles"].get("uncrossed")
            if uncrossed_cal and "exposures_ms" in uncrossed_cal:
                simple_wb_base = {
                    "r": uncrossed_cal["exposures_ms"]["r"],
                    "g": uncrossed_cal["exposures_ms"]["g"],
                    "b": uncrossed_cal["exposures_ms"]["b"],
                    "gains": uncrossed_cal.get("gains", {}),
                }
                logger.info(
                    f"Simple WB base ratios from uncrossed: "
                    f"R={simple_wb_base['r']:.2f}ms, "
                    f"G={simple_wb_base['g']:.2f}ms, "
                    f"B={simple_wb_base['b']:.2f}ms"
                )
            else:
                raise ValueError(
                    "Simple WB mode requires uncrossed (90 deg) calibration data "
                    "but none was found. Run 'PPM White Balance Calibration' first, "
                    "or select a different WB mode."
                )

        # Get current position for reference
        current_pos = hardware.get_current_position()
        logger.info(
            f"Acquiring backgrounds at position: X={current_pos.x:.1f}, Y={current_pos.y:.1f}, Z={current_pos.z:.1f}"
        )

        # Create output directory structure
        output_path = Path(output_folder_path)
        output_path.mkdir(parents=True, exist_ok=True)
        logger.info(f"Saving backgrounds to: {output_path}")

        # Initialize progress
        total_images = len(angles)
        update_progress(0, total_images)

        # Track final exposures and achieved intensities for each angle
        final_exposures = {}
        achieved_intensities = {}
        # Angles whose background could not be acquired, with the reason. Reported together
        # at the end; a failed angle is never saved (it used to reach the TIFF writer as None
        # and fail as "tuple index out of range", hiding the reason).
        failed_angles: Dict[float, str] = {}

        # Load saved exposures from prior background collection (if available).
        # These are much better starting points than the client's 10ms defaults,
        # especially for 90-deg uncrossed which needs ~0.5ms at 20x.
        saved_exposures = {}
        try:
            cal_targets = load_calibration_targets_from_yaml(Path(yaml_file_path))
            if cal_targets:
                bg_exp = cal_targets.get("background_exposures", {})
                if bg_exp and "angles" in bg_exp:
                    for aname, adata in bg_exp["angles"].items():
                        if "angle_degrees" in adata and "exposure_ms" in adata:
                            saved_exposures[adata["angle_degrees"]] = adata["exposure_ms"]
                    if saved_exposures:
                        if is_non_rotation_background:
                            # Drop the angle-keyed dict shape from the user-facing
                            # log on non-rotation modalities -- there's only one
                            # value and the 0.0 key is a sentinel.
                            prior_ms = next(iter(saved_exposures.values()))
                            logger.info(f"Loaded prior exposure: {prior_ms:.2f}ms")
                        else:
                            logger.info(f"Loaded prior exposures: {saved_exposures}")
        except Exception:
            pass  # No saved data, will use client defaults

        # Track reference images for birefringence pair matching
        # When acquiring paired polarization angles (+7/-7 or +5/-5), the negative
        # angle should minimize birefringence against the positive angle's IMAGE,
        # not just match intensity. This uses the same metric as biref calculation:
        # sum(|R_pos - R_neg| + |G_pos - G_neg| + |B_pos - B_neg|)
        biref_pair_references = {}  # Maps positive angle -> reference image

        # Acquire background for each angle (single iteration on non-rotation modalities).
        # The loop clears jai_calibration for an angle it cannot use; the end-of-run step
        # needs the calibration as loaded.
        end_calibration = jai_calibration
        for angle_idx, angle in enumerate(angles):
            if is_non_rotation_background:
                logger.info(f"Acquiring background image ({angle_idx + 1}/{total_images})")
            else:
                logger.info(
                    f"Acquiring background {angle_idx + 1}/{total_images} for angle {angle}"
                )

            # Set rotation angle if rotation stage is present
            if hardware.rotation_stage is not None:
                hardware.set_psg_ticks(angle)
                logger.info(f"Set angle to {angle}")

            # Use saved exposure from prior run if available, else client default
            if angle in saved_exposures:
                initial_exposure_ms = saved_exposures[angle]
                logger.info(f"Initial exposure from prior run: {initial_exposure_ms:.2f}ms")
            else:
                initial_exposure_ms = exposures[angle_idx] if angle_idx < len(exposures) else 100.0
                logger.info(f"Initial exposure from client: {initial_exposure_ms:.2f}ms")

            # Choose acquisition method based on white balance mode
            image = None  # Will be set by whichever branch acquires

            if wb_mode == "camera_awb":
                # Camera AWB mode: unified exposure only, adaptive intensity matching
                # Apply unified gain for brightness at dim angles
                angle_name = angle_to_name(angle, modality=modality)
                if camera_awb_gains and angle_name in camera_awb_gains:
                    try:
                        gain_val = camera_awb_gains[angle_name]
                        hardware.camera.set_unified_gain(gain_val)
                        logger.info(f"  Camera AWB: unified gain={gain_val:.2f} for {angle_name}")
                    except Exception as e:
                        logger.debug(f"Could not set unified gain: {e}")

                # Use standard adaptive intensity matching (single unified exposure)
                target_intensity = (
                    target_intensity_override
                    if target_intensity_override and target_intensity_override > 0
                    else get_target_intensity_for_background(modality, angle)
                )
                # AWB equalizes all channels, so the target applies to EVERY
                # channel equally. Without AWB, only the dominant channel
                # (red, ~3.5x bias) reaches 245 while green/blue are much
                # lower. With AWB, a target of 245 puts ALL channels at ~245
                # leaving no headroom. Cap to keep channels well below clipping.
                AWB_MAX_TARGET = 210.0
                if target_intensity > AWB_MAX_TARGET:
                    logger.info(
                        f"  Camera AWB: capping target {target_intensity:.0f} "
                        f"-> {AWB_MAX_TARGET:.0f} (AWB equalizes all channels)"
                    )
                    target_intensity = AWB_MAX_TARGET
                logger.info(f"Camera AWB target intensity: {target_intensity:.1f}")
                try:
                    image, final_exposure = acquire_background_with_target_intensity(
                        hardware=hardware,
                        target_intensity=target_intensity,
                        tolerance=2.5,
                        initial_exposure_ms=initial_exposure_ms,
                        max_iterations=10,
                        logger=logger,
                        preserve_analog_gains=True,  # Keep AWB corrections active
                    )
                    actual_intensity = float(np.median(image))

                    _check_saturation(image, f"AWB angle={angle}", logger)
                    final_exposures[angle] = final_exposure
                    achieved_intensities[angle] = actual_intensity
                except RuntimeError as e:
                    logger.error(f"Failed to acquire camera AWB background at angle {angle}: {e}")
                    continue

            elif wb_mode == "simple" and simple_wb_base is not None:
                # Simple WB mode: ratio-preserving adaptive scaling
                # Use uncrossed R:G:B ratios, uniformly scale per angle to hit target
                angle_name = angle_to_name(angle, modality=modality)
                try:
                    # Get unified gain from Mode 3 calibration for this angle
                    unified_gain = 1.0
                    if jai_calibration and "angles" in jai_calibration:
                        angle_cal = jai_calibration["angles"].get(angle_name, {})
                        unified_gain = angle_cal.get("gains", {}).get("unified_gain", 1.0)
                    hardware.camera.set_unified_gain(unified_gain)

                    # Apply calibrated R/B analog gains from uncrossed calibration.
                    # Phase 2 of calibration fine-tunes color balance via analog gains;
                    # without these, per-channel exposures alone are insufficient and
                    # the image appears yellow (red-dominant).
                    wb_gains = simple_wb_base.get("gains", {})
                    analog_red = wb_gains.get("analog_red", 1.0)
                    analog_blue = wb_gains.get("analog_blue", 1.0)
                    hardware.camera.set_rb_analog_gains(
                        analog_red=analog_red, analog_blue=analog_blue
                    )
                    logger.info(
                        f"  Simple WB: analog gains R={analog_red:.3f}, B={analog_blue:.3f}"
                    )

                    # Start with base uncrossed R:G:B (scale=1.0)
                    base_r = simple_wb_base["r"]
                    base_g = simple_wb_base["g"]
                    base_b = simple_wb_base["b"]
                    target_intensity = (
                        target_intensity_override
                        if target_intensity_override and target_intensity_override > 0
                        else get_target_intensity_for_background(modality, angle)
                    )
                    logger.info(
                        f"Simple WB adaptive: base R={base_r:.1f}, G={base_g:.1f}, B={base_b:.1f}, "
                        f"gain={unified_gain:.2f}, target={target_intensity:.1f}"
                    )

                    # Iterative scaling: snap image, measure, scale all channels uniformly.
                    # When pixels are clipped (median >= 254), ratio scaling is useless
                    # because the measured value is a lower bound on the real signal.
                    # Use exponential backoff (halve) until out of saturation, then
                    # switch to ratio scaling for fine convergence.
                    scale = 1.0
                    tolerance = 2.5
                    max_iter = 8
                    for iteration in range(max_iter):
                        exp_r = base_r * scale
                        exp_g = base_g * scale
                        exp_b = base_b * scale
                        hardware.camera.set_channel_exposures(
                            red=exp_r,
                            green=exp_g,
                            blue=exp_b,
                            auto_enable=True,
                        )
                        image, metadata = hardware.snap_image()
                        if image is None:
                            raise RuntimeError("Failed to acquire image")
                        measured = float(np.median(image))
                        # Check clipped pixel fraction for saturation detection
                        clipped_frac = (
                            float(np.mean(image >= 254)) if image.dtype == np.uint8 else 0.0
                        )
                        logger.info(
                            f"  Iteration {iteration}: scale={scale:.3f}, "
                            f"R={exp_r:.1f}ms G={exp_g:.1f}ms B={exp_b:.1f}ms, "
                            f"median={measured:.1f} (target={target_intensity:.1f}), "
                            f"clipped={clipped_frac:.1%}"
                        )
                        if abs(measured - target_intensity) <= tolerance:
                            logger.info(f"  Converged at iteration {iteration}")
                            break
                        if measured < 1.0:
                            scale *= 5.0  # Very dark, big jump
                        elif clipped_frac > 0.05 or measured >= 254:
                            # Saturated: ratio scaling is meaningless. Halve exposure.
                            scale *= 0.5
                            logger.info(f"  Clipped -- exponential backoff to scale={scale:.3f}")
                        else:
                            scale *= target_intensity / measured

                    actual_intensity = float(np.median(image))
                    final_exposures[angle] = exp_g  # Store green as reference
                    achieved_intensities[angle] = actual_intensity

                    # NOTE: simple_wb.angles is now written during WB calibration
                    # (WBSIMPLE handler), NOT during background collection.
                    # BG collection uses per-channel scaling for flat-field acquisition,
                    # but the acquisition itself uses unified values from calibration.

                    logger.info(
                        f"Simple WB background: shape={image.shape}, "
                        f"median={actual_intensity:.1f}, scale={scale:.3f}"
                    )
                    # Warn if background is still saturated after adaptive loop
                    sat_frac = float(np.mean(image >= 254)) if image.dtype == np.uint8 else 0.0
                    if sat_frac > 0.05:
                        logger.warning(
                            "SATURATION WARNING: simple WB angle=%s has %.1f%% clipped pixels",
                            angle,
                            sat_frac * 100,
                        )

                    # Store reference for biref pair matching
                    if angle > 0 and angle != 90:
                        biref_pair_references[angle] = image.copy()
                except RuntimeError as e:
                    logger.error(f"Failed to acquire simple WB background at angle {angle}: {e}")
                    continue

            elif jai_calibration and use_per_angle_wb:
                # Per-angle white balance mode: use per-channel adaptive exposure
                # This maintains the R:G:B ratio while scaling to target intensity
                angle_mapping = {
                    90.0: "uncrossed",
                    0.0: "crossed",
                    7.0: "positive",
                    -7.0: "negative",
                }
                angle_name = angle_mapping.get(angle)
                if not angle_name:
                    for a, name in angle_mapping.items():
                        if abs(a - angle) < 1.0:
                            angle_name = name
                            break

                if angle_name and "angles" in jai_calibration:
                    angle_cal = jai_calibration["angles"].get(angle_name)
                    if angle_cal and "exposures_ms" in angle_cal:
                        per_channel_exp = angle_cal["exposures_ms"]
                        # Per-angle white balance: use calibrated exposures DIRECTLY
                        # No adaptive adjustment - the calibration already determined the
                        # correct per-channel exposures for white balance at a specific intensity
                        logger.info(f"Applying calibrated per-channel exposures for angle {angle}")
                        logger.info(
                            f"  R={per_channel_exp.get('r', 50):.1f}ms, "
                            f"G={per_channel_exp.get('g', 50):.1f}ms, B={per_channel_exp.get('b', 50):.1f}ms"
                        )
                        try:
                            # Apply the calibrated per-channel exposures
                            hardware.camera.set_channel_exposures(
                                red=per_channel_exp.get("r", 50.0),
                                green=per_channel_exp.get("g", 50.0),
                                blue=per_channel_exp.get("b", 50.0),
                                auto_enable=True,
                            )

                            # Apply calibrated gain settings
                            # Read from gains sub-dict (new calibration format)
                            per_channel_gains = angle_cal.get("gains", {})
                            unified_gain = per_channel_gains.get("unified_gain", 1.0)
                            analog_red = per_channel_gains.get("analog_red", 1.0)
                            analog_blue = per_channel_gains.get("analog_blue", 1.0)

                            # ALWAYS apply unified gain and R/B analog gains.
                            # During PPM acquisition the camera cycles through angles
                            # with different gains. Skipping unity-gain angles leaves
                            # the previous angle's gain active -> saturated images.
                            hardware.camera.set_unified_gain(unified_gain)
                            hardware.camera.set_rb_analog_gains(
                                analog_red=analog_red, analog_blue=analog_blue
                            )
                            logger.info(
                                f"  Applied gains: unified={unified_gain:.2f}x, "
                                f"analog R={analog_red:.3f}, B={analog_blue:.3f}"
                            )

                            # Capture single image with calibrated settings
                            image, metadata = hardware.snap_image()
                            if image is None:
                                raise RuntimeError("Failed to acquire image")

                            actual_intensity = float(np.median(image))
                            # Store green channel as reference exposure for compatibility
                            final_exposures[angle] = per_channel_exp.get("g", 100.0)
                            achieved_intensities[angle] = actual_intensity

                            # Log per-channel intensities for WB verification
                            if image.ndim == 3 and image.shape[2] >= 3:
                                r_mean = float(np.mean(image[:, :, 0]))
                                g_mean = float(np.mean(image[:, :, 1]))
                                b_mean = float(np.mean(image[:, :, 2]))
                                logger.info(
                                    f"Acquired background: shape={image.shape}, "
                                    f"R={r_mean:.1f}, G={g_mean:.1f}, B={b_mean:.1f} "
                                    f"(median={actual_intensity:.1f})"
                                )
                            else:
                                logger.info(
                                    f"Acquired background: shape={image.shape}, median={actual_intensity:.1f}"
                                )

                            # Per-angle mode uses calibrated exposures verbatim --
                            # if calibration is stale (wrong lamp, wrong objective),
                            # the image can be fully saturated. Detect and abort
                            # rather than silently saving a useless background.
                            sat_frac = (
                                float(np.mean(image >= 254)) if image.dtype == np.uint8 else 0.0
                            )
                            if sat_frac > 0.50:
                                raise RuntimeError(
                                    f"Per-angle background at {angle} deg is {sat_frac:.0%} saturated. "
                                    f"Calibration may be stale (captured at different lamp/objective). "
                                    f"Recalibrate white balance before collecting backgrounds."
                                )
                            elif sat_frac > 0.05:
                                logger.warning(
                                    "SATURATION WARNING: per-angle WB angle=%s has %.1f%% clipped pixels",
                                    angle,
                                    sat_frac * 100,
                                )

                            # Under-exposure guard. Only enabled for modalities
                            # where every tile is expected to fill the dynamic
                            # range (PPM, Brightfield) -- on fluorescence /
                            # laser-scanning channels a dim tile is normal
                            # (rare cell types, sparse signals) and warning
                            # would be noise. The 2026-04-27 silent-first-
                            # detector incident produced exactly this dim
                            # pattern and would have been caught here.
                            if _modality_expects_uniform_brightness(modality):
                                if image.dtype == np.uint8:
                                    median = float(np.median(image))
                                    # 20/255 ~= 8% of full scale; well below any
                                    # reasonable calibration target (125-245).
                                    if median < 20.0:
                                        logger.warning(
                                            "UNDER-EXPOSURE WARNING: per-angle WB angle=%s has "
                                            "median=%.1f (uniform-bright modality '%s' expects ~target). "
                                            "Likely stale calibration or wrong detector profile.",
                                            angle,
                                            median,
                                            modality,
                                        )

                            # Store reference for biref pair matching
                            if angle > 0 and angle != 90:
                                biref_pair_references[angle] = image.copy()
                                logger.info(
                                    f"Stored +{angle} image as reference for birefringence pair matching"
                                )
                        except RuntimeError as e:
                            logger.error(f"Failed to acquire background at angle {angle}: {e}")
                            failed_angles[angle] = str(e)
                            continue
                    else:
                        logger.warning(
                            f"No calibration for angle {angle_name}, falling back to standard mode"
                        )
                        # Fall through to standard acquisition below
                        jai_calibration = None  # Disable for this angle
                else:
                    logger.warning(f"Unknown angle {angle}, falling back to standard mode")
                    jai_calibration = None  # Disable for this angle

            # Standard acquisition mode (no per-angle white balance or fallback)
            # Skip if image was already acquired by camera_awb or simple mode above
            if image is not None and wb_mode in ("camera_awb", "simple"):
                pass  # Image already acquired above
            elif not (jai_calibration and use_per_angle_wb):
                # For negative polarization angles, use biref-matching against positive angle
                paired_positive = abs(angle)  # e.g., -7 pairs with 7
                if angle < 0 and angle != -90:  # Negative polarization angle (not -90 brightfield)
                    if paired_positive in biref_pair_references:
                        # Use biref-matching: minimize sum of abs channel differences
                        reference_image = biref_pair_references[paired_positive]
                        logger.info(
                            f"Biref pair matching: minimizing biref metric against +{paired_positive} reference"
                        )
                        try:
                            image, final_exposure, achieved_biref = (
                                acquire_background_with_biref_matching(
                                    hardware=hardware,
                                    reference_image=reference_image,
                                    tolerance=5.0,  # Target mean biref <= 5
                                    initial_exposure_ms=initial_exposure_ms,
                                    max_iterations=10,
                                    logger=logger,
                                )
                            )
                            actual_intensity = float(np.median(image))
                            logger.info(
                                f"Acquired background: shape={image.shape}, "
                                f"achieved_biref={achieved_biref:.1f}, median={actual_intensity:.1f}, "
                                f"final_exposure={final_exposure:.1f}ms"
                            )
                            _check_saturation(image, f"biref-match angle={angle}", logger)
                            final_exposures[angle] = final_exposure
                            achieved_intensities[angle] = actual_intensity
                        except RuntimeError as e:
                            logger.error(f"Failed to acquire background at angle {angle}: {e}")
                            failed_angles[angle] = str(e)
                            continue
                    else:
                        # Positive angle hasn't been acquired yet - fall back to intensity matching
                        logger.warning(
                            f"Biref pair matching: +{paired_positive} not yet acquired. "
                            f"For best results, acquire positive angles before negative. "
                            f"Falling back to intensity-based matching."
                        )
                        target_intensity = (
                            target_intensity_override
                            if target_intensity_override and target_intensity_override > 0
                            else get_target_intensity_for_background(modality, angle)
                        )
                        try:
                            image, final_exposure = acquire_background_with_target_intensity(
                                hardware=hardware,
                                target_intensity=target_intensity,
                                tolerance=2.5,
                                initial_exposure_ms=initial_exposure_ms,
                                max_iterations=10,
                                logger=logger,
                            )
                            actual_intensity = float(np.median(image))
                            logger.info(
                                f"Acquired background: shape={image.shape}, "
                                f"median={actual_intensity:.1f}, "
                                f"final_exposure={final_exposure:.1f}ms"
                            )
                            _check_saturation(image, f"fallback angle={angle}", logger)
                            final_exposures[angle] = final_exposure
                            achieved_intensities[angle] = actual_intensity
                        except RuntimeError as e:
                            logger.error(f"Failed to acquire background at angle {angle}: {e}")
                            failed_angles[angle] = str(e)
                            continue
                else:
                    # Non-biref angles (0, 90, positive angles): use standard intensity matching
                    target_intensity = (
                        target_intensity_override
                        if target_intensity_override and target_intensity_override > 0
                        else get_target_intensity_for_background(modality, angle)
                    )
                    logger.info(f"Target intensity: {target_intensity:.1f}")

                    try:
                        image, final_exposure = acquire_background_with_target_intensity(
                            hardware=hardware,
                            target_intensity=target_intensity,
                            tolerance=2.5,
                            initial_exposure_ms=initial_exposure_ms,
                            max_iterations=10,
                            logger=logger,
                        )
                        actual_intensity = float(np.median(image))
                        logger.info(
                            f"Acquired background: shape={image.shape}, median={actual_intensity:.1f}, "
                            f"final_exposure={final_exposure:.1f}ms"
                        )
                        _check_saturation(image, f"standard angle={angle}", logger)
                        final_exposures[angle] = final_exposure
                        achieved_intensities[angle] = actual_intensity

                        # Store reference image for positive polarization angles
                        # This will be used by paired negative angles for biref matching
                        if (
                            angle > 0 and angle != 90
                        ):  # Positive polarization angles (not brightfield)
                            biref_pair_references[angle] = image.copy()
                            logger.info(
                                f"Stored +{angle} image as reference for birefringence pair matching"
                            )
                    except RuntimeError as e:
                        logger.error(f"Failed to acquire background at angle {angle}: {e}")
                        failed_angles[angle] = str(e)
                        continue

            # Save background image.
            # Rotation modalities (PPM): save as {angle}.tif (e.g. 7.0.tif).
            # Non-rotation modalities (brightfield, fluorescence, monochrome):
            # save as background.tif -- a numeric 0.0.tif name is confusing
            # when there is no real polarization angle.
            if is_non_rotation_background:
                background_path = output_path / "background.tif"
            else:
                background_path = output_path / f"{angle}.tif"
            if image is not None and image.ndim == 3 and image.shape[2] >= 3:
                ch_means = image.mean(axis=(0, 1))
                logger.info(
                    f"Background {angle} deg pre-save: shape={image.shape}, "
                    f"R={ch_means[0]:.1f}, G={ch_means[1]:.1f}, B={ch_means[2]:.1f}, "
                    f"median={float(np.median(image)):.1f}"
                )
            ome_tiff_writer(  # background -single
                filename=str(background_path),
                pixel_size_um=hardware.get_pixel_size_um(),
                data=image,
            )

            if is_non_rotation_background:
                logger.info(f"Saved background to {background_path}")
            else:
                logger.info(f"Saved background for {angle} deg to {background_path}")

            # Update progress
            update_progress(angle_idx + 1, total_images)

        if angles:
            _leave_camera_after_background(
                hardware,
                wb_mode,
                end_calibration if use_per_angle_wb else jai_calibration,
                angles[-1],
                is_jai_camera,
                logger,
            )

        if failed_angles:
            # Raised after the camera is left on a defined setting above.
            detail = "; ".join(f"{a} deg: {why}" for a, why in failed_angles.items())
            raise RuntimeError(
                f"Background not collected for {len(failed_angles)} of {len(angles)} "
                f"angle(s): {detail}"
            )

        logger.info("=== SIMPLE BACKGROUND COLLECTION COMPLETE ===")
        logger.info(f"Successfully collected {len(angles)} background images (wb_mode={wb_mode})")

        # Save background exposures and achieved intensities to imageprocessing YAML
        # This data becomes the source of truth for white balance target intensities
        try:
            save_background_exposures_to_yaml(
                config_path=Path(yaml_file_path),
                final_exposures=final_exposures,
                achieved_intensities=achieved_intensities,
                modality=modality,
                objective=settings.get("objective") or objective,
                detector=settings.get("detector") or detector,
            )
            logger.info("Background exposures saved to imageprocessing YAML")
        except Exception as e:
            logger.warning(f"Failed to save background exposures to YAML: {e}")
            # Non-fatal - continue returning the exposures

        # NOTE: simple_wb.angles is now written during WB calibration (WBSIMPLE),
        # not during background collection. This ensures the acquisition uses the
        # correct unified exposure values from calibration, even if PPM WB later
        # overwrites the shared exposures_ms section.

        # Return final exposures plus lamp metadata for the caller to record
        # in background_settings.yml and surface over the BGACQUIRE response.
        return {
            "final_exposures": final_exposures,
            "applied_lamp_intensity": applied_lamp_intensity,
            "lamp_device_label": lamp_device_label,
            "resolved_profile": resolved_profile,
        }

    except Exception as e:
        logger.error(f"Simple background collection failed: {str(e)}", exc_info=True)
        raise


def polarizer_calibration_workflow(
    yaml_file_path: str,
    output_folder_path: str,
    start_angle: float,
    end_angle: float,
    step_size: float,
    exposure_ms: float,
    hardware: PycromanagerHardware,
    config_manager,
    logger,
    progress_callback=None,
) -> str:
    """
    Calibrate PPM polarizer rotation stage to find crossed polarizer positions.

    IMPORTANT: Position microscope at uniform, bright background before calling.
    This workflow sweeps the rotation stage through angles, measures intensity,
    and determines optimal crossed polarizer positions for config_PPM.yml.

    Args:
        yaml_file_path: Path to microscope configuration YAML
        output_folder_path: Base folder for backgrounds (will write report at top level)
        start_angle: Starting angle for sweep (degrees)
        end_angle: Ending angle for sweep (degrees)
        step_size: Step size for sweep (degrees)
        exposure_ms: Exposure time (milliseconds)
        hardware: Microscope hardware interface
        config_manager: Configuration manager
        logger: Logger instance
        progress_callback: Optional callback(current, total, stage, message) for socket keepalive

    Returns:
        str: Path to the calibration report text file
    """
    logger.info("=== POLARIZER CALIBRATION WORKFLOW STARTED ===")
    logger.warning("Ensure microscope is positioned at a uniform, bright background!")

    # Get and log current position for reference
    current_pos = hardware.get_current_position()
    logger.info(
        f"Running calibration at position: X={current_pos.x:.1f}, "
        f"Y={current_pos.y:.1f}, Z={current_pos.z:.1f}"
    )

    try:
        # Load the microscope configuration
        if not Path(yaml_file_path).exists():
            raise FileNotFoundError(f"YAML file {yaml_file_path} does not exist")

        settings = config_manager.load_config_file(yaml_file_path)

        # Load and merge LOCI resources (required for rotation stage device lookup)
        loci_rsc_file = str(Path(yaml_file_path).parent / "resources" / "resources_LOCI.yml")
        if Path(loci_rsc_file).exists():
            loci_resources = config_manager.load_config_file(loci_rsc_file)
            settings.update(loci_resources)
            logger.info("Loaded and merged LOCI resources")
        else:
            logger.warning(f"LOCI resources file not found: {loci_rsc_file}")

        hardware.settings = settings

        # Re-initialize microscope-specific methods
        if hasattr(hardware, "_initialize_microscope_methods"):
            hardware._initialize_microscope_methods()
            logger.info("Re-initialized hardware methods with updated settings")

        # Verify PPM rotation stage is available
        if hardware.rotation_stage is None:
            raise RuntimeError(
                "No rotation stage configured. PPM calibration requires a "
                "rotation stage. Check modality and ppm_optics settings."
            )

        # Import the calibration utility
        from ppm_library.ppm.polarizer_calibration import PolarizerCalibrationUtils

        # Run two-stage calibration to determine exact hardware offset
        logger.info(
            f"Starting two-stage hardware calibration: "
            f"Coarse: 0-360 deg in {step_size} deg steps, "
            f"Fine: +/-{step_size} deg in 0.1 deg steps"
        )
        logger.info(f"Exposure: {exposure_ms} ms")

        result = PolarizerCalibrationUtils.calibrate_hardware_offset_with_stability_check(
            hardware=hardware,
            num_runs=3,  # Run 3 times to validate stability
            stability_threshold_counts=50.0,  # Warn if variation > 0.05 deg
            coarse_range_deg=360.0,  # Full rotation
            coarse_step_deg=step_size,  # Use user-specified step size for coarse
            fine_range_deg=10.0,  # Increased from 5.0 for better safety margin
            fine_step_deg=0.1,  # Fine step for precise positioning
            exposure_ms=exposure_ms,
            channel=1,  # Green channel
            logger_instance=logger,
            progress_callback=progress_callback,  # Keep socket alive during long calibration
        )

        # Write calibration report
        import datetime

        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        report_filename = f"polarizer_calibration_{timestamp}.txt"
        report_path = Path(output_folder_path) / report_filename

        # Ensure output directory exists
        report_path.parent.mkdir(parents=True, exist_ok=True)

        with open(report_path, "w") as f:
            # Get the first run's results for displaying exact positions
            primary_result = result.get("all_runs", [result])[0] if "all_runs" in result else result
            hw_per_deg = result.get("hw_per_deg", primary_result.get("hw_per_deg", 1000.0))

            f.write("=" * 80 + "\n")
            f.write("PPM POLARIZER CALIBRATION RESULTS\n")
            f.write("=" * 80 + "\n\n")

            # ===== RESULTS FIRST - THE KEY VALUES =====
            f.write("CROSSED POLARIZER POSITIONS (use these values in config_PPM.yml):\n\n")

            f.write(f"  >>> ppm_pizstage_offset: {result['recommended_offset']:.1f} <<<\n\n")

            f.write(
                f"  Found {len(primary_result['exact_minima'])} crossed polarizer positions:\n\n"
            )

            for i, (hw_pos, opt_angle) in enumerate(
                zip(primary_result["exact_minima"], primary_result["optical_angles"])
            ):
                # Find corresponding intensity
                intensity_str = ""
                for fine_result in primary_result["fine_results"]:
                    if abs(fine_result["exact_position"] - hw_pos) < 0.1:
                        intensity_str = f", intensity={fine_result['exact_intensity']:.1f}"
                        break
                f.write(
                    f"    Position {i+1}: {hw_pos:.1f} counts ({opt_angle:.1f} deg optical){intensity_str}\n"
                )

            f.write("\n")

            # Separation check
            if len(primary_result["exact_minima"]) >= 2:
                separation = abs(
                    primary_result["exact_minima"][1] - primary_result["exact_minima"][0]
                )
                separation_deg = separation / hw_per_deg
                f.write(f"  Separation: {separation_deg:.1f} deg (expected: 180.0 deg)\n")

            # Stability summary
            if "offset_std" in result:
                stability_deg = result["offset_range"] / hw_per_deg
                f.write(f"  Stability: {'PASS' if result['is_stable'] else 'FAIL'} ")
                f.write(
                    f"(variation: {stability_deg:.4f} deg across {len(result.get('all_runs', [result]))} runs)\n"
                )

            f.write("\n")

            # ===== CONFIG RECOMMENDATIONS =====
            f.write("=" * 80 + "\n")
            f.write("CONFIG_PPM.YML UPDATE\n")
            f.write("=" * 80 + "\n\n")

            f.write("Update your config_PPM.yml with:\n\n")
            f.write(f"ppm_pizstage_offset: {result['recommended_offset']:.1f}\n\n")

            f.write("rotation_angles:\n")
            f.write("  - name: 'crossed'\n")
            f.write(
                f"    tick: 0   # Reference position (hardware: {result['recommended_offset']:.1f})\n"
            )

            if len(primary_result["exact_minima"]) >= 2:
                other_angle = primary_result["optical_angles"][1]
                other_hw = primary_result["exact_minima"][1]
                f.write(
                    f"    # OR tick: {other_angle:.0f}   # Alternate crossed (hardware: {other_hw:.1f})\n"
                )

            f.write("  - name: 'uncrossed'\n")
            f.write("    tick: 90  # 90 deg from crossed (perpendicular)\n\n")

            # ===== CALIBRATION DETAILS =====
            f.write("=" * 80 + "\n")
            f.write("CALIBRATION DETAILS\n")
            f.write("=" * 80 + "\n\n")

            f.write(f"Date: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Configuration: {yaml_file_path}\n")
            f.write(
                f"Position: X={current_pos.x:.1f}, Y={current_pos.y:.1f}, Z={current_pos.z:.1f}\n\n"
            )

            f.write("Parameters:\n")
            f.write(f"  Coarse: 0-360 deg in {step_size} deg steps\n")
            f.write("  Fine: +/-10 deg in 0.1 deg steps around each minimum\n")
            f.write(f"  Exposure: {exposure_ms} ms, Channel: Green\n")
            f.write(f"  Stability runs: {len(result.get('all_runs', [result]))}\n\n")

            coarse_intensities = primary_result["coarse_intensities"]
            f.write("Intensity Statistics:\n")
            f.write(f"  Range: {coarse_intensities.min():.1f} to {coarse_intensities.max():.1f}\n")
            f.write(
                f"  Dynamic Range: {coarse_intensities.max() / coarse_intensities.min():.1f}x\n\n"
            )

            # ===== STABILITY CHECK DETAILS =====
            if "offset_std" in result:
                f.write("=" * 80 + "\n")
                f.write("STABILITY CHECK\n")
                f.write("=" * 80 + "\n\n")

                f.write(f"Runs: {len(result.get('all_runs', [result]))}\n")
                f.write(f"Raw offsets: {result['individual_offsets']}\n")
                f.write(f"Normalized (mod 180 deg): {result['normalized_offsets']}\n")
                f.write("  Note: Crossed polarizers repeat every 180 deg, so positions\n")
                f.write("        differing by 180 deg are equivalent.\n\n")
                f.write(
                    f"Std deviation: {result['offset_std']:.2f} counts ({result['offset_std']/hw_per_deg:.4f} deg)\n"
                )
                f.write(
                    f"Range: {result['offset_range']:.1f} counts ({result['offset_range']/hw_per_deg:.4f} deg)\n"
                )
                f.write("Threshold: 50.0 counts (0.05 deg)\n")
                f.write(
                    f"Result: {'PASS - Stable' if result['is_stable'] else 'FAIL - Unstable'}\n"
                )
                if not result["is_stable"]:
                    f.write("\nWARNING: Check polarizer/analyzer mounts for mechanical issues.\n")
                f.write("\n")

            # ===== RAW DATA =====
            f.write("=" * 80 + "\n")
            f.write("RAW DATA - COARSE SWEEP (RUN 1)\n")
            f.write("=" * 80 + "\n\n")

            f.write("Hardware Position (counts), Intensity\n")
            for hw_pos, intensity in zip(
                primary_result["coarse_hardware_positions"],
                primary_result["coarse_intensities"],
            ):
                f.write(f"{hw_pos:.1f}, {intensity:.2f}\n")

            # Write raw data for all runs if stability check was performed
            all_runs = result.get("all_runs", [primary_result])
            for run_idx, run_result in enumerate(all_runs, 1):
                f.write("\n" + "=" * 80 + "\n")
                f.write(f"RAW DATA - FINE SWEEPS (RUN {run_idx})\n")
                f.write("=" * 80 + "\n\n")

                for i, fine_result in enumerate(run_result["fine_results"]):
                    f.write(
                        f"\nFine Sweep {i+1} (centered on {fine_result['approximate_position']:.1f}):\n"
                    )
                    f.write("Hardware Position (counts), Intensity\n")
                    for hw_pos, intensity in zip(
                        fine_result["fine_hw_positions"],
                        fine_result["fine_intensities"],
                    ):
                        f.write(f"{hw_pos:.1f}, {intensity:.2f}\n")

        logger.info(f"Calibration report saved to: {report_path}")
        logger.info("=== POLARIZER CALIBRATION WORKFLOW COMPLETE ===")

        return str(report_path)

    except Exception as e:
        logger.error(f"Polarizer calibration failed: {str(e)}", exc_info=True)
        raise
