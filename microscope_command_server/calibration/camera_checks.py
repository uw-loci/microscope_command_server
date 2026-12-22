"""Camera settings that make polarimetric intensities meaningless.

The Stokes inversion treats the five state images as samples of one linear
radiometric scale, and the LC calibration search compares frame means with
each other. Both are silently destroyed by a camera that changes its own gain
or exposure between frames, or applies a gamma curve. The 2026-10-16 rig run
had ``Gain Auto: Continuous`` and ``Gamma Enabled: 1``: every state the
search settled on read 173 counts, the camera's own auto-gain target, and the
palette was the camera's doing, not the crystals'.

Property names are GenICam-flavoured and vary by adapter, so the match is on
the name, loosely. A camera that lacks a property is not reported for it.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

_OFF_VALUES = {"off", "0", "false", "none", "", "disabled"}
_ON_VALUES = {"1", "on", "true", "enabled"}

__all__ = [
    "ExposureNotApplied",
    "black_level_from_exposure_series",
    "camera_setting_problems",
    "camera_snapshot",
    "confirm_exposure",
    "describe_camera",
    "significant_bits",
]

logger = logging.getLogger(__name__)

#: A read-back exposure may differ from the request by this fraction (sensor line-time steps).
EXPOSURE_REL_TOLERANCE = 0.05

#: ... or by this many ms, whichever is larger (sub-millisecond exposures step coarsely).
EXPOSURE_ABS_TOLERANCE_MS = 0.05


class ExposureNotApplied(RuntimeError):
    """The camera reports a different exposure than the one just set for an image."""


def confirm_exposure(hardware, requested_ms: float, what: str) -> None:
    """Raise ``ExposureNotApplied`` when the camera is not at ``requested_ms``.

    Call it after setting the exposure for an image whose exposure is recorded (a state image,
    a background, a calibration frame). ``what`` names the image in the message. An exposure
    that cannot be read back is logged and accepted.
    """
    try:
        actual = hardware.get_exposure()
    except Exception as exc:  # noqa: BLE001 -- an unreadable exposure must not stop a run
        logger.warning(
            "Could not read back the camera exposure for %s (set to %.4g ms): %s",
            what,
            requested_ms,
            exc,
        )
        return
    if isinstance(actual, bool) or not isinstance(actual, (int, float)) or actual != actual:
        logger.debug("Camera exposure read back for %s is not a number: %r", what, actual)
        return
    tolerance = max(EXPOSURE_REL_TOLERANCE * abs(requested_ms), EXPOSURE_ABS_TOLERANCE_MS)
    if abs(actual - requested_ms) <= tolerance:
        return
    raise ExposureNotApplied(
        f"The camera is at {actual:.4g} ms after being set to {requested_ms:.4g} ms for {what}."
        " The camera or its Micro-Manager device has stopped applying exposure changes:"
        " restart Micro-Manager or the camera, then reconnect."
        " Nothing was recorded at the wrong exposure."
    )


def camera_snapshot(hardware) -> Tuple[Dict[str, object], Dict[str, str]]:
    """``(summary, properties)``: the camera as it is set right now.

    A frame mean in raw counts means nothing without the exposure and the
    pixel format it was taken at; the first two rig calibrations were analysed
    blind for want of this. The summary is a handful of values for a reply and
    a log line; ``properties`` is every camera property as a string, for a
    metadata file and for :func:`camera_setting_problems`.

    Nothing here is fatal: a camera that cannot be asked something is recorded
    as not knowing it.
    """
    summary: Dict[str, object] = {}
    properties: Dict[str, str] = {}
    try:
        summary["exposure_ms"] = float(hardware.get_exposure())
    except Exception as exc:
        logger.debug("Could not read the exposure: %s", exc)
    core = getattr(hardware, "core", None)
    if core is None:
        return summary, properties

    camera = None
    for getter in (lambda: core.get_camera_device(), lambda: hardware.get_camera_name()):
        try:
            camera = str(getter())
            if camera:
                break
        except Exception as exc:
            logger.debug("Could not name the camera: %s", exc)
    if camera:
        summary["device"] = camera

    for key, getter in (
        ("bit_depth", lambda: int(core.get_image_bit_depth())),
        ("bytes_per_pixel", lambda: int(core.get_bytes_per_pixel())),
        ("width", lambda: int(core.get_image_width())),
        ("height", lambda: int(core.get_image_height())),
    ):
        try:
            summary[key] = getter()
        except Exception as exc:
            logger.debug("Could not read camera %s: %s", key, exc)

    if camera:
        try:
            names = core.get_device_property_names(camera)
            try:
                names = list(names)
            except TypeError:
                names = [names.get(i) for i in range(names.size())]
        except Exception as exc:
            logger.debug("Could not list %s properties: %s", camera, exc)
            names = []
        for name in names:
            try:
                properties[str(name)] = str(core.get_property(camera, str(name)))
            except Exception as exc:
                logger.debug("Could not read %s.%s: %s", camera, name, exc)
        # The handful worth putting in front of the operator. Adapters name
        # these differently, so it is a loose match on the name, and a camera
        # without one simply does not report it.
        for key, needles in (
            ("binning", ("binning",)),
            ("pixel_type", ("pixeltype", "pixelformat", "pixel type", "pixel format")),
            ("gain", ("gain",)),
        ):
            for name, value in properties.items():
                lowered = name.lower()
                if any(needle in lowered for needle in needles) and "auto" not in lowered:
                    summary[key] = value
                    break
    bits = significant_bits(summary.get("bit_depth"), summary.get("pixel_type"))
    if bits is not None:
        summary["significant_bits"] = bits
    return summary, properties


def update_saturation_reference(hardware, settings, log=None, known_bits=None) -> Optional[int]:
    """Tell the saturation checks what the active camera delivers and what the config asks.

    Sets microscope_imageprocessing.saturation's reference: the significant bits of the
    delivered images (16 when the camera class rescales its frames to full 16-bit, else the
    camera's own, from camera_snapshot) and the two fractions under ``saturation`` in the
    microscope configuration. Anything not known is recorded as unknown, and the checks that
    need it are skipped.

    Args:
        hardware: the microscope hardware (camera and core).
        settings: the loaded microscope configuration, or None.
        log: logger for the one line saying what was recorded; None is quiet.
        known_bits: significant bits already read from this camera. When given the camera
            is not asked again (listing its properties is slow while a sequence streams).

    Returns:
        The significant bits recorded, or None when they could not be determined.
    """
    from microscope_imageprocessing.saturation import set_saturation_reference

    bits = None
    source = "not reported by the camera"
    if known_bits is not None:
        bits, source = known_bits, "kept from the last read of this camera"
    camera = getattr(hardware, "camera", None)
    rescales = getattr(camera, "delivers_full_16_bit", None)
    try:
        if bits is None and callable(rescales) and rescales():
            bits, source = 16, "frames are rescaled to full 16-bit"
    except Exception as exc:
        logger.debug("Could not ask the camera whether it rescales its frames: %s", exc)
    if bits is None:
        summary, _ = camera_snapshot(hardware)
        found = summary.get("significant_bits")
        if isinstance(found, int) and not isinstance(found, bool) and found > 0:
            bits, source = found, f"camera pixel format {summary.get('pixel_type', '?')}"
    section = (settings or {}).get("saturation") or {}
    if not isinstance(section, dict):
        section = {}
    near = section.get("near_full_scale_fraction")
    autofocus = section.get("autofocus_channel_fraction")
    set_saturation_reference(
        significant_bits=bits,
        near_full_scale_fraction=near,
        autofocus_channel_fraction=autofocus,
    )
    if log is not None:
        log.info(
            "Saturation reference: %s significant bits (%s); near_full_scale_fraction=%s, "
            "autofocus_channel_fraction=%s",
            bits if bits is not None else "unknown",
            source,
            near if near is not None else "not set",
            autofocus if autofocus is not None else "not set",
        )
        missing = []
        if bits is None:
            missing.append("the camera's bit depth (it reported none)")
        missing += [
            f"saturation.{key} in the microscope configuration"
            for key, value in (
                ("near_full_scale_fraction", near),
                ("autofocus_channel_fraction", autofocus),
            )
            if value is None
        ]
        if missing:
            log.warning(
                "Saturation checks that need %s will be skipped: not known. Acquisition is "
                "not affected; saturated images will not be warned about.",
                " and ".join(missing),
            )
    return bits


def significant_bits(bit_depth: Optional[int], pixel_type: Optional[str]) -> Optional[int]:
    """How many bits of each pixel carry data: the smaller of Micro-Manager's bit depth
    and the number in the pixel format's name (``Mono12p`` -> 12, ``Mono16`` -> 16).

    The two can disagree. An adapter may report a 12-bit packed format as 16-bit
    because it unpacks into a 16-bit buffer, while the values still run 0 to 4095;
    taking the 16 would put full scale at 65535, so the too-dark guard would refuse
    every run and a clipped state would never be seen. A name with no number
    leaves the bit depth as it is.
    """
    import re

    from_name = None
    if pixel_type:
        match = re.search(r"(\d+)", str(pixel_type))
        if match:
            value = int(match.group(1))
            if 1 <= value <= 32:
                from_name = value
    candidates = [b for b in (bit_depth, from_name) if isinstance(b, int) and b > 0]
    return min(candidates) if candidates else None


def _container_bits(camera: Dict[str, object]) -> Optional[int]:
    """Bits per stored pixel: Micro-Manager's bytes per pixel, else a ``16bit``-style name."""
    import re

    per_pixel = camera.get("bytes_per_pixel")
    if isinstance(per_pixel, int) and per_pixel in (1, 2):
        return per_pixel * 8
    match = re.fullmatch(r"\s*(\d+)\s*-?bit\s*", str(camera.get("pixel_type") or ""), re.I)
    return int(match.group(1)) if match else None


def describe_camera(camera: Dict[str, object]) -> str:
    """One line: ``Oryx, 50 ms (request), 12-bit in 16-bit pixels (Mono12p), 2448x2048, binning 1``.

    The data bits come first and the stored pixel size only when it differs, so a
    12-bit camera in Micro-Manager's 16-bit buffer does not read as two bit depths.
    A pixel format with its own name (``Mono12p``) is kept in brackets; a plain
    ``16bit`` adds nothing the size does not already say.
    """
    import re

    parts = []
    if camera.get("device"):
        parts.append(str(camera["device"]))
    if camera.get("exposure_ms") is not None:
        source = camera.get("exposure_source")
        parts.append(f"{camera['exposure_ms']:g} ms" + (f" ({source})" if source else ""))
    bits = camera.get("significant_bits", camera.get("bit_depth"))
    pixel_type = str(camera.get("pixel_type") or "").strip()
    named_format = pixel_type and not re.fullmatch(r"\d+\s*-?bit", pixel_type, re.I)
    if bits is not None:
        container = _container_bits(camera)
        text = f"{bits}-bit"
        if container is not None and container != bits:
            text += f" in {container}-bit pixels"
        if named_format:
            text += f" ({pixel_type})"
        parts.append(text)
    elif pixel_type:
        parts.append(pixel_type)
    if camera.get("width") is not None and camera.get("height") is not None:
        parts.append(f"{camera['width']}x{camera['height']}")
    if camera.get("binning") is not None:
        parts.append(f"binning {camera['binning']}")
    if camera.get("gain") is not None:
        parts.append(f"gain {camera['gain']}")
    return ", ".join(parts) if parts else "unknown (the camera could not be asked)"


def camera_setting_problems(
    properties: Dict[str, str], bit_depth: Optional[int]
) -> Tuple[List[str], List[str]]:
    """``(fatal, advisory)`` problems with the camera as it is set.

    Fatal: the frames cannot be compared with each other at all (auto gain or
    auto exposure on). Advisory: the counts are usable for finding a palette
    but not for a quantitative acquisition (gamma on, 8-bit frames).
    """
    fatal: List[str] = []
    advisory: List[str] = []
    lowered = {name: str(value).strip().lower() for name, value in properties.items()}

    for name, value in lowered.items():
        key = name.lower()
        if "auto" in key and ("gain" in key or "exposure" in key) and value not in _OFF_VALUES:
            what = "gain" if "gain" in key else "exposure"
            fatal.append(
                f"{name} is {properties[name]}: the camera changes its own {what} between frames, "
                f"so no two intensities are comparable and the search settles wherever the camera "
                f"steers it. Set {name} to Off in Micro-Manager."
            )

    gamma_enabled = [n for n in lowered if "gamma" in n.lower() and "enable" in n.lower()]
    if gamma_enabled:
        for name in gamma_enabled:
            if lowered[name] in _ON_VALUES:
                advisory.append(
                    f"{name} is {properties[name]}: the camera applies a gamma curve, so counts are "
                    "not proportional to light. The Stokes inversion needs a linear camera. "
                    f"Set {name} to 0 (off) in Micro-Manager."
                )
    else:
        for name in lowered:
            if name.lower() == "gamma":
                try:
                    gamma = float(lowered[name])
                except ValueError:
                    continue
                if abs(gamma - 1.0) > 1e-3:
                    advisory.append(
                        f"{name} is {properties[name]}: the camera applies a gamma curve, so counts "
                        "are not proportional to light. The Stokes inversion needs a linear camera. "
                        "Set it to 1.0 in Micro-Manager."
                    )

    if bit_depth is not None and bit_depth <= 8:
        advisory.append(
            f"The camera is delivering {bit_depth}-bit frames. The swing states differ from "
            "extinction by about 1 percent of the open intensity, which 8 bits resolve to a "
            "couple of counts; retardance from such data is quantised. Select a 12- or 16-bit "
            "pixel format (and the deepest ADC the camera offers) in Micro-Manager, then "
            "re-measure the black level in that format."
        )
    return fatal, advisory


def black_level_from_exposure_series(exposures_ms, means):
    """The camera offset as the intercept of mean counts against exposure.

    Light in the frame scales with exposure; the camera's offset does not. At a
    fixed LC setting (extinction, which never clips), a straight-line fit of mean
    counts on exposure therefore has the offset as its intercept -- the black
    level without blocking the lamp, which this scope cannot do. Dark current
    scales with exposure too and lands in the slope, not the intercept.

    Returns ``{"black_level", "slope_per_ms", "r_squared", "residual_rms",
    "exposures_ms", "means"}``, or None with fewer than three points or no
    spread in exposure. ``r_squared`` doubles as a linearity check: a camera
    applying gamma, or adjusting its own gain, does not give a straight line.
    """
    import numpy as np

    x = np.asarray(exposures_ms, dtype=np.float64)
    y = np.asarray(means, dtype=np.float64)
    if x.size < 3 or x.size != y.size or np.ptp(x) <= 0:
        return None
    slope, intercept = np.polyfit(x, y, 1)
    fit = intercept + slope * x
    ss_res = float(np.sum((y - fit) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return {
        "black_level": round(float(intercept), 2),
        "slope_per_ms": round(float(slope), 4),
        "r_squared": round(r2, 5),
        "residual_rms": round(float(np.sqrt(ss_res / x.size)), 3),
        "exposures_ms": [round(float(v), 3) for v in x],
        "means": [round(float(v), 3) for v in y],
    }
