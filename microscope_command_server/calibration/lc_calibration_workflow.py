"""Running an LC-PolScope calibration on the microscope.

A thin orchestrator, in the shape ``sunburst_workflow`` established: hardware
and config are injected, artifacts are written to an output folder, and a plain
dict comes back on every path including failure. Nothing here decides how to
search -- that is the library's job.
"""

from __future__ import annotations

import contextlib
import json
import logging
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import numpy as np

logger = logging.getLogger(__name__)

#: Used only when the microscope YAML declares no wavelength, and always with
#: a warning. 546 nm is what OpenPolScope persists in its own registry entry
#: (ps.acq.MeadowlarkLC.wavelength) for this instrument, and what its device
#: adapter converts waves to volts at. The lamp filter was read on 2026-10-13:
#: a Semrock FF01-549/15, so the LC-PolScope's YAML says 549 and this default
#: is only ever a placeholder for a YAML that says nothing.
DEFAULT_WAVELENGTH_NM = 546.0


def _adapter_wavelength_property(device_properties: Dict[str, str]) -> Optional[str]:
    """The name of the LC adapter's wavelength property, or None if it has none."""
    for name in device_properties:
        if "wavelength" in name.lower():
            return name
    return None


#: How close the adapter's wavelength must read back to the one written, in nm.
ADAPTER_WAVELENGTH_TOLERANCE_NM = 0.05


def _adapter_wavelength_nm(device_properties: Dict[str, str]) -> Optional[float]:
    """The LC adapter's own wavelength setting, in nm, if it exposes one.

    Matched by name rather than hard-coded: the MeadowlarkLC adapter calls it
    "Wavelength", other adapters may not, and a missing property is simply
    "unknown", not an error.
    """
    for name, value in device_properties.items():
        if "wavelength" in name.lower():
            try:
                return float(value)
            except (TypeError, ValueError):
                return None
    return None


DEFAULT_SETTLE_MS = 50.0

#: The brightest frame of the extinction grid must average at least this
#: fraction of the camera's full scale, or the run is refused as too dark. A
#: tenth: the grid visits settings far from extinction, which at any usable
#: exposure are far brighter than the swing states, so a field that cannot
#: reach a tenth of full scale anywhere has nothing for the search to see.
#: The two first rig runs peaked at 16.7 counts (2026-10-12 and -13).
MIN_GRID_PEAK_FRACTION = 0.10

#: The swing contrast -- brightest swing state minus extinction -- is what the
#: palette is resolved from, and by design it is small: sin^2(pi * 0.03) is
#: 0.9% of the open intensity. Under a hundredth of full scale the search is
#: resolving a few counts, and the palette is noise with a straight face.
MIN_SWING_CONTRAST_FRACTION = 0.01
#: A state with more than this fraction of its pixels at the top of the range
#: has a mean biased low, and the search converges on the wrong place.
MAX_STATE_SATURATED_FRACTION = 0.001
#: Headroom when suggesting the longest usable exposure: the brightest pixel
#: of the brightest state should land here, not at full scale.
EXPOSURE_HEADROOM_FRACTION = 0.9


def _acquisition_exposure_ms(settings_yaml, modality: str, warnings: list) -> Optional[float]:
    """The one exposure the acquisition's states share, from the YAML, or None.

    The states must share an exposure (the Stokes inversion treats them as one
    radiometric scale), so a set of channels that disagree is reported and
    nothing is projected onto it.
    """
    channels = ((settings_yaml or {}).get("modalities", {}).get(modality, {}) or {}).get("channels")
    if not isinstance(channels, list):
        return None
    values = set()
    for channel in channels:
        if isinstance(channel, dict) and channel.get("exposure_ms") is not None:
            try:
                values.add(float(channel["exposure_ms"]))
            except (TypeError, ValueError):
                continue
    if not values:
        return None
    if len(values) > 1:
        warnings.append(
            f"The {modality} channels declare different exposures ({sorted(values)} ms). The five "
            "states must share one exposure or the Stokes inversion is biased; nothing was "
            "projected onto the acquisition exposure."
        )
        return None
    return values.pop()


def _write_state_histograms(path: Path, states: Dict[str, dict], black_level, full_scale) -> None:
    """One log-scale histogram per state, so a human can tell a dim lamp from a
    closed diaphragm or a slide left in the beam -- which a frame mean cannot."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = max(1, len(states))
    fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 3.0), squeeze=False)
    for ax, (state, stats) in zip(axes[0], states.items()):
        hist = stats["histogram"]
        top = stats["histogram_top"]
        edges = np.linspace(0.0, top, len(hist) + 1)
        ax.stairs(np.maximum(hist, 0.5), edges, fill=True, color="0.6")
        ax.set_yscale("log")
        ax.axvline(stats["mean"], color="C0", lw=1.2, label=f"mean {stats['mean']:.1f}")
        if black_level is not None:
            ax.axvline(black_level, color="C3", lw=1.0, ls="--", label=f"black {black_level:.0f}")
        if full_scale is not None:
            ax.set_xlim(0, full_scale)
        saturated = stats.get("saturated_fraction")
        title = state
        if saturated is not None and saturated > 0:
            title += f"  {saturated * 100:.2f}% saturated"
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("counts", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=7, loc="upper right")
    fig.suptitle(
        "LC calibration: final frame of each state (pixel histograms, log scale)", fontsize=9
    )
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


#: Fractions of the calibration exposure the black-level series is taken at, and
#: frames averaged at each. Extinction is the darkest state, so even the full
#: exposure is far from clipping.
BLACK_LEVEL_SERIES_FRACTIONS = (0.25, 0.5, 0.75, 1.0)
BLACK_LEVEL_SERIES_FRAMES = 3
#: Below this the fit is not a straight line, and the camera is not linear.
BLACK_LEVEL_MIN_R_SQUARED = 0.999


def _estimate_black_level(instrument, hardware, result, camera, log) -> Optional[Dict[str, Any]]:
    """Hold the crystals at extinction, snap an exposure series, fit the offset.

    Never fails the calibration: any error is logged and the estimate is absent.
    The exposure is put back to what it was at the start of the series.
    """
    from .camera_checks import black_level_from_exposure_series

    base = camera.get("exposure_ms")
    if not base:
        return None
    extinction = next(iter(result.palette_waves.values()), None)
    if extinction is None:
        return None
    try:
        before = float(hardware.get_exposure())
    except Exception:
        before = float(base)
    exposures, means = [], []
    # The per-frame record is matched one-to-one against the search trace for the
    # per-state saturation check; the series frames are not part of the search.
    frames_before = len(getattr(instrument, "frames", []))
    try:
        instrument.set_retardance("LCA", float(extinction[0]))
        instrument.set_retardance("LCB", float(extinction[1]))
        for fraction in BLACK_LEVEL_SERIES_FRACTIONS:
            ms = float(base) * fraction
            hardware.set_exposure(ms)
            total = 0.0
            for _ in range(BLACK_LEVEL_SERIES_FRAMES):
                total += instrument.measure_intensity()
            exposures.append(ms)
            means.append(total / BLACK_LEVEL_SERIES_FRAMES)
    except Exception as exc:
        log.warning("Black-level exposure series failed: %s", exc)
        return None
    finally:
        if hasattr(instrument, "frames"):
            del instrument.frames[frames_before:]
        try:
            hardware.set_exposure(before)
        except Exception as exc:
            log.error("Could not restore the exposure after the black-level series: %s", exc)
    estimate = black_level_from_exposure_series(exposures, means)
    if estimate is not None:
        log.info(
            "LC calibration black level from an exposure series at extinction: %.1f counts "
            "(R^2 %.5f over %s ms)",
            estimate["black_level"],
            estimate["r_squared"],
            estimate["exposures_ms"],
        )
    return estimate


def _describe_camera(camera: Dict[str, Any]) -> str:
    from .camera_checks import describe_camera

    return describe_camera(camera)


def _palette_readback(instrument, palette_waves, log) -> Dict[str, Dict[str, Any]]:
    """Set each palette state and read back what the adapter reports for it.

    Per state: the commanded waves, the adapter's ``[in waves]`` readback, its
    read-only ``[in nm]`` readback and the drive volts, for both crystals. The
    volts are the point: the palette is in the adapter's waves, which pass
    through its waves-to-volts table, and on the LC-PolScope that table's LC-B
    column is suspected of not fitting the crystal (2026-10-28). Each reading
    that fails is null, never guessed; the whole block is best effort and
    never fails a calibration.
    """
    from .lc_instrument import LC_DEVICE

    nm_property = {"LCA": "Retardance LC-A [in nm]", "LCB": "Retardance LC-B [in nm]"}
    out: Dict[str, Dict[str, Any]] = {}
    for state, values in palette_waves.items():
        lca, lcb = float(values[0]), float(values[1])
        entry: Dict[str, Any] = {"lca_waves_commanded": lca, "lcb_waves_commanded": lcb}
        try:
            instrument.set_retardance("LCA", lca)
            instrument.set_retardance("LCB", lcb)
        except Exception as exc:
            log.warning("Palette readback: could not set %s: %s", state, exc)
            out[state] = entry
            continue
        core = None
        with contextlib.suppress(Exception):
            core = instrument._core()
        for axis, key in (("LCA", "lca"), ("LCB", "lcb")):
            for field, read in (
                ("waves", lambda a=axis: instrument.get_retardance(a)),
                ("volts", lambda a=axis: instrument.get_voltage(a)),
                (
                    "nm",
                    lambda a=axis: float(core.get_property(LC_DEVICE, nm_property[a])),
                ),
            ):
                try:
                    entry[f"{key}_{field}"] = float(read())
                except Exception:
                    entry[f"{key}_{field}"] = None
        out[state] = entry
    if out:
        log.info(
            "LC palette readback (volts): %s",
            ", ".join(f"{s} A={e.get('lca_volts')} B={e.get('lcb_volts')}" for s, e in out.items()),
        )
    return out


def prepare_extinction_hardware(
    hardware,
    settings_yaml: Optional[Dict[str, Any]],
    modality: str,
    log: logging.Logger,
    label: str = "LC calibration",
) -> list:
    """Put the microscope in the extinction state's hardware state before searching.

    The search moves only the crystals; everything else the frames depend on --
    which camera, the lamp, a light-path preset -- is whatever the microscope was
    last left in. A profile switch turns every declared lamp off, and a two-camera
    scope may be on the other camera, so a calibration started straight after one
    measured a dark field, or the wrong camera. This applies what State0 applies
    (its ``mm_setup_presets`` and ``device_properties``, crystals included; the
    search starts from there anyway) and, when every profile of the modality names
    the same detector and it is not the active one, switches to it.

    On the LC-PolScope rig both are no-ops: the lamp is manual, and its one config
    has a profile set for each camera, so the modality names two detectors and the
    calibration runs on whichever camera is active. Returns warnings; never raises.
    """
    notes: list = []
    settings_yaml = settings_yaml or {}
    profiles = settings_yaml.get("acquisition_profiles", {}) or {}
    detectors = {
        p.get("detector")
        for p in profiles.values()
        if isinstance(p, dict) and str(p.get("modality", "")).lower() == modality.lower()
    }
    detectors.discard(None)
    if len(detectors) == 1:
        detector = next(iter(detectors))
        active = getattr(hardware, "_active_detector_id", None)
        if active is not None and detector != active and hasattr(hardware, "set_active_camera"):
            try:
                hardware.set_active_camera(detector)
                log.info("%s: switched to the %s camera, %s", label, modality, detector)
            except Exception as exc:
                notes.append(f"Could not switch to the {modality} camera {detector}: {exc}")

    channels = (settings_yaml.get("modalities", {}).get(modality, {}) or {}).get("channels") or []
    order = (
        (settings_yaml.get("modalities", {}).get(modality, {}) or {}).get("reconstruction") or {}
    ).get("state_order") or ["State0"]
    extinction = next(
        (c for c in channels if isinstance(c, dict) and c.get("id") == order[0]), None
    )
    if extinction is None:
        return notes
    try:
        from microscope_command_server.acquisition.workflow import apply_channel_hardware_state

        apply_channel_hardware_state(hardware, extinction, log)
        log.info("%s: applied %s's hardware state first", label, order[0])
    except Exception as exc:
        notes.append(f"{label}: could not apply {order[0]}'s hardware state first: {exc}")
    return notes


def run_lc_calibration(
    hardware,
    settings_yaml: Optional[Dict[str, Any]] = None,
    *,
    output_folder: str,
    modality: str = "lcpolscope",
    swing_waves: Optional[float] = None,
    scheme: Optional[str] = None,
    wavelength_nm: Optional[float] = None,
    black_level: Optional[float] = None,
    exposure_ms: Optional[float] = None,
    strategy: str = "single_pass",
    roi_fraction: Optional[float] = None,
    lc_control_mode: Optional[str] = None,
    progress_callback: Optional[Callable[[int, int, str, str], None]] = None,
    should_abort: Optional[Callable[[], bool]] = None,
    logger_: Optional[logging.Logger] = None,
) -> Dict[str, Any]:
    """Calibrate the liquid crystals and write the result.

    Every parameter left as ``None`` is taken from
    ``modalities.<modality>.reconstruction`` in the microscope YAML, so the
    calibration and the acquisition cannot drift apart. ``exposure_ms`` is the
    exception: ``None`` means "whatever Micro-Manager is set to", and either
    way the exposure used is recorded in the result, with the camera's bit
    depth and pixel format, because a frame mean in counts is unreadable
    without them. ``roi_fraction`` (0 to 1, exclusive) measures through the
    central fraction of the field, a camera ROI where the core allows one and
    a software crop otherwise, so junk at the sensor's edges stays out of the
    means; the whole field is used when it is ``None``.

    Returns
    -------
    dict
        Always. ``success`` says whether a palette was produced; ``warnings``
        collects anything the operator should see, including a poor extinction
        ratio -- which is reported, never treated as a failure.
    """
    log = logger_ or logger
    warnings: list = []
    out = Path(output_folder)

    def fail(message: str) -> Dict[str, Any]:
        log.error("LC calibration failed: %s", message)
        return {"success": False, "error": message, "warnings": warnings, "output_folder": str(out)}

    try:
        from polscope_library.calibration import (
            CalibrationSettings,
            InsufficientSignalError,
            calibrate,
            moves_for,
        )
    except ImportError as exc:
        return fail(f"polscope_library is not installed: {exc}")

    from .camera_checks import camera_setting_problems
    from .lc_instrument import LC_DEVICE, RETARDANCE_PROPERTY, MicroManagerLC

    recon = ((settings_yaml or {}).get("modalities", {}).get(modality, {}) or {}).get(
        "reconstruction", {}
    ) or {}
    swing_waves = float(swing_waves if swing_waves is not None else recon.get("swing_waves", 0.03))
    scheme = scheme or recon.get("scheme", "5-State")

    # Wavelength is a pure scale on reported retardance, so a wrong one is
    # invisible -- the maps look right and are uniformly off. It is also the
    # value we are least sure of on this instrument. So a fallback is used
    # loudly and recorded, never applied in silence: if the calibration is
    # later compared against an acquisition, the two must have agreed, and a
    # silent default is exactly how they would not.
    if wavelength_nm is not None:
        wavelength_nm = float(wavelength_nm)
        wavelength_source = "request"
    elif recon.get("wavelength_nm") is not None:
        wavelength_nm = float(recon["wavelength_nm"])
        wavelength_source = "config"
    else:
        wavelength_nm = float(DEFAULT_WAVELENGTH_NM)
        wavelength_source = "fallback"
        warnings.append(
            f"modalities.{modality}.reconstruction.wavelength_nm is not set; falling back to "
            f"{DEFAULT_WAVELENGTH_NM} nm. Retardance is reported in nanometres by scaling with "
            "this value, so if the acquisition uses a different one the two will disagree by "
            "that ratio with nothing to show for it. Set it in the microscope YAML."
        )
    # Black level: the request, else the YAML, else the library measures one or
    # assumes 0. The YAML value is the camera's own offset in counts (on the
    # LC-PolScope it is OpenPolScope's stored 103, measured at 102 in its
    # data), so it is a number; "assumed 0" is not, and it overstates the
    # extinction ratio by about 10 percent per 50 counts. The first rig run
    # (2026-10-12) reported "0.0 (assumed)" with 103 sitting in the YAML. A
    # YAML 0 means "no clamp" to the reconstruction, not a measurement, so it
    # is not used here.
    if black_level is not None:
        black_level = float(black_level)
        black_level_origin: Optional[str] = "request"
    elif recon.get("black_level"):
        black_level = float(recon["black_level"])
        black_level_origin = f"config: modalities.{modality}.reconstruction.black_level"
    else:
        black_level_origin = None

    mode = lc_control_mode or recon.get("lc_control_mode", "MM-Retardance")

    if mode == "MM-Voltage":
        # Deliberately refused rather than silently falling back: the operator
        # asked for voltage control, and quietly giving them retardance
        # control would produce a working calibration stored the wrong way.
        return fail(
            "MM-Voltage needs a retardance/voltage curve, which is not wired up yet. "
            "Set lc_control_mode: MM-Retardance to calibrate now -- the device adapter "
            "does the conversion, and the resulting palette is equally valid."
        )

    warnings.extend(prepare_extinction_hardware(hardware, settings_yaml, modality, log))

    try:
        instrument = MicroManagerLC(
            hardware, mode=mode, settle_ms=recon.get("lc_settle_ms", DEFAULT_SETTLE_MS)
        )
    except Exception as exc:
        return fail(f"could not reach the liquid crystals: {exc}")

    roi = instrument.apply_roi(roi_fraction)
    if roi.get("mode") == "software":
        warnings.append(
            f"The camera ROI could not be set ({roi.get('reason')}); every frame was cropped to "
            f"the central {roi['fraction'] * 100:.0f}% in software instead, which keeps the edges "
            "out of the means but does not shorten the readout."
        )

    # The adapter converts the palette's waves to volts at ITS wavelength. If
    # that is not the reconstruction wavelength, the swing the crystals apply
    # is swing * adapter / reconstruction waves, and every retardance comes
    # out scaled by the same ratio with nothing to show for it. Recorded, and
    # a disagreement is said out loud; it is not corrected here because the
    # right fix is to make the two agree once the filter is identified.
    lc_device_properties = instrument.device_snapshot()
    lc_wavelength_property = _adapter_wavelength_property(lc_device_properties)
    lc_adapter_wavelength_before_nm = _adapter_wavelength_nm(lc_device_properties)
    # Put the adapter at the reconstruction wavelength BEFORE measuring. The
    # MeadowlarkLC adapter converts the palette's waves to volts at its own
    # Wavelength property, which on the LC-PolScope sits at OpenPolScope's 546
    # while the lamp filter is a 549/15 (identified 2026-10-13); the swing it
    # applied was then 0.02984 waves at 549, not 0.03. The value is set every
    # run because Micro-Manager restarts and OpenPolScope both put it back.
    # A write that does not take is a failure, not a warning: the palette
    # would be measured at one wavelength and labelled with another.
    if lc_wavelength_property is not None and (
        lc_adapter_wavelength_before_nm is None
        or abs(lc_adapter_wavelength_before_nm - wavelength_nm) > ADAPTER_WAVELENGTH_TOLERANCE_NM
    ):
        try:
            core = hardware.core
            core.set_property(LC_DEVICE, lc_wavelength_property, f"{wavelength_nm:g}")
            try:
                core.wait_for_device(LC_DEVICE)
            except Exception as exc:  # not fatal; the readback below decides
                log.debug("wait_for_device(%s) failed: %s", LC_DEVICE, exc)
            read_back = float(core.get_property(LC_DEVICE, lc_wavelength_property))
        except Exception as exc:
            return fail(
                f"could not set {LC_DEVICE} '{lc_wavelength_property}' to {wavelength_nm:g} nm "
                f"(it was {lc_adapter_wavelength_before_nm}): {exc}. Set it by hand in "
                "Micro-Manager's Device Property Browser, or make "
                f"modalities.{modality}.reconstruction.wavelength_nm match the adapter."
            )
        if abs(read_back - wavelength_nm) > ADAPTER_WAVELENGTH_TOLERANCE_NM:
            return fail(
                f"{LC_DEVICE} '{lc_wavelength_property}' was written as {wavelength_nm:g} nm but "
                f"reads back {read_back:g} nm, so the adapter did not accept it. The palette would "
                "be measured at one wavelength and labelled with another. Set it by hand in "
                "Micro-Manager's Device Property Browser, or make "
                f"modalities.{modality}.reconstruction.wavelength_nm match the adapter."
            )
        log.info(
            "LC adapter %s '%s' set from %s to %g nm (the reconstruction wavelength)",
            LC_DEVICE,
            lc_wavelength_property,
            lc_adapter_wavelength_before_nm,
            read_back,
        )
        lc_device_properties = instrument.device_snapshot()
    lc_adapter_wavelength_nm = _adapter_wavelength_nm(lc_device_properties)
    if lc_adapter_wavelength_nm is not None and abs(lc_adapter_wavelength_nm - wavelength_nm) > 0.5:
        warnings.append(
            f"The LC adapter converts waves to volts at {lc_adapter_wavelength_nm:g} nm but the "
            f"reconstruction wavelength is {wavelength_nm:g} nm. The palette is reproducible "
            "either way, but the swing the crystals apply is then "
            f"{swing_waves * lc_adapter_wavelength_nm / wavelength_nm:.5f} waves at the "
            f"reconstruction wavelength instead of {swing_waves:g}, a "
            f"{abs(lc_adapter_wavelength_nm / wavelength_nm - 1) * 100:.2f} percent retardance "
            "scale error. Set the adapter wavelength and modalities.lcpolscope.reconstruction."
            "wavelength_nm to the same value."
        )

    # Exposure: set when asked, and always recorded. The calibration measures
    # whole-frame means in raw counts; without the exposure and the pixel
    # format those numbers cannot be read later, and the first two rig runs
    # (frame means of 1 to 17 counts) could not be diagnosed for exactly that
    # reason. The previous exposure is restored on every exit path so a
    # calibration never leaves the camera where the acquisition did not set it.
    restore_exposure_ms: Optional[float] = None
    if exposure_ms is not None:
        try:
            from .camera_checks import confirm_exposure

            restore_exposure_ms = float(hardware.get_exposure())
            hardware.set_exposure(float(exposure_ms))
            confirm_exposure(hardware, float(exposure_ms), "the LC calibration")
        except Exception as exc:
            return fail(f"could not set the camera exposure to {exposure_ms:g} ms: {exc}")
        exposure_source = "request"
    else:
        exposure_source = "micro-manager"
    camera, camera_properties = instrument.camera_snapshot()
    camera["exposure_source"] = exposure_source
    full_scale: Optional[float] = None
    bits = camera.get("significant_bits", camera.get("bit_depth"))
    if isinstance(bits, int) and bits > 0:
        full_scale = float(2**bits - 1)
    instrument.full_scale = full_scale
    log.info("LC calibration camera: %s", _describe_camera(camera))
    if full_scale is None:
        warnings.append(
            "The camera did not report its bit depth, so the calibration could not check that "
            "the field is bright enough; read the frame means against the pixel format by hand."
        )

    def restore_exposure() -> None:
        # The camera is left as the acquisition expects it: whole field, its exposure.
        instrument.restore_roi()
        if restore_exposure_ms is None:
            return
        try:
            hardware.set_exposure(restore_exposure_ms)
        except Exception as exc:
            log.error(
                "Could not restore the camera exposure to %g ms: %s", restore_exposure_ms, exc
            )

    # A camera that adjusts its own gain or exposure between frames makes the
    # search meaningless: every state settles where the camera's target puts
    # it (2026-10-16: five states at 173 counts, the auto-gain target). That is
    # refused outright. Gamma and 8-bit frames leave the palette findable but
    # the acquisition quantitative in name only, so they are warned about and
    # mark the result unreliable.
    fatal_camera, advisory_camera = camera_setting_problems(
        camera_properties, camera.get("significant_bits", camera.get("bit_depth"))
    )
    if fatal_camera:
        failure = fail(
            "the camera is not in a state a calibration can measure through. "
            + " ".join(fatal_camera)
            + f" Camera: {_describe_camera(camera)}."
        )
        failure["camera"] = camera
        restore_exposure()
        return failure
    warnings.extend(advisory_camera)
    reliability_issues: list = [
        "camera gamma curve" if "gamma" in w.lower() else "8-bit frames" for w in advisory_camera
    ]

    def report(step: int, total: int, stage: str, message: str) -> None:
        if progress_callback is not None:
            try:
                progress_callback(step, total, stage, message)
            except Exception as exc:  # a failing callback must not kill a run
                log.debug("progress callback raised: %s", exc)

    log.info(
        "LC calibration starting: scheme=%s swing=%s wavelength=%snm mode=%s strategy=%s",
        scheme,
        swing_waves,
        wavelength_nm,
        mode,
        strategy,
    )
    report(0, 1, "calibrate", f"{scheme} at swing {swing_waves} waves")

    started = time.time()
    try:
        result = calibrate(
            instrument,
            CalibrationSettings(
                swing_waves=swing_waves,
                scheme=scheme,
                wavelength_nm=wavelength_nm,
                black_level=black_level,
                min_grid_peak=(
                    MIN_GRID_PEAK_FRACTION * full_scale if full_scale is not None else None
                ),
            ),
            strategy=strategy,
        )
    except InsufficientSignalError as exc:
        # Not a crash: the search was stopped on purpose, with the camera state
        # it was stopped under, because that state is the thing to change.
        failure = fail(f"{exc} Camera: {_describe_camera(camera)}.")
        failure["camera"] = camera
        restore_exposure()
        return failure
    except Exception as exc:
        log.exception("LC calibration raised")
        restore_exposure()
        return fail(str(exc))

    # Each final state as the crystals really sit in it: the volts the adapter
    # drove them at and both of its retardance readbacks. Before the black
    # level, which then puts the crystals back at extinction itself.
    palette_readback = _palette_readback(instrument, result.palette_waves, log)

    # Black level from an exposure series at extinction (see
    # black_level_from_exposure_series): the offset without blocking the lamp.
    black_level_estimate = _estimate_black_level(instrument, hardware, result, camera, log)
    restore_exposure()

    if should_abort is not None and should_abort():
        return {
            "success": False,
            "aborted": True,
            "error": "cancelled by the operator",
            "warnings": warnings,
            "output_folder": str(out),
        }

    warnings.extend(result.warnings)
    if getattr(instrument, "readback_disagreements", 0):
        warnings.append(
            f"The LC adapter's waves readback disagreed with the value just written "
            f"{instrument.readback_disagreements} times during the search; the written values "
            "were used. On 2026-10-28 LC-B read 0.0719 waves (its 20 V value) while driven at "
            "extinction, which sent the search to the rail."
        )

    # What the camera saw, in one place: the counts the ratio was computed
    # from, against the camera's range. This is the line that says "dark" or
    # "fine" without anyone opening the trace.
    extinction_move = moves_for(result.scheme)[0].name
    grid_points = [p.intensity for p in result.trace if p.state == extinction_move]
    state_values = list(result.intensities.values())
    signal: Dict[str, Any] = {
        "extinction": round(state_values[0], 2) if state_values else None,
        "brightest_state": round(max(state_values), 2) if state_values else None,
        "grid_peak": round(max(grid_points), 2) if grid_points else None,
        "full_scale": full_scale,
        "frame_dtype": instrument.frame_dtype,
        "frame_max_seen": instrument.frame_max_seen,
    }
    if full_scale and signal["grid_peak"] is not None:
        signal["grid_peak_fraction"] = round(signal["grid_peak"] / full_scale, 4)

    # The final frame of each state, matched to the library's trace: one
    # frame record per measure_intensity call, one trace point per call.
    state_frames: Dict[str, dict] = {}
    if len(instrument.frames) == len(result.trace):
        channel_of = {m.name: m.channel for m in moves_for(result.scheme)}
        for index in range(len(result.trace) - 1, -1, -1):
            channel = channel_of.get(result.trace[index].state)
            if channel is not None and channel not in state_frames:
                state_frames[channel] = instrument.frames[index]
    else:
        log.debug(
            "frame records (%d) and trace points (%d) differ; no per-state frame statistics",
            len(instrument.frames),
            len(result.trace),
        )

    # The two numbers a palette stands or falls on. Leakage is what the
    # extinction ratio divides by; swing contrast is what the search resolved
    # the swing states from. Both in raw counts, both against full scale.
    if state_values:
        extinction = state_values[0]
        brightest = max(state_values)
        leakage = extinction - result.black_level if result.black_level is not None else None
        contrast = brightest - extinction
        signal["extinction_above_black"] = round(leakage, 2) if leakage is not None else None
        signal["swing_contrast"] = round(contrast, 2)
        if full_scale:
            signal["swing_contrast_fraction"] = round(contrast / full_scale, 4)
            if contrast < MIN_SWING_CONTRAST_FRACTION * full_scale:
                reliability_issues.append("swing contrast under 1% of range")
                warnings.append(
                    f"Swing contrast is {contrast:.1f} counts ({contrast / full_scale * 100:.2f}% of "
                    f"the camera's range), under the {MIN_SWING_CONTRAST_FRACTION * 100:.0f}% a "
                    "palette needs to be resolved from signal rather than noise. Raise the "
                    "exposure or the illumination and calibrate again before applying this."
                )
    if state_frames:
        saturated = {
            state: stats["saturated_fraction"]
            for state, stats in state_frames.items()
            if stats.get("saturated_fraction") is not None
        }
        signal["state_saturated_fraction"] = {k: round(v, 5) for k, v in saturated.items()}
        signal["state_brightest_pixel"] = {k: stats["max"] for k, stats in state_frames.items()}
        clipped = [k for k, v in saturated.items() if v > MAX_STATE_SATURATED_FRACTION]
        if clipped:
            worst = max(clipped, key=lambda k: saturated[k])
            reliability_issues.append(f"{', '.join(clipped)} clipped")
            warnings.append(
                f"{', '.join(clipped)} had pixels at the top of the camera's range "
                f"({saturated[worst] * 100:.2f}% in {worst}). A clipped state's mean is biased low "
                "and the search converges on the wrong setting. Lower the exposure and calibrate "
                "again."
            )

    # The palette does not depend on exposure, but the acquisition does, and
    # it runs at the YAML's exposure, not this one. Scale the counts there.
    acquisition_exposure = _acquisition_exposure_ms(settings_yaml, modality, warnings)
    signal["acquisition_exposure_ms"] = acquisition_exposure
    calibration_exposure = camera.get("exposure_ms")
    if (
        acquisition_exposure
        and calibration_exposure
        and full_scale
        and state_values
        and signal.get("swing_contrast") is not None
    ):
        factor = acquisition_exposure / calibration_exposure
        projected_contrast = signal["swing_contrast"] * factor
        signal["projected_swing_contrast"] = round(projected_contrast, 2)
        brightest_pixel = max(
            (stats["max"] for stats in state_frames.values()), default=max(state_values)
        )
        signal["projected_brightest_pixel"] = round(brightest_pixel * factor, 1)
        low = high = None
        if signal["swing_contrast"] > 0:
            low = (
                calibration_exposure
                * MIN_SWING_CONTRAST_FRACTION
                * full_scale
                / signal["swing_contrast"]
            )
        if brightest_pixel > 0:
            high = calibration_exposure * EXPOSURE_HEADROOM_FRACTION * full_scale / brightest_pixel
        signal["usable_exposure_ms"] = [
            None if low is None else round(low, 1),
            None if high is None else round(high, 1),
        ]
        if projected_contrast < MIN_SWING_CONTRAST_FRACTION * full_scale:
            warnings.append(
                f"At the acquisition exposure of {acquisition_exposure:g} ms the swing states would "
                f"be {projected_contrast:.1f} counts apart, under {MIN_SWING_CONTRAST_FRACTION * 100:.0f}% "
                f"of the camera's range. The palette is fine; the acquisition would be dark. Set "
                f"modalities.{modality}.channels exposure_ms to at least "
                f"{low:.0f} ms (all states the same)."
                if low is not None
                else f"At the acquisition exposure of {acquisition_exposure:g} ms the swing states "
                f"would be {projected_contrast:.1f} counts apart. The acquisition would be dark."
            )
        elif brightest_pixel * factor >= full_scale:
            warnings.append(
                f"At the acquisition exposure of {acquisition_exposure:g} ms the brightest state "
                f"would reach {brightest_pixel * factor:.0f} counts and clip at {full_scale:g}. Set "
                f"modalities.{modality}.channels exposure_ms to at most {high:.0f} ms."
            )
    if black_level_estimate is not None:
        if black_level_estimate["r_squared"] < BLACK_LEVEL_MIN_R_SQUARED:
            reliability_issues.append("camera response not linear")
            warnings.append(
                f"Counts at extinction are not proportional to exposure (R^2 "
                f"{black_level_estimate['r_squared']:.4f} over "
                f"{black_level_estimate['exposures_ms']} ms): the camera is not linear -- a gamma "
                "curve, or gain changing between frames. Neither the black level estimate nor the "
                "reconstruction can be trusted until it is."
            )
        elif result.black_level is not None and abs(
            black_level_estimate["black_level"] - result.black_level
        ) > max(2.0, 0.02 * abs(black_level_estimate["black_level"])):
            warnings.append(
                f"The black level in use is {result.black_level:g} counts; an exposure series at "
                f"extinction measures {black_level_estimate['black_level']:g} (R^2 "
                f"{black_level_estimate['r_squared']:.5f}). Apply can write the measured value to "
                f"modalities.{modality}.reconstruction.black_level."
            )
    if result.black_level is not None and state_values and result.black_level > state_values[0]:
        # 103 above frames that never exceed 17: the number is not in these
        # units. OpenPolScope recorded its 103 in its own pixel format, and a
        # camera switched to another format (or 8-bit) has a different offset.
        reliability_issues.append("black level above the darkest state")
        warnings.append(
            f"Black level {result.black_level:.1f} is above the darkest state measured "
            f"({state_values[0]:.1f} counts, camera {_describe_camera(camera)}). It cannot be "
            "this camera's offset in these units -- OpenPolScope's 103 was recorded in its own "
            "pixel format -- so the extinction ratio is unmeasurable. Measure the offset in the "
            "current pixel format (a frame with the lamp blocked) and set "
            f"modalities.{modality}.reconstruction.black_level to it."
        )

    payload = {
        "success": True,
        "scheme": result.scheme,
        "swing_waves": result.swing_waves,
        "wavelength_nm": result.wavelength_nm,
        "wavelength_source": wavelength_source,
        "lc_control_mode": mode,
        "strategy": strategy,
        "black_level": result.black_level,
        "black_level_source": black_level_origin or result.black_level_source,
        "extinction_ratio": round(result.extinction_ratio, 2),
        # The ratio's band, unless something about the frames means the ratio
        # cannot be trusted: a clipped state, a black level in the wrong units,
        # a contrast resolved from noise, a camera that is not linear. Then the
        # assessment says so, because "good" with a clipped State1 (2026-10-16,
        # ER 133.8) is the wrong headline for a palette that must not be applied.
        "assessment": "unreliable" if reliability_issues else result.assessment,
        "assessment_by_ratio": result.assessment,
        "reliability_issues": reliability_issues,
        # Retardance in WAVES, (LC-A, LC-B), keyed by the Micro-Manager channel
        # the state becomes. Units are in the key on purpose: this crosses the
        # socket and is written into the microscope YAML by QPSC.
        "palette_waves": {state: list(values) for state, values in result.palette_waves.items()},
        # What QPSC writes the palette to so the acquisition reproduces it.
        # The adapter converts waves to volts; no voltage curve is involved.
        "lc_device": LC_DEVICE,
        "lc_retardance_properties_waves": dict(RETARDANCE_PROPERTY),
        # The adapter wavelength the palette was MEASURED at, and the property
        # that holds it. QPSC's Apply writes this value ahead of each state's
        # retardances, so the acquisition replays the palette at the same
        # waves-to-volts conversion it was found with.
        "lc_adapter_wavelength_nm": lc_adapter_wavelength_nm,
        "lc_adapter_wavelength_before_nm": lc_adapter_wavelength_before_nm,
        "lc_wavelength_property": lc_wavelength_property,
        "calibrated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "state_intensities": result.intensities,
        "exposures": result.exposures,
        "elapsed_s": round(time.time() - started, 1),
        # The camera as the frames were taken, and what the frames held. A
        # frame mean in counts means nothing without the first, and the
        # second is the one-line answer to "was the field bright enough".
        "camera": camera,
        "roi": roi,
        "signal": signal,
        # The camera offset measured from an exposure series at extinction, and
        # how straight the line was. QPSC offers to write it on Apply.
        "black_level_estimate": black_level_estimate,
        "warnings": warnings,
        "output_folder": str(out),
    }

    stamp = time.strftime("%Y%m%d_%H%M%S")
    if state_frames:
        try:
            out.mkdir(parents=True, exist_ok=True)
            histogram_path = out / f"lc_calibration_{stamp}_histograms.png"
            _write_state_histograms(histogram_path, state_frames, result.black_level, full_scale)
            signal["histogram_path"] = str(histogram_path)
        except Exception as exc:
            # A missing picture is not a failed calibration.
            log.warning("Could not write the LC calibration histograms: %s", exc)
    try:
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"lc_calibration_{stamp}.json"
        # The trace is written but kept out of the returned payload: it is one
        # entry per exposure and the socket reply should stay small.
        on_disk = dict(payload)
        # The adapter state the palette was measured against. File only: it
        # is a dozen strings the socket reply does not need.
        on_disk["lc_device_properties"] = lc_device_properties
        on_disk["camera_properties"] = camera_properties
        on_disk["palette_readback"] = palette_readback
        # Volts are present when polscope_library records them (TracePoint
        # lca_volts / lcb_volts) and the adapter answered; null otherwise.
        on_disk["trace"] = [
            {
                "state": p.state,
                "lca_waves": p.lca_waves,
                "lcb_waves": p.lcb_waves,
                "lca_volts": getattr(p, "lca_volts", None),
                "lcb_volts": getattr(p, "lcb_volts", None),
                "intensity": p.intensity,
            }
            for p in result.trace
        ]
        path.write_text(json.dumps(on_disk, indent=1))
        payload["metadata_path"] = str(path)
        log.info("LC calibration written to %s", path)
    except Exception as exc:
        # The calibration itself succeeded; losing the file is worth a warning,
        # not a failure that discards a good palette.
        warnings.append(f"calibration succeeded but could not be written to {out}: {exc}")
        log.error("Could not write LC calibration metadata: %s", exc)

    log.info(
        "LC calibration done: ER %.1f (%s), %d exposures in %.1fs",
        result.extinction_ratio,
        payload["assessment"],
        result.exposures,
        payload["elapsed_s"],
    )
    # The palette and the black level are what the operator acts on, and the
    # dialog that shows them is not a record; the log is.
    log.info(
        "LC calibration black level %.1f (%s); palette_waves=%s",
        result.black_level,
        payload["black_level_source"],
        payload["palette_waves"],
    )
    log.info(
        "LC calibration signal: extinction %s (%s above black), swing contrast %s, grid peak %s of "
        "%s%s; camera %s",
        signal["extinction"],
        signal.get("extinction_above_black"),
        signal.get("swing_contrast"),
        signal["grid_peak"],
        "unknown full scale" if full_scale is None else f"{full_scale:g}",
        (
            f" ({signal['grid_peak_fraction'] * 100:.1f}%)"
            if signal.get("grid_peak_fraction") is not None
            else ""
        ),
        _describe_camera(camera),
    )
    for message in warnings:
        log.warning("LC calibration: %s", message)
    report(
        1,
        1,
        "calibrate",
        f"extinction ratio {result.extinction_ratio:.1f} ({payload['assessment']})",
    )
    return payload
