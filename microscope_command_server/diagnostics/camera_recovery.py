"""Try to bring a stuck camera back without restarting Micro-Manager.

After a device error some cameras stop applying settings: the exposure reads back at an old
value whatever is requested, until Micro-Manager is restarted. This tool connects to the running
Micro-Manager, checks whether the camera is in that state, and tries recovery steps from the
mildest to the most intrusive, checking the camera after each one. It reports the first step
that restored it.

Run it with the QPSC server idle (no acquisition, Live off)::

    python -m microscope_command_server.diagnostics.camera_recovery

Options: ``--force`` runs every step even when the camera is healthy (to rehearse the steps),
``--full-reload CFG`` adds a last step that reloads the whole hardware configuration file.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Callable

REL_TOLERANCE = 0.05
ABS_TOLERANCE_MS = 0.05


@dataclass
class Check:
    """One camera check: an exposure requested, what came back, and a snap."""

    requested_ms: float
    readback_ms: float | None = None
    snap_s: float | None = None
    mean: float | None = None
    error: str | None = None

    @property
    def ok(self) -> bool:
        if self.error is not None or self.readback_ms is None or self.snap_s is None:
            return False
        tolerance = max(REL_TOLERANCE * abs(self.requested_ms), ABS_TOLERANCE_MS)
        return abs(self.readback_ms - self.requested_ms) <= tolerance

    def describe(self) -> str:
        if self.error is not None:
            return f"requested {self.requested_ms:g} ms: ERROR {self.error}"
        mean = "n/a" if self.mean is None else f"{self.mean:.1f}"
        return (
            f"requested {self.requested_ms:g} ms, read back {self.readback_ms:.5g} ms, "
            f"snap took {self.snap_s:.2f} s, image mean {mean}: {'OK' if self.ok else 'NOT APPLIED'}"
        )


@dataclass
class Report:
    """What was tried and what happened."""

    lines: list[str] = field(default_factory=list)
    recovered_by: str | None = None
    healthy_at_start: bool = False

    def say(self, text: str = "") -> None:
        self.lines.append(text)
        print(text, flush=True)


def _first_line(exc: BaseException) -> str:
    text = str(exc).strip().splitlines()
    return text[0] if text else type(exc).__name__


def _names(vector: Any) -> list[str]:
    """Names from a Java string vector, which may not be iterable from Python."""
    try:
        return [str(v) for v in vector]
    except TypeError:
        return [str(vector.get(i)) for i in range(int(vector.size()))]


def _image_mean(image: Any) -> float | None:
    try:
        import numpy as np

        return float(np.asarray(image).mean())
    except Exception:  # noqa: BLE001 -- the mean is informational only
        return None


def check_camera(core: Any, exposures_ms: tuple[float, ...]) -> list[Check]:
    """Set each exposure, read it back and snap once."""
    checks = []
    for requested in exposures_ms:
        check = Check(requested_ms=requested)
        try:
            core.set_exposure(requested)
            core.wait_for_device(core.get_camera_device())
            check.readback_ms = float(core.get_exposure())
            start = time.monotonic()
            core.snap_image()
            check.snap_s = time.monotonic() - start
            check.mean = _image_mean(core.get_image())
        except Exception as exc:  # noqa: BLE001 -- every failure is a result here
            check.error = _first_line(exc)
        checks.append(check)
    return checks


def healthy(checks: list[Check]) -> bool:
    return bool(checks) and all(c.ok for c in checks)


def writable_properties(core: Any, camera: str) -> dict[str, str]:
    """Current values of the camera properties that can be set after initialization."""
    values = {}
    for name in _names(core.get_device_property_names(camera)):
        try:
            if core.is_property_read_only(camera, name) or core.is_property_pre_init(camera, name):
                continue
            values[name] = str(core.get_property(camera, name))
        except Exception:  # noqa: BLE001 -- a property that cannot be read is skipped
            continue
    return values


def pre_init_properties(core: Any, camera: str) -> dict[str, str]:
    values = {}
    for name in _names(core.get_device_property_names(camera)):
        try:
            if core.is_property_pre_init(camera, name):
                values[name] = str(core.get_property(camera, name))
        except Exception:  # noqa: BLE001
            continue
    return values


def _apply(core: Any, camera: str, values: dict[str, str], report: Report) -> None:
    for name, value in values.items():
        try:
            core.set_property(camera, name, value)
        except Exception as exc:  # noqa: BLE001 -- keep going; report what did not take
            report.say(f"      could not set {name} = {value}: {_first_line(exc)}")


def step_stop_and_reset_exposure(core: Any, camera: str, report: Report) -> None:
    """Stop any running sequence and send the exposure again."""
    if core.is_sequence_running():
        core.stop_sequence_acquisition()
        report.say("      stopped a running sequence acquisition")
    core.set_exposure(float(core.get_exposure()))
    core.wait_for_device(camera)


def step_reapply_properties(core: Any, camera: str, report: Report) -> None:
    """Write every settable camera property back with its current value."""
    values = writable_properties(core, camera)
    report.say(f"      re-applying {len(values)} camera properties")
    _apply(core, camera, values, report)
    core.wait_for_device(camera)


def step_reload_camera(core: Any, camera: str, report: Report) -> None:
    """Unload the camera device, load and initialize it again, and restore its settings."""
    library = str(core.get_device_library(camera))
    device_name = str(core.get_device_name(camera))
    pre_init = pre_init_properties(core, camera)
    values = writable_properties(core, camera)
    report.say(f"      unloading {camera} ({library} / {device_name})")
    core.unload_device(camera)
    core.load_device(camera, library, device_name)
    _apply(core, camera, pre_init, report)
    core.initialize_device(camera)
    core.set_camera_device(camera)
    report.say(f"      initialized again; restoring {len(values)} properties")
    _apply(core, camera, values, report)
    core.wait_for_device(camera)


def run(
    core: Any,
    exposures_ms: tuple[float, ...] = (50.0, 100.0),
    force: bool = False,
    full_reload_cfg: str | None = None,
) -> Report:
    """Check the camera, then try recovery steps until one restores it.

    :param core: a pycromanager ``Core`` connected to the running Micro-Manager
    :param exposures_ms: exposures used for each check; at least two different values
    :param force: run every step even when the camera is healthy
    :param full_reload_cfg: hardware configuration file for a last-resort full reload, or None
    :return: the report; ``recovered_by`` names the first step after which the camera was healthy
    """
    report = Report()
    camera = str(core.get_camera_device())
    original_exposure = None
    with contextlib.suppress(Exception):
        original_exposure = float(core.get_exposure())
    report.say(f"Camera: {camera}; exposure now {original_exposure} ms")

    report.say("Before any recovery step:")
    checks = check_camera(core, exposures_ms)
    for c in checks:
        report.say("   " + c.describe())
    report.healthy_at_start = healthy(checks)
    if report.healthy_at_start and not force:
        report.say("The camera applies settings and snaps. Nothing to recover.")
        report.say("Use --force to rehearse the recovery steps on a healthy camera.")
        _restore_exposure(core, original_exposure)
        return report

    steps: list[tuple[str, Callable[[Any, str, Report], None]]] = [
        ("1. stop any sequence and send the exposure again", step_stop_and_reset_exposure),
        ("2. write every camera property back", step_reapply_properties),
        ("3. unload and re-initialize the camera device", step_reload_camera),
    ]
    if full_reload_cfg:

        def step_full_reload(core_: Any, _camera: str, report_: Report) -> None:
            report_.say(f"      reloading every device from {full_reload_cfg}")
            core_.unload_all_devices()
            core_.load_system_configuration(full_reload_cfg)

        steps.append(("4. reload the whole hardware configuration", step_full_reload))

    for title, step in steps:
        report.say("")
        report.say(f"Step {title}")
        try:
            step(core, camera, report)
        except Exception as exc:  # noqa: BLE001 -- a failed step is a result; go on to the next
            report.say(f"      step failed: {_first_line(exc)}")
        checks = check_camera(core, exposures_ms)
        for c in checks:
            report.say("   " + c.describe())
        if healthy(checks) and report.recovered_by is None:
            report.recovered_by = title
            if not force:
                break

    report.say("")
    if report.healthy_at_start:
        report.say(
            "Rehearsal on a healthy camera: see above for any step that left it NOT APPLIED."
        )
    elif report.recovered_by:
        report.say(f"RECOVERED by step {report.recovered_by}")
    else:
        report.say(
            "NOT RECOVERED by any step. Micro-Manager (or the camera) still needs a restart."
        )
    _restore_exposure(core, original_exposure)
    return report


def _restore_exposure(core: Any, exposure_ms: float | None) -> None:
    if exposure_ms is None:
        return
    with contextlib.suppress(Exception):  # best effort
        core.set_exposure(exposure_ms)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--exposures", default="50,100", help="two or more test exposures in ms")
    parser.add_argument("--force", action="store_true", help="run every step even if healthy")
    parser.add_argument(
        "--full-reload", metavar="CFG", help="hardware .cfg for a last-resort reload"
    )
    parser.add_argument("--out", help="report file (default: camera_recovery_<time>.txt here)")
    args = parser.parse_args(argv)
    exposures = tuple(float(v) for v in args.exposures.split(",") if v.strip())
    if len(set(exposures)) < 2:
        parser.error("--exposures needs at least two different values")

    from pycromanager import Core

    core = Core()
    report = run(core, exposures, force=args.force, full_reload_cfg=args.full_reload)
    out = args.out or f"camera_recovery_{datetime.datetime.now():%Y%m%d_%H%M%S}.txt"
    with open(out, "w", encoding="ascii", errors="replace") as handle:
        handle.write("\n".join(report.lines) + "\n")
    print(f"Report written to {out}")
    return 0 if (report.healthy_at_start or report.recovered_by) else 1


if __name__ == "__main__":
    sys.exit(main())
