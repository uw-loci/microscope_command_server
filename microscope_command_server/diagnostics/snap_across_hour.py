"""Snap the camera continuously across noon or midnight, with nothing else running.

Each snap repeats what an LC-PolScope tile does per image: set the exposure, wait for the
camera, snap, fetch the image, read the exposure back. There is no QPSC, stage, liquid
crystal or autofocus involved, so a failure at the hour points at Micro-Manager, its
camera adapter or the driver, and a clean run points at something else in an acquisition.

Run it with the QPSC server idle (no acquisition, Live off) and Micro-Manager open::

    python -m microscope_command_server.diagnostics.snap_across_hour

By default it waits for the next 12:00 or 00:00, snaps from 2 minutes before it to
3 minutes after, and writes one line per snap to ``snap_across_hour_<time>.txt``.
"""

from __future__ import annotations

import argparse
import datetime
import sys
import time
from typing import Any, Callable

from microscope_command_server.diagnostics.camera_recovery import Check, _first_line, _image_mean


def next_mark(now: datetime.datetime) -> datetime.datetime:
    """The next 12:00 or 00:00 strictly after ``now``."""
    noon = now.replace(hour=12, minute=0, second=0, microsecond=0)
    if now < noon:
        return noon
    return (now + datetime.timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)


def parse_mark(text: str, now: datetime.datetime) -> datetime.datetime:
    """The next time today or tomorrow that matches ``HH:MM``."""
    hour, minute = (int(v) for v in text.split(":"))
    mark = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if mark <= now:
        mark += datetime.timedelta(days=1)
    return mark


def snap_once(core: Any, exposure_ms: float) -> Check:
    """One snap as an LC-PolScope tile takes it, timed and checked."""
    check = Check(requested_ms=exposure_ms)
    try:
        core.set_exposure(exposure_ms)
        core.wait_for_device(core.get_camera_device())
        start = time.monotonic()
        core.snap_image()
        tagged = core.get_tagged_image()
        check.snap_s = time.monotonic() - start
        check.mean = _image_mean(getattr(tagged, "pix", tagged))
        check.readback_ms = float(core.get_exposure())
    except Exception as exc:  # noqa: BLE001 -- every failure is a result here
        check.error = _first_line(exc)
    return check


def run(
    core: Any,
    exposure_ms: float,
    start: datetime.datetime,
    stop: datetime.datetime,
    interval_s: float,
    write: Callable[[str], None],
    now: Callable[[], datetime.datetime] = datetime.datetime.now,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[int, int, str | None]:
    """Snap from ``start`` until ``stop``, writing one line per snap.

    Returns:
        (snaps taken, snaps that failed or read back a different exposure,
        wall time of the first such snap or None).
    """
    while now() < start:
        sleep(min(5.0, (start - now()).total_seconds()))
    taken = bad = 0
    first_bad = None
    while now() < stop:
        stamp = now().strftime("%H:%M:%S.%f")[:-3]
        check = snap_once(core, exposure_ms)
        taken += 1
        if not check.ok:
            bad += 1
            first_bad = first_bad or stamp
        write(f"{stamp}  {check.describe()}")
        sleep(interval_s)
    return taken, bad, first_bad


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--exposure", type=float, default=141.5, help="exposure in ms")
    parser.add_argument("--mark", help="HH:MM to snap across (default: next 12:00 or 00:00)")
    parser.add_argument("--before", type=float, default=2.0, help="minutes before the mark")
    parser.add_argument("--after", type=float, default=3.0, help="minutes after the mark")
    parser.add_argument("--interval", type=float, default=0.5, help="pause between snaps, s")
    parser.add_argument("--out", help="log file (default: snap_across_hour_<time>.txt here)")
    args = parser.parse_args(argv)

    now = datetime.datetime.now()
    mark = parse_mark(args.mark, now) if args.mark else next_mark(now)
    start = max(now, mark - datetime.timedelta(minutes=args.before))
    stop = mark + datetime.timedelta(minutes=args.after)
    out = args.out or f"snap_across_hour_{now:%Y%m%d_%H%M%S}.txt"

    from pycromanager import Core, Studio

    from microscope_control.hardware.mm_info import describe_micromanager, micromanager_install_dirs

    core = Core()
    with open(out, "w", encoding="ascii", errors="replace") as handle:

        def write(line: str) -> None:
            print(line, flush=True)
            handle.write(line + "\n")
            handle.flush()

        write(f"Snap across {mark:%Y-%m-%d %H:%M}: {start:%H:%M:%S} to {stop:%H:%M:%S}")
        write(f"Camera {core.get_camera_device()}, exposure {args.exposure:g} ms")
        for name, value in describe_micromanager(
            core, Studio(), micromanager_install_dirs()
        ).items():
            write(f"  {name}: {value}")
        write(f"Waiting until {start:%H:%M:%S} ...")
        taken, bad, first_bad = run(core, args.exposure, start, stop, args.interval, write)
        if bad:
            write(f"RESULT: {bad} of {taken} snaps failed or read back wrong; first at {first_bad}")
        else:
            write(f"RESULT: all {taken} snaps OK across {mark:%H:%M}")
    print(f"Log written to {out}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
