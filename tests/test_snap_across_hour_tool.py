"""The snap-across-the-hour tool against a fake camera that sticks at a set time."""

import datetime

from microscope_command_server.diagnostics import snap_across_hour as tool

T0 = datetime.datetime(2026, 12, 18, 11, 58, 0)


class Clock:
    def __init__(self, t):
        self.t = t

    def now(self):
        return self.t

    def sleep(self, s):
        self.t += datetime.timedelta(seconds=max(s, 0.0))


class StickyCore:
    """Applies exposures until ``stick_at``, then reads back 9.9977 ms whatever is set."""

    def __init__(self, clock, stick_at=None):
        self.clock, self.stick_at, self.exposure = clock, stick_at, 0.0

    def _stuck(self):
        return self.stick_at is not None and self.clock.now() >= self.stick_at

    def get_camera_device(self):
        return "Flash4"

    def set_exposure(self, ms):
        self.exposure = 9.9977 if self._stuck() else ms

    def wait_for_device(self, label):
        pass

    def snap_image(self):
        self.clock.sleep(0.15)

    def get_tagged_image(self):
        return [100.0, 120.0]

    def get_exposure(self):
        return self.exposure


def test_next_mark_is_noon_or_midnight():
    assert tool.next_mark(T0) == datetime.datetime(2026, 12, 18, 12, 0)
    assert tool.next_mark(T0.replace(hour=12)) == datetime.datetime(2026, 12, 19, 0, 0)


def test_parse_mark_rolls_to_tomorrow():
    assert tool.parse_mark("11:00", T0) == datetime.datetime(2026, 12, 19, 11, 0)
    assert tool.parse_mark("12:00", T0) == datetime.datetime(2026, 12, 18, 12, 0)


def run(core, clock):
    lines = []
    result = tool.run(
        core,
        141.5,
        T0,
        T0 + datetime.timedelta(minutes=5),
        0.5,
        lines.append,
        clock.now,
        clock.sleep,
    )
    return result, lines


def test_clean_run_reports_no_failures():
    clock = Clock(T0)
    (taken, bad, first), lines = run(StickyCore(clock), clock)
    assert taken > 400 and bad == 0 and first is None
    assert "141.5 ms" in lines[0] and "OK" in lines[0]


def test_stuck_exposure_is_counted_from_its_first_snap():
    clock = Clock(T0)
    stick = datetime.datetime(2026, 12, 18, 12, 0, 20)
    (taken, bad, first), lines = run(StickyCore(clock, stick), clock)
    assert first.startswith("12:00:20")
    assert bad > 0 and bad < taken
    assert any("NOT APPLIED" in line for line in lines)
