"""A hardware call that does not return is reported, not left silent."""

import logging
import time

from microscope_command_server.server.stuck_call import report_if_stuck


def test_a_call_still_running_is_reported_once(caplog):
    with caplog.at_level(logging.ERROR), report_if_stuck("stopping the camera", after_s=0.05):
        time.sleep(0.25)
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1
    assert "has not returned from stopping the camera" in errors[0].getMessage()
    assert "restart Micro-Manager or the hardware" in errors[0].getMessage()


def test_a_call_that_returns_in_time_logs_nothing(caplog):
    with caplog.at_level(logging.ERROR), report_if_stuck("stopping the camera", after_s=0.5):
        pass
    time.sleep(0.7)
    assert not caplog.records


def test_the_camera_stop_and_start_are_watched():
    from pathlib import Path

    from microscope_command_server.server.handlers import live

    source = Path(live.__file__).read_text()
    for call in ("stop_continuous_acquisition", "start_continuous_acquisition"):
        watched = f"            hardware.{call}()\n"
        assert source.count(watched) == 1, call
        at = source.index(watched)
        assert "with report_if_stuck(" in source[at - 160 : at]
        assert f"\n        hardware.{call}()" not in source, "an unwatched call"
