"""The end-of-run saturation summary counts channel frames, not only polarizer angles.

LC-PolScope 2026-12-04: five SATURATION WARNING lines for one tile (all five states), and the
run ended with "Saturation summary: no saturation detected at any angle".
"""

import logging
from pathlib import Path

import numpy as np
import pytest
from microscope_imageprocessing.saturation import (
    clear_saturation_reference,
    set_saturation_reference,
)

from microscope_command_server.acquisition import workflow as wf

SOURCE = Path(wf.__file__).read_text(encoding="utf-8")


@pytest.fixture(autouse=True)
def clean_reference():
    clear_saturation_reference()
    yield
    clear_saturation_reference()


def _frame(saturated_fraction):
    image = np.full((100, 100), 1000, dtype=np.uint16)
    image.flat[: int(10000 * saturated_fraction)] = 65535
    return image


def test_saturated_states_are_in_the_summary(caplog):
    log = logging.getLogger("sat")
    # The frames are full 16-bit; the limit is 98 % of the camera's full scale.
    set_saturation_reference(significant_bits=16, near_full_scale_fraction=0.98)
    monitor = wf.SaturationMonitor([], logger=log)
    for tile in range(3):
        for state in ("State0", "State4"):
            fraction = 0.02 if tile == 1 else 0.0
            monitor.record_channel(wf._check_saturation(_frame(fraction), state, log), state)
    with caplog.at_level(logging.INFO):
        monitor.log_summary()
    assert "Saturation summary for State0: 1/3 images had saturation >1%, worst: 2.0%" in (
        caplog.text
    )
    assert "Saturation summary for State4: 1/3 images" in caplog.text
    assert "no saturation detected" not in caplog.text


def test_a_clean_channel_run_still_says_so(caplog):
    log = logging.getLogger("sat")
    monitor = wf.SaturationMonitor([], logger=log)
    monitor.record_channel(wf._check_saturation(_frame(0.0), "State0", log), "State0")
    with caplog.at_level(logging.INFO):
        monitor.log_summary()
    assert "no saturation detected at any angle or channel" in caplog.text


def test_every_channel_and_single_image_check_feeds_the_monitor():
    lines = SOURCE.split("\n")
    checks = [
        i
        for i, line in enumerate(lines)
        if "sat_result = _check_saturation(image, " in line and "tile" in line
    ]
    assert len(checks) == 3, "both channel tile paths and the single-image path"
    for i in checks:
        assert "ctx.sat_monitor.record_channel(sat_result, " in lines[i + 1]
