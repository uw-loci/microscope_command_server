"""The camera's exposure is confirmed before an image whose exposure is recorded.

LC-PolScope, 2026-12-04 12:00:16: after a Hamamatsu "Unknown error in the device" the camera
stayed at 9.99771 ms while 141.5 ms was set for every state. 921 tiles of that run, two more
runs, an LC calibration, a background and a 980-tile evening run were taken at 10 ms, and every
record said 141.5 or 118.4 ms.
"""

import logging
from types import SimpleNamespace

import pytest

from microscope_command_server.calibration.camera_checks import (
    ExposureNotApplied,
    confirm_exposure,
)


def _camera(reports):
    return SimpleNamespace(get_exposure=lambda: reports)


def test_a_camera_stuck_at_another_exposure_is_refused():
    with pytest.raises(ExposureNotApplied, match=r"9\.998 ms after being set to 141\.5 ms"):
        confirm_exposure(_camera(9.99771), 141.5, "channel State0")


@pytest.mark.parametrize(
    "requested, reported",
    [(141.5, 141.508), (50.0, 50.0081), (118.4, 118.404), (20.0, 20.0052), (0.07, 0.1)],
)
def test_the_sensor_quantizing_the_exposure_is_accepted(requested, reported):
    confirm_exposure(_camera(reported), requested, "channel State0")


def test_an_unreadable_exposure_does_not_stop_the_run(caplog):
    def broken():
        raise RuntimeError("bridge timeout")

    with caplog.at_level(logging.WARNING):
        confirm_exposure(SimpleNamespace(get_exposure=broken), 141.5, "channel State0")
    assert "Could not read back the camera exposure" in caplog.text


class TestChannelBackgroundAtTheWrongExposure:
    def test_the_background_is_refused_not_saved(self, tmp_path):
        from tests.test_lcpolscope_background import TestCollector

        helper = TestCollector()
        hw = helper._hardware()
        hw.get_exposure = lambda: 9.99771  # the channels ask for 50 ms
        with pytest.raises(ExposureNotApplied, match="background of channel State0"):
            helper._collect(tmp_path, hw, frames=2)
        assert not list(tmp_path.glob("State*.tif"))


class TestTheRecordedExposureIsTheOneTheStatesAreTakenAt:
    """2026-12-05: the run record said "Flash4, 50.0081 ms" (the focus exposure left on the
    camera) for states taken at 118.4 ms, because the camera was read before the state's
    exposure was set."""

    def test_the_background_record_has_the_state_exposure(self, tmp_path):
        import json

        from microscope_command_server.modality.lcpolscope import BACKGROUND_PROVENANCE_FILE
        from tests.test_lcpolscope_background import TestCollector

        pytest.importorskip("tifffile")
        helper = TestCollector()
        hw = helper._hardware()
        camera = {"ms": 141.5}  # what Live left on the camera; the channels ask for 50 ms
        hw.set_exposure = lambda ms: camera.update(ms=ms)
        hw.get_exposure = lambda: camera["ms"]
        helper._collect(tmp_path, hw, frames=2)
        prov = json.loads((tmp_path / BACKGROUND_PROVENANCE_FILE).read_text())
        assert prov["camera"]["exposure_ms"] == 50.0

    @pytest.mark.parametrize(
        "function", ["_acquire_tile_channels_z_outer", "_acquire_tile_channels"]
    )
    def test_a_tile_reads_the_camera_after_setting_the_state_exposure(self, function):
        from pathlib import Path

        from microscope_command_server.acquisition import workflow

        source = Path(workflow.__file__).read_text()
        body = source[source.index(f"def {function}(") :]
        body = body[: body.index("\ndef ")]
        assert body.index("confirm_exposure(hardware, exposure_ms") < body.index(
            "_record_lc_state_readback(ctx, hardware, ch_entry, logger)"
        )
