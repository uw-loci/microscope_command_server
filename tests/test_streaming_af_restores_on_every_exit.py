"""Streaming autofocus puts the camera back on every way out of the handler.

Live was paused and the ROI cropped some 250 lines before the try whose finally restores
them. The two UNAVAILABLE exits in between sent their reply first and restored afterwards, so a
reply to a client that had already gone (sendall raises) left the camera cropped with Live
stopped, as did any error in the pre-flight checks.
"""

import pytest

from microscope_command_server.server.handlers import streaming_focus as sf

from tests.test_streaming_af_live_pause import FULL, FakeCore, FakeStudio
import contextlib


class ScanCore(FakeCore):
    """FakeCore plus what the handler reads before its pre-flight checks."""

    def __init__(self, exposure_ms, running=True):
        super().__init__(running=running)
        self.exposure_ms = exposure_ms
        self.fail_exposure_read = False

    def get_focus_device(self):
        return "ZStage"

    def get_position(self, device):
        return 100.0

    def get_camera_device(self):
        return "FakeCamera"

    def get_exposure(self):
        if self.fail_exposure_read:
            raise KeyboardInterrupt("stands in for an error the pre-flight does not catch")
        return self.exposure_ms


class Connection:
    def __init__(self, fail_on=None):
        self.sent = []
        self.fail_on = fail_on

    def sendall(self, data):
        text = data.decode()
        if self.fail_on and text.startswith(self.fail_on):
            raise BrokenPipeError("client went away")
        self.sent.append(text)


@pytest.fixture
def handler_inputs(monkeypatch):
    monkeypatch.setattr(sf.time, "sleep", lambda s: None)
    monkeypatch.setattr(sf, "read_message_string", lambda conn: "--yaml /nowhere/config.yml")
    monkeypatch.setattr(sf, "_resolve_objective", lambda core, settings, name: ("20x", "test"))
    monkeypatch.setattr(sf, "_load_autofocus_yaml_for_objective", lambda path, objective: {})
    monkeypatch.setattr(sf, "_load_streaming_af_config", lambda path: {"enabled": False})


def run_handler(core, conn):
    studio = FakeStudio(core)
    studio.live().set_live_mode(True)
    hardware = type("Hardware", (), {"core": core, "studio": studio})()
    sf._handle_streaming_focus(conn, ("127.0.0.1", 50001), hardware, {})


def assert_camera_is_back(core):
    assert core.roi_changes, "the handler did crop the ROI"
    assert core.roi == FULL, "the ROI is back at full sensor"
    assert core.live_mode and core.running, "Live is running again"


# An hour of exposure: over the motion-blur budget at any stage speed.
TOO_LONG_MS = 3_600_000.0


def test_unavailable_reply_restores_the_camera(handler_inputs):
    core = ScanCore(exposure_ms=TOO_LONG_MS)
    conn = Connection()

    run_handler(core, conn)

    assert conn.sent and conn.sent[-1].startswith("UNAVAILABLE:")
    assert_camera_is_back(core)


def test_unavailable_reply_to_a_client_that_left_still_restores_the_camera(handler_inputs):
    core = ScanCore(exposure_ms=TOO_LONG_MS)
    conn = Connection(fail_on="UNAVAILABLE")

    with contextlib.suppress(BrokenPipeError):
        run_handler(core, conn)

    assert_camera_is_back(core)


def test_saturated_preflight_reply_to_a_client_that_left_still_restores_the_camera(
    handler_inputs, monkeypatch
):
    import numpy as np

    monkeypatch.setattr(
        sf, "_snap_image_as_numpy", lambda core: np.full((8, 8), 65535, dtype=np.uint16)
    )
    core = ScanCore(exposure_ms=0.01)
    conn = Connection(fail_on="UNAVAILABLE")

    with contextlib.suppress(BrokenPipeError):
        run_handler(core, conn)

    assert_camera_is_back(core)


def test_an_error_between_the_crop_and_the_scan_restores_the_camera(handler_inputs):
    core = ScanCore(exposure_ms=1.0)
    core.fail_exposure_read = True

    with pytest.raises(KeyboardInterrupt):
        run_handler(core, Connection())

    assert_camera_is_back(core)
