"""DARKFRM: a dark frame taken with the light blocked by hand."""

import json
import struct
import threading

import numpy as np
import pytest

from microscope_command_server.server.handlers.dark_frame import (
    MAX_FRAMES,
    handle_darkfrm,
    measure_dark_frame,
)


class _Camera:
    """Frames of offset + the frame number, so mean and noise are known."""

    def __init__(self, offset=100.0, shape=(4, 6)):
        self.offset = offset
        self.shape = shape
        self.exposure = 10.0
        self.snaps = []

    def get_exposure(self):
        return self.exposure

    def set_exposure(self, ms):
        self.exposure = ms

    def snap_image(self):
        k = len(self.snaps)
        self.snaps.append(self.exposure)
        return np.full(self.shape, self.offset + k, dtype=np.uint16), {}


def test_mean_and_noise_are_written_and_the_exposure_restored(tmp_path):
    import tifffile

    cam = _Camera()
    stats = measure_dark_frame(cam, tmp_path, 118.4, 5, "Lamp off", stamp="X")
    assert cam.snaps == [118.4] * 5
    assert cam.exposure == 10.0
    assert stats["mean"] == pytest.approx(102.0)
    assert stats["frame_means"] == [100.0, 101.0, 102.0, 103.0, 104.0]
    # 100..104: sample standard deviation sqrt(2.5) at every pixel.
    assert stats["temporal_noise"] == pytest.approx(np.sqrt(2.5), abs=1e-3)
    assert stats["exposure_ms"] == 118.4
    image = tifffile.imread(tmp_path / "dark_lamp_off_X.tif")
    assert image.dtype == np.float32 and image.shape == (4, 6)
    assert json.loads((tmp_path / "dark_lamp_off_X.json").read_text())["label"] == "Lamp off"


def test_the_current_exposure_is_kept_when_none_is_given(tmp_path):
    cam = _Camera()
    measure_dark_frame(cam, tmp_path, 0, 2, "covered", stamp="Y")
    assert cam.snaps == [10.0, 10.0]


def test_the_exposure_is_restored_after_a_failed_snap(tmp_path):
    cam = _Camera()
    cam.snap_image = lambda: (None, {})
    with pytest.raises(RuntimeError):
        measure_dark_frame(cam, tmp_path, 50.0, 3, "covered")
    assert cam.exposure == 10.0


@pytest.mark.parametrize("frames", [0, MAX_FRAMES + 1])
def test_a_bad_frame_count_is_refused(tmp_path, frames):
    with pytest.raises(ValueError):
        measure_dark_frame(_Camera(), tmp_path, 10.0, frames, "covered")


class _Conn:
    def __init__(self, request):
        body = json.dumps(request).encode()
        self.incoming = struct.pack("!I", len(body)) + body
        self.sent = b""

    def recv(self, n):
        chunk, self.incoming = self.incoming[:n], self.incoming[n:]
        return chunk

    def sendall(self, data):
        self.sent += data

    def reply(self):
        (length,) = struct.unpack("!I", self.sent[:4])
        return json.loads(self.sent[4 : 4 + length])


def test_the_handler_replies_with_the_statistics(tmp_path):
    conn = _Conn({"output": str(tmp_path), "exposure_ms": 20, "frames": 3, "label": "covered"})
    handle_darkfrm(conn, None, _Camera(), {})
    reply = conn.reply()
    assert reply["frames"] == 3 and reply["mean"] == pytest.approx(101.0)


def test_the_handler_refuses_during_an_acquisition(tmp_path):
    running = threading.Event()
    thread = threading.Thread(target=running.wait)
    thread.start()
    try:
        conn = _Conn({"output": str(tmp_path), "frames": 3})
        cam = _Camera()
        handle_darkfrm(conn, None, cam, {}, acquisition_thread=thread)
        assert "acquisition is running" in conn.reply()["error"]
        assert cam.snaps == []
    finally:
        running.set()
        thread.join()
