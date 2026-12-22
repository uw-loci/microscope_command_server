"""Values the client always sends have no server-side default.

The polarizer calibration exposure, the SIFT minimum pixel size and the starting exposure
of the adaptive background search are chosen by the user in QPSC and sent with every
request. The server used to fill in 10 ms, 1.0 um and 100 ms when they were absent, so a
malformed request ran with a value nobody chose. It now refuses and names the argument.
"""

import inspect

import numpy as np
import pytest
import tifffile

from microscope_command_server.acquisition import workflow
from microscope_command_server.server.handlers import calibration, system
from microscope_command_server.server.protocol import END_MARKER


class FakeConn:
    def __init__(self, message):
        self.incoming = (message + END_MARKER).encode("utf-8")
        self.sent = b""

    def recv(self, n):
        chunk, self.incoming = self.incoming[:n], self.incoming[n:]
        return chunk

    def sendall(self, data):
        self.sent += data

    def settimeout(self, value):
        pass

    def gettimeout(self):
        return None


class Untouchable:
    def __getattr__(self, name):
        raise AssertionError(f"hardware.{name} used by a refused request")


def test_polarizer_calibration_without_an_exposure_is_refused(tmp_path):
    conn = FakeConn(f"--yaml {tmp_path}/c.yml --output {tmp_path} --start 0 --end 10 --step 5")
    calibration.handle_polcal(conn, ("127.0.0.1", 1), Untouchable(), None)
    assert conn.sent.startswith(b"FAILED:"), conn.sent[:120]
    assert b"--exposure" in conn.sent


def test_sift_image_match_without_a_minimum_pixel_size_is_refused(tmp_path):
    for name in ("a.tif", "b.tif"):
        tifffile.imwrite(str(tmp_path / name), np.zeros((32, 32), np.uint8))
    conn = FakeConn(
        f"--image-a {tmp_path}/a.tif --image-b {tmp_path}/b.tif "
        "--pixel-size-a 0.5 --pixel-size-b 0.5"
    )
    system.handle_siftim(conn, ("127.0.0.1", 1), Untouchable(), None)
    assert conn.sent.startswith(b"FAILED:"), conn.sent[:160]
    assert b"--min-px" in conn.sent


def test_sift_alignment_names_the_minimum_pixel_size_with_the_other_two():
    source = inspect.getsource(system.handle_siftal)
    assert '"--min-px"' in source and 'params.get("min_px", 1.0)' not in source


@pytest.mark.parametrize(
    "function",
    [
        workflow.acquire_background_with_target_intensity,
        workflow.acquire_background_with_biref_matching,
    ],
)
def test_the_adaptive_background_search_has_no_default_starting_exposure(function):
    parameter = inspect.signature(function).parameters["initial_exposure_ms"]
    assert parameter.default is inspect.Parameter.empty
