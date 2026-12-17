"""Background correction enabled with method 'none' saves raw tiles, on purpose.

An experienced user may want uncorrected data. 'none' used to stop an angle run at its first
tile (the processing package rejected the name) and, in a Z-stack or time-lapse, loaded the
backgrounds and then logged a failed correction for every image. Now it means: nothing is
loaded or divided, the log and acquisition_metadata.json say the tiles are uncorrected.
LC-PolScope is unchanged: its background goes into the reconstruction.
"""

import json
import logging
import struct
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile

from microscope_command_server.acquisition import stack_timelapse
from microscope_command_server.acquisition import workflow as workflow_mod
from microscope_command_server.server.handlers import live
from microscope_command_server.server.protocol import END_MARKER

RAW_VALUE = 100


class FakeHardware:
    def __init__(self):
        self.z = 10.0

    def get_current_position(self):
        return SimpleNamespace(x=0.0, y=0.0, z=self.z)

    def move_to_position(self, position):
        if getattr(position, "z", None) is not None:
            self.z = position.z

    def get_z_position(self):
        return self.z

    def snap_image(self):
        return np.full((8, 8), RAW_VALUE, dtype=np.uint16), {}

    def get_live_frame(self):
        return np.full((4, 6), RAW_VALUE, dtype=np.uint16), {}

    def get_rotation_position(self):
        return 0.0


@pytest.fixture
def loader_calls(monkeypatch):
    """Record how the stack paths ask for backgrounds; hand back one that would halve the image."""
    calls = []

    def fake_loader(enabled, background_folder, angles):
        calls.append(enabled)
        if not enabled:
            return {}, {}
        background = np.full((8, 8), 2 * RAW_VALUE, np.uint16)
        return dict.fromkeys(angles, background), dict.fromkeys(angles, 1.0)

    monkeypatch.setattr(stack_timelapse, "_load_background_images_for_angles", fake_loader)
    return calls


def _messages(caplog, level):
    return [r.getMessage() for r in caplog.records if r.levelno == level]


def _assert_raw_run(caplog, loader_calls, files):
    assert loader_calls == [False], "no background is loaded for a raw run"
    warnings = _messages(caplog, logging.WARNING)
    assert sum("saved raw" in w and "'none'" in w for w in warnings) == 1, warnings
    assert not any("Background correction failed" in w for w in warnings), warnings
    for name in files:
        assert np.all(tifffile.imread(name) == RAW_VALUE)


def test_z_stack_with_none_saves_raw_and_says_so(tmp_path, caplog, loader_calls):
    with caplog.at_level(logging.INFO):
        result = stack_timelapse.acquire_z_stack(
            FakeHardware(),
            str(tmp_path / "out"),
            z_start=9.0,
            z_end=10.0,
            z_step=1.0,
            background_correction_enabled=True,
            background_folder=str(tmp_path),
            background_correction_method="none",
        )
    _assert_raw_run(caplog, loader_calls, result["files"])
    assert result["background_correction"] == "none (raw tiles)"


def test_time_lapse_with_none_saves_raw_and_says_so(tmp_path, caplog, loader_calls):
    with caplog.at_level(logging.INFO):
        result = stack_timelapse.acquire_time_lapse(
            FakeHardware(),
            str(tmp_path / "out"),
            n_timepoints=2,
            interval_seconds=0.0,
            background_correction_enabled=True,
            background_folder=str(tmp_path),
            background_correction_method="none",
        )
    _assert_raw_run(caplog, loader_calls, result["files"])
    assert result["background_correction"] == "none (raw tiles)"


def test_z_stack_with_divide_still_loads_and_divides(tmp_path, loader_calls):
    result = stack_timelapse.acquire_z_stack(
        FakeHardware(),
        str(tmp_path / "out"),
        z_start=9.0,
        z_end=9.0,
        z_step=1.0,
        background_correction_enabled=True,
        background_folder=str(tmp_path),
        background_correction_method="divide",
    )
    assert loader_calls == [True]
    assert result["background_correction"] == "divide"


@pytest.mark.parametrize(
    "enabled, method, modality, expected",
    [
        (True, "none", "brightfield", True),
        (True, "none", "ppm", True),
        (True, "none", "fluorescence", True),
        (True, "none", "lcpolscope", False),
        (True, "divide", "ppm", False),
        (True, None, "ppm", False),
        (False, "none", "ppm", False),
    ],
)
def test_raw_is_requested_only_by_enabled_none_outside_lcpolscope(
    enabled, method, modality, expected
):
    from microscope_command_server.acquisition.flatfield import raw_tiles_requested

    assert raw_tiles_requested(enabled, method, modality) is expected


@pytest.mark.parametrize("method", ["None", "NONE", "raw", "subtract"])
def test_other_spellings_are_still_refused(method):
    from microscope_command_server.acquisition.flatfield import (
        refuse_unavailable_background_method,
    )

    with pytest.raises(ValueError, match="Acquisition refused"):
        refuse_unavailable_background_method(True, method)


def test_tile_acquisition_decides_raw_before_any_background_is_loaded():
    import inspect

    source = inspect.getsource(workflow_mod._prepare_acquisition)
    refused = source.index("refuse_unavailable_background_method(")
    raw = source.index("raw_tiles_requested(")
    assert refused < raw < source.index("BACKGROUND CORRECTION SETUP")
    assert 'params["background_correction_raw_requested"]' in source
    assert source.index("flatfield_folder_for_run(") > raw


def test_metadata_records_that_raw_tiles_were_requested(tmp_path):
    params = {
        "sample_label": "s",
        "scan_type": "ppm_20x",
        "angles": [7.0],
        "exposures": [10.0],
        "background_correction_enabled": True,
        "background_correction_method": "none",
        "background_correction_raw_requested": True,
        "background_correction_applied": False,
    }
    workflow_mod.write_acquisition_metadata(
        output_path=tmp_path, params=params, tile_measurements=[], sat_monitor=None
    )
    text = (tmp_path / "acquisition_metadata.json").read_text()
    assert '"bg_correction_raw_requested": true' in text
    assert '"bg_correction_applied": false' in text
    assert '"bg_correction_method": "none"' in text
    params.pop("background_correction_raw_requested")
    workflow_mod.write_acquisition_metadata(
        output_path=tmp_path, params=params, tile_measurements=[], sat_monitor=None
    )
    assert (
        '"bg_correction_raw_requested": false'
        in (tmp_path / "acquisition_metadata.json").read_text()
    )
    json.loads(text)


class FakeConn:
    def __init__(self, message):
        self._incoming = [(message + END_MARKER).encode("utf-8")]
        self.sent = b""

    def recv(self, n):
        return self._incoming.pop(0) if self._incoming else b""

    def sendall(self, data):
        self.sent += data

    def gettimeout(self):
        return None

    def settimeout(self, value):
        pass


def test_corrected_snap_with_none_returns_the_raw_frame(caplog):
    conn = FakeConn("--bg-method none --modality ppm_20x")
    with caplog.at_level(logging.INFO):
        live.handle_correctframe(conn, SimpleNamespace(addr="test"), FakeHardware(), None)
    assert not conn.sent.startswith(b"FAILED"), conn.sent[:120]
    w, h, channels, bpp, n = struct.unpack(">5i", conn.sent[:20])
    assert (w, h, channels, bpp, n) == (6, 4, 1, 2, 48)
    frame = np.frombuffer(conn.sent[20:], dtype=">u2")
    assert np.all(frame == RAW_VALUE)
    assert any("uncorrected" in m and "'none'" in m for m in _messages(caplog, logging.INFO))


@pytest.mark.parametrize("method, expected", [("none", None), ("divide", "D:/flat")])
def test_a_raw_run_applies_no_flatfield_profile_either(
    tmp_path, caplog, loader_calls, monkeypatch, method, expected
):
    from microscope_command_server.acquisition.flatfield import FlatfieldCorrector

    asked = []
    monkeypatch.setattr(
        FlatfieldCorrector,
        "load",
        classmethod(lambda cls, folder, channels=(): asked.append(folder) or cls()),
    )
    with caplog.at_level(logging.WARNING):
        stack_timelapse.acquire_z_stack(
            FakeHardware(),
            str(tmp_path / "out"),
            z_start=9.0,
            z_end=9.0,
            z_step=1.0,
            background_correction_enabled=True,
            background_folder=str(tmp_path),
            background_correction_method=method,
            flatfield_folder="D:/flat",
        )
        stack_timelapse.acquire_time_lapse(
            FakeHardware(),
            str(tmp_path / "out2"),
            n_timepoints=1,
            interval_seconds=0.0,
            background_correction_enabled=True,
            background_folder=str(tmp_path),
            background_correction_method=method,
            flatfield_folder="D:/flat",
        )
    assert asked == [expected, expected]
    ignored = [
        w for w in _messages(caplog, logging.WARNING) if "D:/flat" in w and "not applied" in w
    ]
    assert len(ignored) == (2 if method == "none" else 0)
