"""A Z-stack or time-lapse with no pixel size in the config is written without one.

The lookup used to answer 1.0 um, which QuPath then used for every length and area measured on
the stack. An unknown pixel size is reported as unknown: the acquisition runs, the OME-TIFF has
no PhysicalSizeX/Y, and a WARNING names the config entry to add.
"""

import logging
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile

from microscope_command_server.acquisition import stack_timelapse
from microscope_command_server.acquisition.tiles import TileConfigUtils

CONFIG_ENTRY = "pixel_size_xy_um"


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
        return np.full((8, 8), 100, dtype=np.uint16), {}


class FakeConfig:
    def __init__(self, answer):
        self.answer = answer

    def get_pixel_size(self, objective, detector):
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


def _description(path):
    with tifffile.TiffFile(str(path)) as tif:
        return tif.pages[0].description


def _warnings(caplog):
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]


@pytest.mark.parametrize(
    "config, objective, detector",
    [
        (None, "20x", "cam"),
        (FakeConfig(0.5), None, "cam"),
        (FakeConfig(0.5), "20x", ""),
        (FakeConfig(None), "20x", "cam"),
        (FakeConfig(KeyError("no such pair")), "20x", "cam"),
        (FakeConfig(0.0), "20x", "cam"),
        (FakeConfig(float("nan")), "20x", "cam"),
        (FakeConfig("not a number"), "20x", "cam"),
        (object(), "20x", "cam"),
    ],
)
def test_an_unresolved_pixel_size_is_none_with_a_warning(config, objective, detector, caplog):
    with caplog.at_level(logging.WARNING):
        value = stack_timelapse._resolve_pixel_size_um(config, "bf", objective, detector)
    assert value is None
    assert any(CONFIG_ENTRY in line for line in _warnings(caplog))


def test_a_configured_pixel_size_is_returned(caplog):
    with caplog.at_level(logging.WARNING):
        value = stack_timelapse._resolve_pixel_size_um(FakeConfig(0.325), "bf", "20x", "cam")
    assert value == pytest.approx(0.325)
    assert not _warnings(caplog)


def test_z_stack_runs_and_writes_no_physical_pixel_size(tmp_path, caplog):
    with caplog.at_level(logging.WARNING):
        result = stack_timelapse.acquire_z_stack(
            FakeHardware(), str(tmp_path), z_start=9.0, z_end=11.0, z_step=1.0, projection="max"
        )
    assert result["n_planes"] == 3
    assert result["projected_file"], "the projection was written too"
    for name in [*result["files"], result["projected_file"]]:
        xml = _description(name)
        assert "PhysicalSizeX" not in xml and "PhysicalSizeY" not in xml
    assert 'PhysicalSizeZ="1.0"' in _description(tmp_path / "zstack.ome.tiff")
    assert any(CONFIG_ENTRY in line for line in _warnings(caplog))


def test_z_stack_with_a_configured_pixel_size_writes_it(tmp_path):
    stack_timelapse.acquire_z_stack(
        FakeHardware(),
        str(tmp_path),
        z_start=9.0,
        z_end=10.0,
        z_step=1.0,
        config_manager=FakeConfig(0.325),
        objective="20x",
        detector="cam",
    )
    assert 'PhysicalSizeX="0.325"' in _description(tmp_path / "zstack.ome.tiff")


def test_time_lapse_runs_and_writes_no_physical_pixel_size(tmp_path, caplog):
    with caplog.at_level(logging.WARNING):
        result = stack_timelapse.acquire_time_lapse(
            FakeHardware(), str(tmp_path), n_timepoints=2, interval_seconds=0.0
        )
    assert result["files"]
    for name in result["files"]:
        assert "PhysicalSizeX" not in _description(name)
    assert any(CONFIG_ENTRY in line for line in _warnings(caplog))


def test_tile_configuration_needs_a_pixel_size(tmp_path):
    with pytest.raises(ValueError, match="pixel_size_um"):
        TileConfigUtils.write_tileconfig(str(tmp_path), [(0.0, 0.0), (100.0, 0.0)])
    assert not (tmp_path / "TileConfiguration.txt").exists()
