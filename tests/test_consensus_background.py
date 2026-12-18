"""Background collection at several positions: debris that moves drops out, the stage comes back."""

import logging

import numpy as np
import pytest
import tifffile

from microscope_command_server.acquisition.consensus_background import (
    collect_consensus_background,
    stage_xy_limits,
)


class FakeStage:
    def __init__(self, x=1000.0, y=2000.0, settings=None):
        self.x, self.y = x, y
        self.moves = []
        self.settings = settings or {}

    def get_current_position(self):
        class P:
            pass

        p = P()
        p.x, p.y, p.z = self.x, self.y, 0.0
        return p

    def get_fov(self):
        return (450.0, 300.0)

    def move_to_position(self, pos):
        self.x, self.y = pos.x, pos.y
        self.moves.append((pos.x, pos.y))


def _collector(stage, tissue_at=None):
    """A collection that writes 90.tif and 0.0.tif with a fiber where the stage is."""

    def collect(folder):
        rng = np.random.default_rng(int(stage.x) * 7 + int(stage.y))
        for name in ("90.0", "0.0"):
            img = 3000 + rng.normal(0, 5, (32, 32))
            img[5:8, 5:8] *= 0.5  # sensor dust: everywhere
            r = int((stage.x - 500) / 100) % 24
            c = int((stage.y - 1500) / 100) % 24 + 4
            img[r : r + 3, c : c + 3] *= 0.2  # slide debris: moves with the stage
            if tissue_at is not None and (round(stage.x), round(stage.y)) == tissue_at:
                img *= 0.6
            tifffile.imwrite(f"{folder}/{name}.tif", img.astype(np.uint16))
        (__import__("pathlib").Path(folder) / "note.json").write_text("{}")
        return {"final_exposures": {90.0: 10.0, 0.0: 50.0}, "resolved_profile": "ppm_20x"}

    return collect


def test_one_position_is_the_normal_collection(tmp_path):
    stage = FakeStage()
    result = collect_consensus_background(
        1, 500, str(tmp_path), stage, _collector(stage), logging.getLogger("t")
    )
    assert "consensus" not in result and stage.moves == []
    assert (tmp_path / "90.0.tif").exists()


def test_five_positions_remove_debris_keep_dust_and_return_the_stage(tmp_path):
    stage = FakeStage()
    result = collect_consensus_background(
        5, 500, str(tmp_path), stage, _collector(stage), logging.getLogger("t")
    )
    img = tifffile.imread(str(tmp_path / "90.0.tif")).astype(float)
    assert (stage.x, stage.y) == (1000.0, 2000.0)
    r, c = int((1000.0 - 500) / 100) % 24, int((2000.0 - 1500) / 100) % 24 + 4
    assert img[r + 1, c + 1] > 0.9 * img[16, 16]  # the operator's spot had a fiber here
    assert img[6, 6] < 0.6 * img[16, 16]
    assert result["consensus"]["positions_requested"] == 5
    assert len(result["consensus"]["positions_um"]) == 5
    assert result["final_exposures"] == {90.0: 10.0, 0.0: 50.0}
    assert (tmp_path / "note.json").exists()
    assert not list(tmp_path.glob("_consensus_*"))
    import json

    record = json.loads((tmp_path / "background_positions.json").read_text())
    assert record["positions_requested"] == 5 and len(record["positions_um"]) == 5
    # a later single-position collection removes the record
    collect_consensus_background(
        1, 500, str(tmp_path), stage, _collector(stage), logging.getLogger("t")
    )
    assert not (tmp_path / "background_positions.json").exists()


def test_a_position_on_tissue_is_dropped(tmp_path):
    stage = FakeStage()
    result = collect_consensus_background(
        5,
        500,
        str(tmp_path),
        stage,
        _collector(stage, tissue_at=(1500, 2000)),
        logging.getLogger("t"),
    )
    assert result["consensus"]["dropped_um"] == [(1500.0, 2000.0)]
    assert len(result["consensus"]["positions_um"]) == 4


def test_positions_outside_the_stage_limits_are_skipped(tmp_path):
    settings = {
        "stage": {"limits": {"x_um": {"low": 0, "high": 1200}, "y_um": {"low": 0, "high": 5000}}}
    }
    assert stage_xy_limits(settings) == {
        "x_min": 0.0,
        "x_max": 1200.0,
        "y_min": 0.0,
        "y_max": 5000.0,
    }
    stage = FakeStage(settings=settings)
    result = collect_consensus_background(
        5, 500, str(tmp_path), stage, _collector(stage), logging.getLogger("t")
    )
    assert (1500.0, 2000.0) not in result["consensus"]["positions_um"]
    assert len(result["consensus"]["positions_um"]) == 4


def test_a_descending_limit_pair_is_read_as_a_range():
    # LC-PolScope: X low is the left end of travel and the larger number.
    settings = {
        "stage": {
            "limits": {
                "x_um": {"low": 22200, "high": -52800},
                "y_um": {"low": -9000, "high": 17000},
            }
        }
    }
    assert stage_xy_limits(settings) == {
        "x_min": -52800.0,
        "x_max": 22200.0,
        "y_min": -9000.0,
        "y_max": 17000.0,
    }


def test_no_spacing_means_one_field_of_view(tmp_path):
    stage = FakeStage()
    result = collect_consensus_background(
        5, 0, str(tmp_path), stage, _collector(stage), logging.getLogger("t")
    )
    assert result["consensus"]["spacing_um"] == 450.0
    assert (1450.0, 2000.0) in result["consensus"]["positions_um"]


def test_a_consensus_background_does_not_invent_a_pixel_size(tmp_path):
    # The collected images here record no pixel size; the consensus image used to say 1.0 um.
    stage = FakeStage()
    collect_consensus_background(
        5, 500, str(tmp_path), stage, _collector(stage), logging.getLogger("t")
    )
    with tifffile.TiffFile(str(tmp_path / "90.0.tif")) as tif:
        xml = tif.ome_metadata or ""
    assert "PhysicalSizeX" not in xml and "PhysicalSizeY" not in xml, xml[:400]


def test_a_consensus_background_keeps_a_recorded_pixel_size(tmp_path):
    from microscope_command_server.acquisition import consensus_background as cb
    from microscope_imageprocessing.io.writer import ome_tiff_writer

    path = tmp_path / "ref.tif"
    ome_tiff_writer(filename=str(path), pixel_size_um=0.325, data=np.zeros((8, 8), np.uint16))
    assert cb._pixel_size(path) == pytest.approx(0.325, rel=1e-4)  # TIFF stores a rational
    plain = tmp_path / "plain.tif"
    tifffile.imwrite(str(plain), np.zeros((8, 8), np.uint16))
    assert cb._pixel_size(plain) is None


def test_the_consensus_image_carries_the_collected_images_pixel_size(tmp_path):
    from microscope_command_server.acquisition import consensus_background as cb
    from microscope_imageprocessing.io.writer import ome_tiff_writer

    stage = FakeStage()

    def collect(folder):
        rng = np.random.default_rng(int(stage.x) + int(stage.y))
        image = (3000 + rng.normal(0, 5, (32, 32))).astype(np.uint16)
        ome_tiff_writer(filename=f"{folder}/0.0.tif", pixel_size_um=0.325, data=image)
        return {"final_exposures": {0.0: 50.0}, "resolved_profile": "bf_20x"}

    collect_consensus_background(5, 500, str(tmp_path), stage, collect, logging.getLogger("t"))
    assert cb._pixel_size(tmp_path / "0.0.tif") == pytest.approx(
        0.325, rel=1e-4
    )  # TIFF stores a rational
