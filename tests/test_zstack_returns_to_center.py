"""A Z-stack leaves the stage at its center plane, whether or not the planes are projected.

With the planes kept (no projection) the single-image and angle tile routines left Z at the top
plane. The next tile or timepoint reads the current Z as its center, so every stack after the
first sat half a range higher than the one before, and the run ended above where it started
(PPM bounded Z-stack with autofocus off, 2026-12-10).
"""

import logging
import types

import numpy as np
import pytest

from microscope_command_server.acquisition import workflow


class FakeHardware:
    def __init__(self, z):
        self.z = z
        self.z_moves = []

    def set_exposure(self, ms):
        pass

    def move_to_position(self, position):
        if getattr(position, "z", None) is not None:
            self.z = position.z
            self.z_moves.append(position.z)

    def snap_image(self):
        return np.full((4, 4), 100, dtype=np.uint16), {}

    def get_pixel_size_um(self):
        return 0.5


class NoWrites:
    def submit(self, *args, **kwargs):
        return None


def make_ctx(tmp_path, hardware, projection_fn):
    return types.SimpleNamespace(
        logger=logging.getLogger("test"),
        hardware=hardware,
        params={"exposures": [10.0]},
        z_stack_enabled=True,
        z_offsets=[-0.4, -0.2, 0.0, 0.2, 0.4],
        z_plane_only=None,
        projection_fn=projection_fn,
        background_correction_enabled=False,
        background_images=None,
        sat_monitor=types.SimpleNamespace(record_channel=lambda *a, **k: None),
        flatfield=types.SimpleNamespace(apply=lambda image: image),
        save_raw_tiles=False,
        preserve_z_planes=projection_fn is None,
        write_pool=NoWrites(),
        image_count=0,
        total_images=5,
        update_progress=lambda *a: None,
        output_path=tmp_path,
        metadata_txt_for_positions=None,
        modality="brightfield",
        n_timepoints=1,
        current_timepoint=0,
    )


@pytest.mark.parametrize(
    "projection_fn", [None, lambda planes: planes[0]], ids=["planes kept", "projected"]
)
def test_single_image_stack_ends_at_its_center(tmp_path, monkeypatch, projection_fn):
    monkeypatch.setattr(workflow, "_tile_dir", lambda ctx, group: tmp_path)
    monkeypatch.setattr(
        workflow, "_plane_path", lambda ctx, group, z, name: tmp_path / f"z{z}" / name
    )
    hardware = FakeHardware(z=-26.0)
    ctx = make_ctx(tmp_path, hardware, projection_fn)
    start = types.SimpleNamespace(x=0.0, y=0.0, z=-26.0)

    workflow._acquire_tile_single(ctx, start, "0.tif", start)

    assert max(hardware.z_moves) == pytest.approx(-25.6), "the stack reached its top plane"
    assert hardware.z == pytest.approx(-26.0), "Z is back at the center after the stack"


def test_a_stack_center_from_the_dialog_is_used_only_with_autofocus_off():
    log = logging.getLogger("test")
    stack = {"z_center": -26.0, "z_start": -0.5, "z_end": 0.5}

    assert workflow._stack_center_for_run({**stack, "af_disabled": True}, True, log) == -26.0
    assert (
        workflow._stack_center_for_run(stack, True, log) is None
    ), "autofocus on: follow the focus"
    assert workflow._stack_center_for_run({**stack, "af_disabled": True}, False, log) is None
    assert workflow._stack_center_for_run({"af_disabled": True}, True, log) is None


def test_the_stage_goes_to_the_stack_center_before_a_tiles_images():
    hardware = FakeHardware(z=-20.0)
    ctx = types.SimpleNamespace(hardware=hardware, z_center=-26.0)

    workflow._move_to_stack_center(ctx, revisit=False, needs_af=False)
    assert hardware.z == -26.0

    hardware.z = -25.0
    workflow._move_to_stack_center(ctx, revisit=True, needs_af=False)
    workflow._move_to_stack_center(ctx, revisit=False, needs_af=True)
    assert hardware.z == -25.0, "a revisit and a freshly focused tile are left alone"

    workflow._move_to_stack_center(types.SimpleNamespace(hardware=hardware), False, False)
    assert hardware.z == -25.0, "no center set: the stack is centered where the stage is"


def test_the_acquisition_message_carries_the_stack_center():
    params = workflow.parse_acquisition_message(
        "--yaml c.yml --projects p --sample s --scan-type ppm_20x_1 --region bounds "
        "--z-stack --z-start -0.5 --z-end 0.5 --z-step 0.2 --z-center -26.4 --af-disabled"
    )
    assert params["z_center"] == -26.4
