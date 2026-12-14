"""A canceled or failed acquisition reports its end only after the microscope is parked.

CANCELLED / FAILED is what lets the next ACQUIRE, or any stage-moving command, in. It used to be
published first; the thread then drained the tile writes and only afterwards switched the
illumination off, retracted Z and drove XY back, under whatever had been admitted meanwhile.
"""

import logging
import pathlib
import types

import pytest

from microscope_command_server.acquisition import workflow


class Recorder:
    def __init__(self):
        self.events = []

    def __call__(self, name):
        self.events.append(name)


class FakeHardware:
    def __init__(self, record):
        self.record = record

    def _disable_all_modality_illuminations(self):
        self.record("illumination off")

    def move_to_position(self, position):
        self.record("return XY")

    def get_current_position(self):
        return types.SimpleNamespace(x=0.0, y=0.0, z=5.0)


class FakePool:
    def __init__(self, record):
        self.record = record

    def shutdown(self):
        self.record("writes drained")


def run_workflow(monkeypatch, ending, retract=None):
    """Run _acquisition_workflow with a prepared context whose first phase ends the run."""
    record = Recorder()
    hardware = FakeHardware(record)
    ctx = types.SimpleNamespace(
        hardware=hardware,
        logger=logging.getLogger("test"),
        write_pool=FakePool(record),
        tile_measurements_stream=None,
        starting_position=types.SimpleNamespace(x=1.0, y=2.0, z=5.0),
        region_origin=None,
        batch_acquire=False,
        params={"channels": ["DAPI"]},
        ppm_settings={},
        safe_z=None,
        microscope_parked=False,
        output_path=pathlib.Path("unused"),
        request_manual_focus=None,
        request_hardware_error_recovery=None,
        request_saturation_decision=None,
    )

    def default_retract(settings, read_z, move_z, log=None, safe_z_um=None):
        record("Z retracted")
        return True

    def end_the_run(ctx):
        raise ending

    monkeypatch.setattr(workflow, "_prepare_acquisition", lambda **kwargs: ctx)
    monkeypatch.setattr(workflow, "set_frame_check_armed", lambda hw, armed: None)
    monkeypatch.setattr(workflow, "operator_pause", lambda hw, fn: fn)
    monkeypatch.setattr(workflow.AF_EVENTS, "attach_file", lambda path: None)
    monkeypatch.setattr(workflow.AF_EVENTS, "detach_file", lambda: None)
    monkeypatch.setattr(workflow, "retract_to_safe_z", retract or default_retract)
    monkeypatch.setattr(workflow, "_configure_autofocus", end_the_run)

    states = []

    def set_state(state, message=None):
        record(state)
        states.append((state, message))

    workflow._acquisition_workflow(
        message="",
        client_addr=("127.0.0.1", 1),
        hardware=hardware,
        config_manager=None,
        logger=logging.getLogger("test"),
        update_progress=lambda current, total: None,
        set_state=set_state,
        is_cancelled=lambda: False,
    )
    return record.events, states


@pytest.mark.parametrize(
    "ending, state",
    [
        (workflow._AcquisitionCancelled(), "CANCELLED"),
        (RuntimeError("stage error"), "FAILED"),
    ],
    ids=["canceled", "failed"],
)
def test_the_microscope_is_parked_before_the_end_is_reported(monkeypatch, ending, state):
    events, states = run_workflow(monkeypatch, ending)

    assert events == ["illumination off", "Z retracted", "return XY", state, "writes drained"]
    assert states[0][0] == state
    if state == "FAILED":
        assert states[0][1] == "stage error"


def test_the_end_is_still_reported_when_parking_fails(monkeypatch):
    def broken_retract(settings, read_z, move_z, log=None, safe_z_um=None):
        raise RuntimeError("focus stage not answering")

    events, states = run_workflow(
        monkeypatch, workflow._AcquisitionCancelled(), retract=broken_retract
    )

    assert [s for s, _ in states] == ["CANCELLED"]
    assert events[-1] == "writes drained"


def test_a_run_that_failed_before_it_had_a_context_is_reported(monkeypatch):
    def refuse(**kwargs):
        raise ValueError("bad message")

    monkeypatch.setattr(workflow, "_prepare_acquisition", refuse)
    states = []
    workflow._acquisition_workflow(
        message="",
        client_addr=("127.0.0.1", 1),
        hardware=None,
        config_manager=None,
        logger=logging.getLogger("test"),
        update_progress=lambda current, total: None,
        set_state=lambda state, message=None: states.append((state, message)),
        is_cancelled=lambda: False,
    )
    assert states == [("FAILED", "bad message")]
