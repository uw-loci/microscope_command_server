"""Retracting to the declared safe Z when an acquisition finishes.

The behaviour that matters is the refusals. A retraction that moves the wrong way drives
the objective into the slide, and the PPM config carries the scar of exactly that: a safe
Z of -500 inferred from "focus is near -400, so retract further" without establishing
which direction is away from the sample.

``retract.py`` takes plain callables for the stage, so these drive the real decision rather
than a reimplementation of it. It takes the acquisition's loaded YAML as a dict, not the
ConfigManager: the first version read ``config_manager.get_config()``, which is None on
every rig because the server never names a current config, and so never retracted.
"""

import importlib.util
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW_SRC = ROOT / "microscope_command_server" / "acquisition" / "workflow.py"


def _load(name: str):
    path = ROOT / "microscope_command_server" / "acquisition" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_rt_{name}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


rt = _load("retract")


def FakeConfig(stage=None):
    """The loaded microscope YAML, as _prepare_acquisition hands it to the context."""
    return {"stage": stage} if stage is not None else {}


# PPM: safe Z is 0 and increasing Z moves the stage away from the objective.
PPM = {"safe_z_um": 0, "focus": {"retract_sign": "positive"}}


class Stage:
    def __init__(self, z):
        self.z = z
        self.moves = []

    def read(self):
        return self.z

    def move(self, z):
        self.moves.append(z)
        self.z = z


def run(config, stage, **kw):
    return rt.retract_to_safe_z(config, read_z=stage.read, move_z=stage.move, **kw)


# --------------------------------------------------------------------------
# the normal case
# --------------------------------------------------------------------------


def test_retracts_from_focus_to_the_safe_z():
    # The 2026-10-02 run sat at -418.4 um for every traverse, with safe Z at 0.
    stage = Stage(-418.4)
    assert run(FakeConfig(PPM), stage) is True
    assert stage.moves == [0.0]


def test_already_retracted_is_not_moved():
    stage = Stage(0.0)
    assert run(FakeConfig(PPM), stage) is False
    assert stage.moves == []


def test_a_sub_micron_difference_is_not_worth_a_move():
    stage = Stage(-0.4)
    assert run(FakeConfig(PPM), stage) is False
    assert stage.moves == []


def test_a_negative_retract_sign_rig_retracts_downward():
    # The opposite convention must work without special-casing PPM.
    stage = Stage(-418.4)
    config = FakeConfig({"safe_z_um": -700, "focus": {"retract_sign": "negative"}})
    assert run(config, stage) is True
    assert stage.moves == [-700.0]


# --------------------------------------------------------------------------
# the refusals, which are the point
# --------------------------------------------------------------------------


def test_a_wrong_side_safe_z_is_refused_not_driven_to(caplog):
    """The -500 mistake the PPM config warns about, with focus near -400."""
    stage = Stage(-400.0)
    config = FakeConfig({"safe_z_um": -500, "focus": {"retract_sign": "positive"}})
    with caplog.at_level(logging.ERROR):
        assert run(config, stage) is False
    assert stage.moves == []
    assert "SAMPLE side" in caplog.text
    assert "retract_sign" in caplog.text


def test_an_undeclared_direction_is_refused(caplog):
    stage = Stage(-418.4)
    config = FakeConfig({"safe_z_um": 0})
    with caplog.at_level(logging.WARNING):
        assert run(config, stage) is False
    assert stage.moves == []
    assert "retract_sign is not declared" in caplog.text


def test_an_unrecognised_direction_is_refused():
    stage = Stage(-418.4)
    config = FakeConfig({"safe_z_um": 0, "focus": {"retract_sign": "up"}})
    assert run(config, stage) is False
    assert stage.moves == []


def test_no_declared_safe_z_does_nothing_but_says_so(caplog):
    # A refusal that logs at DEBUG is invisible on the rig; that is how the first version
    # went unnoticed. Every refusal is at WARNING or above.
    stage = Stage(-418.4)
    with caplog.at_level(logging.WARNING):
        assert run(FakeConfig({"focus": {"retract_sign": "positive"}}), stage) is False
    assert stage.moves == []
    assert "safe_z_um is not declared" in caplog.text


def test_a_non_numeric_safe_z_does_nothing():
    stage = Stage(-418.4)
    config = FakeConfig({"safe_z_um": "retracted", "focus": {"retract_sign": "positive"}})
    assert run(config, stage) is False
    assert stage.moves == []


# --------------------------------------------------------------------------
# it must never turn a finished acquisition into a failed one
# --------------------------------------------------------------------------


def test_missing_settings_do_not_raise_and_are_reported(caplog):
    # None is what the old ConfigManager path produced on every rig. It must be loud.
    stage = Stage(-418.4)
    with caplog.at_level(logging.WARNING):
        assert run(None, stage) is False
    assert stage.moves == []
    assert "no microscope settings were supplied" in caplog.text


def test_the_call_site_passes_the_acquisitions_own_settings():
    """ctx.ppm_settings is the YAML this acquisition loaded; ctx.config_manager has no
    current config on the server, so get_config() there is None."""
    source = WORKFLOW_SRC.read_text()
    at = source.index("retract_to_safe_z(")
    call = source[at : at + 200]
    assert "ctx.ppm_settings" in call
    assert "ctx.config_manager" not in call


def test_an_unreadable_z_does_not_raise():
    def boom():
        raise RuntimeError("serial command failed")

    assert rt.retract_to_safe_z(FakeConfig(PPM), read_z=boom, move_z=lambda z: None) is False


def test_a_failed_move_does_not_raise(caplog):
    def boom(z):
        raise RuntimeError("stage busy")

    with caplog.at_level(logging.WARNING):
        assert rt.retract_to_safe_z(FakeConfig(PPM), read_z=lambda: -418.4, move_z=boom) is False
    assert "failed" in caplog.text


# --------------------------------------------------------------------------
# the call site
# --------------------------------------------------------------------------


def test_the_retraction_precedes_the_end_of_region_return_move():
    """Order is the whole point: that return move was itself up to 12.7 mm at focus height.

    Retracting after it would leave the one move this is meant to cover uncovered.
    """
    source = WORKFLOW_SRC.read_text()
    retract_at = source.index("retract_to_safe_z(")
    # The return move inside _park_microscope.
    return_at = source.index("Returning to %s: X=%.1f, Y=%.1f")
    assert retract_at < return_at
    # Both sit in _park_microscope, which a completed run calls before its disk-only
    # finishing work and the guaranteed-cleanup path calls otherwise, so a cancelled or
    # failed acquisition also leaves the objective clear.
    park_at = source.index("def _park_microscope(")
    assert retract_at > park_at
    cleanup_body = source[source.index("def _cleanup_acquisition(") :]
    cleanup_body = cleanup_body[: cleanup_body.index("\ndef ")]
    assert "_park_microscope(ctx)" in cleanup_body


def test_the_return_move_no_longer_claims_to_preserve_z():
    # It now runs at the retracted Z; a log line saying otherwise would send the next
    # investigation looking in the wrong place.
    source = WORKFLOW_SRC.read_text()
    assert "(preserving Z)" not in source
    assert '"at the retracted Z"' in source


# --------------------------------------------------------------------------
# the insert's safe Z, sent by QPSC as --safe-z
# --------------------------------------------------------------------------


def test_the_inserts_safe_z_wins_over_the_scope_level_value():
    # PPM after the 2026-11-13 Z re-zero: focus near -26, the four-slide holder's safe Z is
    # 200, and the scope-level value is still 0, only 26 um from focus.
    stage = Stage(-26.0)
    assert run(FakeConfig(PPM), stage, safe_z_um=200.0) is True
    assert stage.moves == [200.0]


def test_without_an_insert_value_the_scope_level_value_is_used():
    stage = Stage(-26.0)
    assert run(FakeConfig(PPM), stage, safe_z_um=None) is True
    assert stage.moves == [0.0]


def test_the_inserts_safe_z_is_direction_checked_too(caplog):
    stage = Stage(-26.0)
    with caplog.at_level(logging.ERROR):
        assert run(FakeConfig(PPM), stage, safe_z_um=-300.0) is False
    assert stage.moves == []
    assert "SAMPLE side" in caplog.text


def test_the_acquisition_message_carries_the_safe_z_to_the_retract():
    from microscope_command_server.acquisition.workflow import parse_acquisition_message

    params = parse_acquisition_message(
        "--yaml y --projects p --sample s --scan-type t --region r --hint-z -26.00 "
        "--safe-z 200.00 ENDOFSTR"
    )
    assert params["safe_z"] == 200.0
    source = WORKFLOW_SRC.read_text()
    at = source.index("retract_to_safe_z(")
    assert "safe_z_um=ctx.safe_z" in source[at : at + 300]


def test_the_end_of_run_messages_say_when_the_stage_was_not_retracted():
    """LC-PolScope 2026-12-04: "Not retracting" was followed by "(at the retracted Z)" and
    "the microscope is parked (illumination off, stage retracted)" on every run."""
    source = WORKFLOW_SRC.read_text()
    assert 'Y=%.1f (at the retracted Z)"' not in source
    assert "Z NOT retracted" in source
    assert "stage NOT retracted" in source
    assert "ctx._stage_retracted = retract_to_safe_z(" in source
