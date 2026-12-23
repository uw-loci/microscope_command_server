"""OBJSWAP: the server command that changes the objective, on the real config_OWS3.yml.

The OWS3 objective-change values are not measured yet, so the real config must refuse;
the tests that change objectives overlay TEST-ONLY values (invented, not the rig's) on an
in-memory copy. The fake core records every call.
"""

import copy
import json
import os
from enum import Enum
from pathlib import Path

import pytest
import yaml

pycromanager_hw = pytest.importorskip("microscope_control.hardware.pycromanager")

from microscope_command_server.server.handlers import busy  # noqa: E402
from microscope_command_server.server.handlers.objective import (  # noqa: E402
    handle_objswap,
    parse_objswap_message,
)
from microscope_command_server.server.protocol import END_MARKER, ExtendedCommand  # noqa: E402


def _configs_dir() -> Path:
    env = os.environ.get("QPSC_CONFIGS_DIR")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[2] / "microscope_configurations"


OWS3_PATH = _configs_dir() / "config_OWS3.yml"
needs_ows3 = pytest.mark.skipif(
    not OWS3_PATH.exists(), reason=f"no config_OWS3.yml at {OWS3_PATH}; set QPSC_CONFIGS_DIR"
)

# TEST-ONLY values; not the OWS3 rig's.
TEST_ONLY = {
    "0.5NA_AIR_10x": {"turret_label": "2-", "immersion": "air", "focus_offset_um": 0.0},
    "0.75NA_AIR_20x": {"turret_label": "3-", "immersion": "air", "focus_offset_um": 12.0},
    "1.3NA_OIL_40x": {"turret_label": "5-", "immersion": "oil", "focus_offset_um": 30.0},
}
TEST_ONLY_RETRACT_Z = 100.0


def load_ows3():
    with open(OWS3_PATH, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def ows3_with_test_values():
    settings = copy.deepcopy(load_ows3())
    settings["obj_slider"] = ["Nosepiece", "Label"]
    settings["stage"]["focus"]["objective_change_z_um"] = TEST_ONLY_RETRACT_Z
    for obj in settings["hardware"]["objectives"]:
        obj.update(TEST_ONLY.get(obj["id"], {}))
    return settings


class FakeCore:
    def __init__(self, label="2-", z=1500.0, fail_turret=False):
        self.calls = []
        self.label = label
        self.z = z
        self.fail_turret = fail_turret

    def get_property(self, device, prop):
        self.calls.append(("get_property", device, prop))
        return self.label

    def set_property(self, device, prop, value):
        self.calls.append(("set_property", device, prop, value))
        if self.fail_turret:
            raise RuntimeError("Nosepiece did not answer")
        self.label = value

    def get_allowed_property_values(self, device, prop):
        return ["2-", "3-", "4-", "5-", "6-", "Open Hole"]

    def get_focus_device(self):
        return "ZDrive"

    def set_focus_device(self, device):
        self.calls.append(("set_focus_device", device))

    def get_position(self):
        return self.z

    def set_position(self, z):
        self.calls.append(("set_position", z))
        self.z = z

    def wait_for_device(self, device):
        self.calls.append(("wait_for_device", device))

    def moves(self):
        return [c for c in self.calls if c[0] in ("set_position", "set_property")]


class Conn:
    def __init__(self, message: str):
        self.inbox = (message + " " + END_MARKER).encode()
        self.sent = b""

    def recv(self, n):
        out, self.inbox = self.inbox[:n], self.inbox[n:]
        return out

    def settimeout(self, t):
        pass

    def sendall(self, data):
        self.sent += data

    def reply(self) -> str:
        return self.sent.decode()


def make_hardware(settings, core):
    hw = pycromanager_hw.PycromanagerHardware.__new__(pycromanager_hw.PycromanagerHardware)
    hw.core = core
    hw.settings = settings
    return hw


def call(hw, message, configured=True):
    conn = Conn(message)
    handle_objswap(conn, ("127.0.0.1", 1), hw, hw.settings, server_configured=configured)
    return conn.reply()


def test_the_message_is_parsed():
    req = parse_objswap_message("--objective 1.3NA_OIL_40x --pause-for-medium")
    assert req == {
        "objective": "1.3NA_OIL_40x",
        "pause_for_medium": True,
        "medium_confirmed": False,
        "clearance_confirmed": False,
    }
    req = parse_objswap_message("--medium-confirmed --objective 0.5NA_AIR_10x")
    assert req["objective"] == "0.5NA_AIR_10x" and req["medium_confirmed"]


def test_objswap_is_refused_while_an_acquisition_runs():
    class State(Enum):
        RUNNING = "RUNNING"

    conn = Conn("--objective 0.75NA_AIR_20x")
    refused = busy.refuse_stage_move(
        conn, ExtendedCommand.OBJSWAP, {("127.0.0.1", 9): State.RUNNING}, ("127.0.0.1", 1)
    )
    assert refused
    assert conn.reply().startswith("FAILED:busy:")
    assert "change the objective" in conn.reply()
    assert conn.inbox == b""


@needs_ows3
def test_the_real_ows3_config_is_refused_naming_the_missing_keys():
    core = FakeCore()
    reply = call(make_hardware(load_ows3(), core), "--objective 0.75NA_AIR_20x")
    assert reply.startswith("FAILED:refused:")
    target = next(o for o in load_ows3()["hardware"]["objectives"] if o["id"] == "0.75NA_AIR_20x")
    if target.get("turret_label") in (None, ""):
        assert "turret_label" in reply
    assert core.moves() == []


@needs_ows3
def test_an_unconfigured_server_refuses():
    core = FakeCore()
    reply = call(make_hardware(ows3_with_test_values(), core), "--objective 0.75NA_AIR_20x", False)
    assert reply.startswith("FAILED:refused:") and "CONFIG" in reply
    assert core.moves() == []


@needs_ows3
def test_a_change_replies_success_and_records_the_objective():
    core = FakeCore()
    hw = make_hardware(ows3_with_test_values(), core)
    reply = call(hw, "--objective 0.75NA_AIR_20x")
    assert reply.startswith("SUCCESS:")
    body = json.loads(reply[len("SUCCESS:") :])
    assert body["status"] == "changed"
    assert body["objective_id"] == "0.75NA_AIR_20x"
    assert body["z_um"] == 1512.0
    assert hw.settings["objective_in_use"] == "0.75NA_AIR_20x"
    assert core.moves()[0] == ("set_position", TEST_ONLY_RETRACT_Z)


@needs_ows3
def test_an_immersion_change_without_a_person_is_refused():
    core = FakeCore()
    reply = call(make_hardware(ows3_with_test_values(), core), "--objective 1.3NA_OIL_40x")
    assert reply.startswith("FAILED:refused:") and "air to oil" in reply
    assert core.moves() == []


@needs_ows3
def test_an_immersion_change_pauses_then_continues_on_confirmation():
    core = FakeCore()
    hw = make_hardware(ows3_with_test_values(), core)
    first = call(hw, "--objective 1.3NA_OIL_40x --pause-for-medium")
    assert first.startswith("MEDIUM:")
    body = json.loads(first[len("MEDIUM:") :])
    assert body["retracted"] and body["status"] == "medium_needed"
    assert [c for c in core.moves() if c[0] == "set_property"] == []
    second = call(hw, "--objective 1.3NA_OIL_40x --medium-confirmed")
    assert second.startswith("SUCCESS:")
    assert ("set_property", "Nosepiece", "Label", "5-") in core.calls
    assert core.z == 1530.0


@needs_ows3
def test_a_turret_failure_replies_with_where_the_scope_was_left():
    core = FakeCore(fail_turret=True)
    reply = call(make_hardware(ows3_with_test_values(), core), "--objective 0.75NA_AIR_20x")
    assert reply.startswith("FAILED:moved:")
    assert "Z is retracted at 100.0 um" in reply
    assert core.z == TEST_ONLY_RETRACT_Z


def without_retract_z():
    settings = ows3_with_test_values()
    del settings["stage"]["focus"]["objective_change_z_um"]
    return settings


@needs_ows3
def test_the_real_ows3_config_asks_a_person_and_moves_nothing():
    if load_ows3()["stage"]["focus"].get("objective_change_z_um") is not None:
        pytest.skip("config_OWS3.yml has a retract Z now")
    settings = load_ows3()
    for obj in settings["hardware"]["objectives"]:
        obj.update(TEST_ONLY.get(obj["id"], {}))
    settings["obj_slider"] = ["Nosepiece", "Label"]
    core = FakeCore()
    reply = call(make_hardware(settings, core), "--objective 0.75NA_AIR_20x --pause-for-medium")
    assert reply.startswith("CONFIRM:")
    body = json.loads(reply[len("CONFIRM:") :])
    assert body["status"] == "confirm_needed" and not body["retract_usable"]
    assert any("objective_change_z_um" in p for p in body["retract_problems"])
    assert core.moves() == []


@needs_ows3
def test_without_a_retract_z_a_script_is_refused_naming_the_key():
    core = FakeCore()
    reply = call(make_hardware(without_retract_z(), core), "--objective 0.75NA_AIR_20x")
    assert reply.startswith("FAILED:refused:") and "objective_change_z_um" in reply
    assert core.moves() == []


@needs_ows3
def test_a_confirmed_change_without_a_retract_z_turns_the_turret_only():
    core = FakeCore()
    hw = make_hardware(without_retract_z(), core)
    reply = call(hw, "--objective 0.75NA_AIR_20x --pause-for-medium --clearance-confirmed")
    assert reply.startswith("SUCCESS:")
    assert core.moves() == [("set_property", "Nosepiece", "Label", "3-")]
    assert core.z == 1500.0
    assert hw.settings["objective_in_use"] == "0.75NA_AIR_20x"


@needs_ows3
def test_nothing_is_recorded_while_waiting_for_the_person():
    core = FakeCore()
    hw = make_hardware(without_retract_z(), core)
    call(hw, "--objective 0.75NA_AIR_20x --pause-for-medium")
    assert "objective_in_use" not in hw.settings


@needs_ows3
def test_the_reply_says_which_profile_was_applied_after_the_change():
    core = FakeCore()
    hw = make_hardware(ows3_with_test_values(), core)
    hw._active_profile = "Brightfield_10x"
    hw._active_detector_id = "HAMAMATSU_DCAM_01"
    applied = []
    hw.apply_mode_setup = lambda key, **kw: applied.append((key, kw)) or {
        "profile": key,
        "skipped_presets": [],
        "stage_moved": False,
    }
    body = json.loads(call(hw, "--objective 0.75NA_AIR_20x")[len("SUCCESS:") :])
    assert body["profile_applied"] == "Brightfield_20x"
    assert applied == [("Brightfield_20x", {"move_stage": False, "turret": ("Nosepiece", "Label")})]
    assert "Z was not moved by it" in body["profile_message"]


@needs_ows3
def test_with_no_active_profile_the_reply_says_the_lamp_was_left_alone():
    core = FakeCore()
    body = json.loads(
        call(make_hardware(ows3_with_test_values(), core), "--objective 0.75NA_AIR_20x")[
            len("SUCCESS:") :
        ]
    )
    assert body["profile_applied"] is None
    assert "No acquisition profile is active" in body["profile_message"]


@needs_ows3
def test_the_confirm_reply_says_which_way_z_moves_away_from_the_sample():
    body = json.loads(
        call(
            make_hardware(without_retract_z(), FakeCore()),
            "--objective 0.75NA_AIR_20x --pause-for-medium",
        )[len("CONFIRM:") :]
    )
    # config_OWS3.yml: retract_sign negative (lower Z is away from the sample).
    assert body["retract_sign"] == "negative"
    assert "a lower Z moves the objective away from the sample" in body["message"]
    assert "lower the stage" not in body["message"].lower()


@needs_ows3
def test_a_retract_that_stops_short_replies_moved_with_the_turret_not_turned():
    class Stalling(FakeCore):
        def set_position(self, z):
            self.calls.append(("set_position", z))
            self.z = 900.0

    core = Stalling()
    reply = call(make_hardware(ows3_with_test_values(), core), "--objective 0.75NA_AIR_20x")
    assert reply.startswith("FAILED:moved:")
    assert "900.0" in reply and "turret was not turned" in reply
    assert [c for c in core.moves() if c[0] == "set_property"] == []
