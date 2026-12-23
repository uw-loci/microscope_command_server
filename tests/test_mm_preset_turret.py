"""MMPRESET for a preset that turns the objective turret: the objective-change sequence.

The turret labels, immersions and retract Z below are TEST-ONLY values, not a rig's.
"""

import json
import struct

import pytest

pycromanager_hw = pytest.importorskip("microscope_control.hardware.pycromanager")

from microscope_command_server.server.handlers.presets import handle_mmpreset  # noqa: E402


class _Setting:
    def __init__(self, device, prop, value):
        self.device, self.prop, self.value = device, prop, value

    def get_device_label(self):
        return self.device

    def get_property_name(self):
        return self.prop

    def get_property_value(self):
        return self.value


class _Config:
    def __init__(self, settings):
        self.settings = settings

    def size(self):
        return len(self.settings)

    def get_setting(self, i):
        return _Setting(*self.settings[i])


class FakeCore:
    """A Nosepiece turned by an 'Objective' group, a labeling 'DObjective' group, one ZDrive."""

    GROUPS = {
        "Objective": {"10x": [("Nosepiece", "Label", "2-")], "20x": [("Nosepiece", "Label", "3-")]},
        "Label": {"10x": [("DObjective", "Label", "A")], "20x": [("DObjective", "Label", "B")]},
    }

    def __init__(self, readable=True):
        self.calls = []
        self.props = {("Nosepiece", "Label"): "2-", ("DObjective", "Label"): "A"}
        self.z = 1500.0
        self.readable = readable

    def get_available_config_groups(self):
        return list(self.GROUPS)

    def get_available_configs(self, group):
        return list(self.GROUPS[group])

    def get_current_config(self, group):
        for name, settings in self.GROUPS[group].items():
            if all(self.props.get((d, p)) == v for d, p, v in settings):
                return name
        return ""

    def get_config_data(self, group, preset):
        if not self.readable:
            raise RuntimeError("not available")
        return _Config(self.GROUPS[group][preset])

    def set_config(self, group, preset):
        self.calls.append(("set_config", group, preset, self.z))
        for d, p, v in self.GROUPS[group][preset]:
            self.props[(d, p)] = v

    def wait_for_config(self, group, preset):
        pass

    def get_property(self, device, prop):
        return self.props[(device, prop)]

    def get_allowed_property_values(self, device, prop):
        return ["2-", "3-", "Open Hole"]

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
        pass

    def get_pixel_size_um(self):
        return 0.3248 if self.props[("Nosepiece", "Label")] == "3-" else 0.653

    def moves(self):
        return [c for c in self.calls if c[0] in ("set_position", "set_config")]


def settings(retract=True, motorized=None, slider=True):
    preset20 = {"group": "Objective", "preset": "20x"}
    if motorized is not None:
        preset20["motorized"] = motorized
    s = {
        "microscope": {"name": "Test", "objective_in_use": None},
        "stage": {
            "z_stage": "ZDrive",
            "focus": {"retract_sign": "negative"},
            "limits": {"z_um": {"low": 0, "high": 2800}},
        },
        "hardware": {
            "objectives": [
                {
                    "id": "OBJ_10X",
                    "turret_label": "2-",
                    "immersion": "air",
                    "focus_offset_um": 0.0,
                    "mm_preset": {"group": "Objective", "preset": "10x"},
                },
                {
                    "id": "OBJ_20X",
                    "turret_label": "3-",
                    "immersion": "air",
                    "focus_offset_um": 12.0,
                    "mm_preset": preset20,
                },
            ]
        },
    }
    if slider:
        s["obj_slider"] = ["Nosepiece", "Label"]
    if retract:
        s["stage"]["focus"]["objective_change_z_um"] = 100.0
    return s


def hardware(core, config):
    hw = pycromanager_hw.PycromanagerHardware.__new__(pycromanager_hw.PycromanagerHardware)
    hw.core = core
    hw.settings = config
    return hw


class _Conn:
    def __init__(self, request):
        body = json.dumps(request).encode()
        self.inbox = struct.pack("!I", len(body)) + body
        self.sent = b""

    def recv(self, n):
        out, self.inbox = self.inbox[:n], self.inbox[n:]
        return out

    def sendall(self, data):
        self.sent += data

    def reply(self):
        (n,) = struct.unpack("!I", self.sent[:4])
        return json.loads(self.sent[4 : 4 + n])


def call(hw, **request):
    request.setdefault("action", "set")
    request.setdefault("group", "Objective")
    request.setdefault("preset", "20x")
    conn = _Conn(request)
    handle_mmpreset(conn, None, hw, hw.settings, server_configured=True)
    return conn.reply()


def test_an_interactive_turret_preset_is_confirmed_before_anything_moves():
    core = FakeCore()
    reply = call(hardware(core, settings()), interactive=True)
    assert reply["applied"] is False and reply["confirm_needed"] and reply["turns_turret"]
    assert (
        reply["confirm"]["retract_usable"] and "retract to 100.0 um" in reply["confirm"]["message"]
    )
    assert core.moves() == []


def test_a_confirmed_turret_preset_retracts_first_then_turns():
    core = FakeCore()
    hw = hardware(core, settings())
    reply = call(hw, interactive=True, confirmed=True)
    assert reply["applied"] and reply["current"] == "20x"
    assert core.moves() == [
        ("set_position", 100.0),
        ("set_config", "Objective", "20x", 100.0),
        ("set_position", 1512.0),
    ]
    assert reply["objective_change"]["status"] == "changed"
    assert reply["pixel_size_um"] == pytest.approx(0.3248)
    assert hw.settings["objective_in_use"] == "OBJ_20X"


def test_without_a_retract_z_the_person_is_asked_and_nothing_moves():
    core = FakeCore()
    reply = call(hardware(core, settings(retract=False)), interactive=True)
    assert reply["confirm_needed"] and not reply["confirm"]["retract_usable"]
    assert "objective_change_z_um" in reply["confirm"]["message"]
    assert core.moves() == []


def test_confirmed_without_a_retract_z_turns_the_turret_and_never_moves_z():
    core = FakeCore()
    reply = call(hardware(core, settings(retract=False)), interactive=True, confirmed=True)
    assert reply["applied"]
    assert core.moves() == [("set_config", "Objective", "20x", 1500.0)]
    assert not [c for c in core.calls if c[0] in ("set_position", "set_focus_device")]


def test_an_unattended_turret_preset_without_a_retract_z_is_refused_naming_the_key():
    core = FakeCore()
    reply = call(hardware(core, settings(retract=False)))
    assert reply["applied"] is False and "objective_change_z_um" in reply["error"]
    assert core.moves() == []


def test_cancel_leaves_everything_where_it_was():
    core = FakeCore()
    call(hardware(core, settings(retract=False)), interactive=True)
    # The person cancels: no second request.
    assert core.moves() == [] and core.props[("Nosepiece", "Label")] == "2-"


def test_a_label_only_preset_is_applied_as_before():
    core = FakeCore()
    reply = call(hardware(core, settings(retract=False)), group="Label", preset="20x")
    assert reply["applied"] and not reply["turns_turret"]
    assert core.moves() == [("set_config", "Label", "20x", 1500.0)]


def test_unreadable_contents_and_a_motorized_objective_count_as_turning():
    core = FakeCore(readable=False)
    reply = call(hardware(core, settings()), interactive=True)
    assert reply["turns_turret"] and reply["confirm_needed"]
    assert core.moves() == []


def test_unreadable_contents_and_a_labeling_device_are_applied_as_before():
    core = FakeCore(readable=False)
    reply = call(hardware(core, settings(motorized=False)), interactive=True)
    assert reply["applied"] and not reply["turns_turret"]
    assert core.moves() == [("set_config", "Objective", "20x", 1500.0)]


def test_a_plan_moves_nothing():
    core = FakeCore()
    reply = call(hardware(core, settings()), action="plan")
    assert reply["turns_turret"] and reply["confirm_needed"] and reply["applied"] is False
    assert core.moves() == []


def test_a_silent_sync_never_turns_the_turret_even_with_a_retract_z():
    core = FakeCore()
    reply = call(hardware(core, settings(motorized=False)), allow_turret=False)
    assert reply["applied"] is False and "turns the objective turret" in reply["error"]
    assert core.moves() == []


def test_a_silent_sync_of_a_labeling_preset_is_applied():
    core = FakeCore()
    reply = call(hardware(core, settings()), group="Label", preset="20x", allow_turret=False)
    assert reply["applied"]
