"""MMPRESET: read or apply one Micro-Manager ConfigGroup preset.

Used by QPSC to keep Micro-Manager's objective preset in step with the objective chosen
in QPSC, so the pixel-size preset bound to it applies (an LC-PolScope objective is
selected through a DemoCamera "DObjective" labelling device that a hand-turned nosepiece
never changes). Generic on purpose: group and preset names are whatever a lab's
Micro-Manager configuration calls them, so nothing here assumes a name.

Request: 4-byte big-endian length + UTF-8 JSON
    {"action": "get" | "set" | "plan", "group": str, "preset": str,
     "interactive": bool, "confirmed": bool, "medium_confirmed": bool, "allow_turret": bool}
Reply: 4-byte big-endian length + UTF-8 JSON
    {"group", "preset", "current", "group_exists", "preset_exists",
     "groups" (when the group is missing), "presets" (the group's presets),
     "applied" (set only), "pixel_size_um" (after a set), "error" (on refusal),
     "turns_turret" (set/plan), "objective" (the objective whose mm_preset it is),
     "confirm_needed" + "confirm" (an ObjectiveChangeResult dict, status confirm_needed or
     medium_needed), "objective_change" (the result of a completed change), "moved" (a
     failure after something moved)}

A preset turns the turret when Micro-Manager's preset settings change the obj_slider device;
when its settings cannot be read (or no obj_slider is configured), when the objective that
owns it is declared ``motorized`` (true, or the key missing). Such a preset runs inside the
objective-change sequence: retract first, or without a usable safe retract Z nothing moves
until a person confirms. ``plan`` moves nothing and says what a set would do. An
``interactive`` set that turns the turret and is not ``confirmed`` replies confirm_needed;
a set that is not interactive is refused when a person would be needed, and a set with
``allow_turret`` false (QPSC's silent labeling-preset sync, also on connect) is refused whenever the
preset turns the turret. Any set is refused
while an acquisition runs or before the connection is configured.
"""

import json
import logging
import struct

logger = logging.getLogger(__name__)


def _as_list(vec):
    try:
        return [str(v) for v in vec]
    except TypeError:
        return [str(vec.get(i)) for i in range(vec.size())]


def preset_report(core, group: str, preset: str) -> dict:
    """What Micro-Manager knows about ``group`` and ``preset``, changing nothing."""
    report = {"group": group, "preset": preset}
    groups = _as_list(core.get_available_config_groups())
    report["group_exists"] = group in groups
    if not report["group_exists"]:
        report["groups"] = groups
        report["preset_exists"] = False
        report["current"] = None
        return report
    presets = _as_list(core.get_available_configs(group))
    report["presets"] = presets
    report["preset_exists"] = preset in presets
    try:
        report["current"] = str(core.get_current_config(group))
    except Exception as exc:
        logger.debug("MMPRESET: current preset of '%s' unreadable: %s", group, exc)
        report["current"] = None
    return report


def preset_objective(settings, group: str, preset: str):
    """The objective whose ``mm_preset`` is ``group``/``preset``, and its ``motorized`` flag.

    Returns:
        (objective id or None, motorized): motorized is True when the key is missing, None when
        no objective owns the preset.
    """
    for obj in ((settings or {}).get("hardware") or {}).get("objectives") or []:
        entry = obj.get("mm_preset") if isinstance(obj, dict) else None
        if not isinstance(entry, dict):
            continue
        if str(entry.get("group")) == group and str(entry.get("preset")) == preset:
            motorized = entry.get("motorized")
            return obj.get("id"), True if not isinstance(motorized, bool) else motorized
    return None, None


def preset_settings(core, group: str, preset: str):
    """The (device, property, value) settings of a preset, or None when they cannot be read."""
    try:
        data = core.get_config_data(group, preset)
        out = []
        for i in range(int(data.size())):
            setting = data.get_setting(i)
            out.append(
                (
                    str(setting.get_device_label()),
                    str(setting.get_property_name()),
                    str(setting.get_property_value()),
                )
            )
        return out
    except Exception as exc:
        logger.info("MMPRESET: settings of [%s] '%s' not readable: %s", group, preset, exc)
        return None


def preset_turns_turret(core, settings, group: str, preset: str) -> bool:
    """Whether applying the preset would turn the objective turret (see the module docstring)."""
    slider = (settings or {}).get("obj_slider")
    contents = preset_settings(core, group, preset)
    if (
        contents is not None
        and isinstance(slider, (list, tuple))
        and len(slider) == 2
        and all(isinstance(x, str) and x for x in slider)
    ):
        for device, prop, value in contents:
            if device == slider[0] and prop == slider[1]:
                try:
                    current = str(core.get_property(slider[0], slider[1]))
                except Exception:
                    return True
                return value != current
        return False
    _, motorized = preset_objective(settings, group, preset)
    return bool(motorized)


def apply_preset(
    hardware,
    group: str,
    preset: str,
    *,
    interactive: bool = False,
    confirmed: bool = False,
    medium_confirmed: bool = False,
    plan_only: bool = False,
    allow_turret: bool = True,
) -> dict:
    """Apply ``preset`` of ``group`` if both exist; report before and after.

    A preset that turns the turret runs inside the objective-change sequence (see the module
    docstring); ``plan_only`` moves nothing and reports what a set would do.
    """
    from microscope_control.hardware.objective_change import (
        ObjectiveChangeFailed,
        ObjectiveChangeRefused,
    )

    core = hardware.core
    settings = getattr(hardware, "settings", None)
    report = preset_report(core, group, preset)
    if not report["preset_exists"]:
        report["applied"] = False
        report["error"] = (
            f"Micro-Manager has no group '{group}'"
            if not report["group_exists"]
            else f"Micro-Manager group '{group}' has no preset '{preset}'"
        )
        return report
    if report.get("current") == preset:
        report["applied"] = False
        return report
    turns = preset_turns_turret(core, settings, group, preset)
    report["turns_turret"] = turns
    objective, _ = preset_objective(settings, group, preset)
    report["objective"] = objective
    if turns and not allow_turret and not plan_only:
        report["applied"] = False
        report["error"] = (
            f"Micro-Manager preset [{group}] '{preset}' turns the objective turret, so it is not "
            "applied without a person; choose the objective in QPSC to change it"
        )
        return report
    if turns:
        try:
            if plan_only or (interactive and not confirmed):
                result = hardware.preview_objective_change(objective, group, preset)
            else:
                result = hardware.change_objective_by_preset(
                    group,
                    preset,
                    objective,
                    pause_for_medium=interactive,
                    clearance_confirmed=confirmed,
                    medium_confirmed=medium_confirmed,
                )
        except ObjectiveChangeRefused as exc:
            report["applied"] = False
            report["error"] = str(exc)
            return report
        except ObjectiveChangeFailed as exc:
            report["applied"] = False
            report["moved"] = True
            report["error"] = str(exc)
            return report
        if result.status in ("confirm_needed", "medium_needed"):
            report["applied"] = False
            report["confirm_needed"] = True
            report["confirm"] = result.to_dict()
            return report
        report["objective_change"] = result.to_dict()
    elif plan_only:
        report["applied"] = False
        return report
    else:
        hardware.apply_config_preset(group, preset)
    report["applied"] = True
    report["previous"] = report.get("current")
    try:
        report["current"] = str(core.get_current_config(group))
    except Exception:
        report["current"] = preset
    try:
        report["pixel_size_um"] = float(core.get_pixel_size_um())
    except Exception:
        report["pixel_size_um"] = None
    return report


def handle_mmpreset(conn, client, hardware, settings, **kwargs):
    """Read or apply one Micro-Manager preset (see the module docstring)."""
    report: dict
    try:
        header = conn.recv(4)
        while len(header) < 4:
            more = conn.recv(4 - len(header))
            if not more:
                break
            header += more
        length = struct.unpack("!I", header)[0] if len(header) == 4 else 0
        body = b""
        while len(body) < length:
            chunk = conn.recv(length - len(body))
            if not chunk:
                break
            body += chunk
        request = json.loads(body.decode("utf-8")) if length else {}
        action = str(request.get("action", "get"))
        group = str(request.get("group", ""))
        preset = str(request.get("preset", ""))
        thread = kwargs.get("acquisition_thread")
        if not group:
            report = {"error": "no group named"}
        elif action in ("set", "plan") and not kwargs.get("server_configured", False):
            report = {
                "group": group,
                "preset": preset,
                "applied": False,
                "error": "server not configured",
            }
        elif action == "set" and thread is not None and thread.is_alive():
            report = {
                "group": group,
                "preset": preset,
                "applied": False,
                "error": "an acquisition is running; the preset was not changed",
            }
        elif action in ("set", "plan"):
            report = apply_preset(
                hardware,
                group,
                preset,
                interactive=bool(request.get("interactive", False)),
                confirmed=bool(request.get("confirmed", False)),
                medium_confirmed=bool(request.get("medium_confirmed", False)),
                plan_only=action == "plan",
                allow_turret=bool(request.get("allow_turret", True)),
            )
            if report.get("applied"):
                logger.info(
                    "MMPRESET: [%s] '%s' -> '%s' (pixel size now %s um)",
                    group,
                    report.get("previous"),
                    preset,
                    report.get("pixel_size_um"),
                )
            elif report.get("error"):
                logger.warning("MMPRESET: %s", report["error"])
        else:
            report = preset_report(hardware.core, group, preset)
    except Exception as exc:  # report, never take the socket down
        logger.error("MMPRESET failed: %s", exc)
        report = {"error": str(exc)}
    payload = json.dumps(report).encode("utf-8")
    conn.sendall(struct.pack("!I", len(payload)))
    conn.sendall(payload)
