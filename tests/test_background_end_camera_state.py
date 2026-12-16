"""After background collection the camera is left on a defined angle, not a neutral state.

2026-12-16 (PPM): after a per-angle background collection the live image stayed yellow until
an angle preset was picked. The end of the collection turned per-channel exposure off and set
the analog gains to 1.0/1.0, while every per-angle calibration on that scope uses analog blue
4.0, and Live restarted on that state.
"""

import pathlib
import sys
from unittest.mock import MagicMock

import pytest

WORKFLOW = (
    pathlib.Path(__file__).resolve().parents[1]
    / "microscope_command_server"
    / "acquisition"
    / "workflow.py"
)


@pytest.fixture
def workflow():
    mocks = {}
    for mod in [
        "pycromanager",
        "microscope_control",
        "microscope_control.hardware",
        "microscope_control.hardware.pycromanager",
        "microscope_control.autofocus",
        "microscope_control.autofocus.core",
        "ppm_library",
        "ppm_library.imaging",
        "ppm_library.imaging.writer",
        "ppm_library.imaging.background",
        "skimage",
        "skimage.filters",
    ]:
        if mod not in sys.modules:
            mocks[mod] = MagicMock()
            sys.modules[mod] = mocks[mod]
    from microscope_command_server.acquisition import workflow as wf

    yield wf
    for mod in mocks:
        del sys.modules[mod]


def test_the_collection_does_not_reset_the_camera_to_neutral_itself():
    source = WORKFLOW.read_text()
    body = source[source.index("def simple_background_collection(") :]
    body = body[: body.index("\ndef ")]
    assert "set_rb_analog_gains(analog_red=1.0, analog_blue=1.0)" not in body
    assert "_leave_camera_after_background(" in body


def test_per_angle_ends_on_the_last_angles_calibration(workflow, monkeypatch):
    calls = []
    monkeypatch.setattr(
        workflow,
        "apply_jai_calibration_for_angle",
        lambda hw, cal, angle, per_angle=False, logger=None, exposure_scale=None: (
            calls.append((angle, per_angle)) or (True, {})
        ),
    )
    hardware = MagicMock()
    calibration = {"angles": {"uncrossed": {}}}

    workflow._leave_camera_after_background(
        hardware, "per_angle", calibration, 90.0, True, MagicMock()
    )

    assert calls == [(90.0, True)]
    hardware.camera.set_rb_analog_gains.assert_not_called()
    hardware.camera.disable_individual_exposure.assert_not_called()


def test_per_angle_falls_back_to_neutral_when_the_calibration_cannot_be_applied(
    workflow, monkeypatch
):
    monkeypatch.setattr(workflow, "apply_jai_calibration_for_angle", lambda *a, **k: (False, None))
    hardware = MagicMock()

    workflow._leave_camera_after_background(
        hardware, "per_angle", {"angles": {}}, 90.0, True, MagicMock()
    )

    hardware.camera.disable_individual_exposure.assert_called_once()
    hardware.camera.set_rb_analog_gains.assert_called_once_with(analog_red=1.0, analog_blue=1.0)


def test_simple_keeps_the_last_angles_settings(workflow):
    hardware = MagicMock()

    workflow._leave_camera_after_background(
        hardware, "simple", {"angles": {}}, 90.0, True, MagicMock()
    )

    hardware.camera.disable_individual_exposure.assert_not_called()
    hardware.camera.set_rb_analog_gains.assert_not_called()


def test_camera_awb_keeps_its_analog_gains(workflow):
    hardware = MagicMock()

    workflow._leave_camera_after_background(hardware, "camera_awb", None, 90.0, True, MagicMock())

    hardware.camera.disable_individual_exposure.assert_called_once()
    hardware.camera.set_rb_analog_gains.assert_not_called()
    hardware.camera.set_unified_gain.assert_called_once_with(1.0)
