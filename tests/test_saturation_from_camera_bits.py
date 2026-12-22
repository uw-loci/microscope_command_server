"""Saturation and underexposure are judged against the camera's real full scale.

A 12-bit camera in 16-bit pixels clips at 4095. Limits of 64000 or 65000 "for uint16" are
never reached there: the tile saturation warning, the streaming-autofocus pre-flight and the
underexposure flag (which guessed 16-bit from p99 > 4096) all misread such a camera. They now
use the bits the camera delivers and fractions from the scope configuration; when either is
unknown the check is skipped.
"""

import logging
from types import SimpleNamespace

import numpy as np
import pytest
from microscope_imageprocessing import saturation

from microscope_command_server.acquisition import workflow
from microscope_command_server.calibration import camera_checks
from microscope_command_server.server.handlers import streaming_focus

SETTINGS = {"saturation": {"near_full_scale_fraction": 0.98, "autofocus_channel_fraction": 0.96}}


@pytest.fixture(autouse=True)
def clean_reference():
    saturation.clear_saturation_reference()
    yield
    saturation.clear_saturation_reference()


class Core:
    def __init__(self, bit_depth, pixel_type):
        self.bit_depth, self.pixel_type = bit_depth, pixel_type

    def get_camera_device(self):
        return "Cam"

    def get_image_bit_depth(self):
        if self.bit_depth is None:
            raise RuntimeError("not reported")
        return self.bit_depth

    def get_bytes_per_pixel(self):
        return 2

    def get_image_width(self):
        return 16

    def get_image_height(self):
        return 16

    def get_device_property_names(self, camera):
        return ["PixelFormat"] if self.pixel_type else []

    def get_property(self, camera, name):
        return self.pixel_type


def hardware(bit_depth=16, pixel_type="Mono12p", debayers=False):
    return SimpleNamespace(
        core=Core(bit_depth, pixel_type),
        get_exposure=lambda: 10.0,
        get_camera_name=lambda: "Cam",
        camera=SimpleNamespace(delivers_full_16_bit=lambda: debayers),
    )


def clipped_12_bit():
    return np.full((16, 16), 4095, np.uint16)


def test_a_clipped_12_bit_tile_is_reported_saturated():
    camera_checks.update_saturation_reference(hardware(), SETTINGS, logging.getLogger("t"))
    assert workflow._check_saturation(clipped_12_bit(), "tile", logging.getLogger("t")) == {
        "Gray": 100.0
    }
    assert streaming_focus._saturation_fraction(clipped_12_bit()) == 1.0


def test_the_reference_takes_the_smaller_of_bit_depth_and_pixel_format():
    camera_checks.update_saturation_reference(hardware(16, "Mono12p"), SETTINGS, None)
    assert saturation.significant_bits() == 12
    camera_checks.update_saturation_reference(hardware(16, "Mono16"), SETTINGS, None)
    assert saturation.significant_bits() == 16


def test_a_debayering_camera_is_judged_against_full_16_bit():
    camera_checks.update_saturation_reference(hardware(14, None, debayers=True), SETTINGS, None)
    assert saturation.significant_bits() == 16
    assert workflow._check_saturation(clipped_12_bit(), "tile", logging.getLogger("t")) == {
        "Gray": 0.0
    }


def test_unknown_bits_skip_the_checks(caplog):
    with caplog.at_level(logging.WARNING):
        camera_checks.update_saturation_reference(
            hardware(None, None), SETTINGS, logging.getLogger("t")
        )
        assert workflow._check_saturation(clipped_12_bit(), "tile", logging.getLogger("t")) is None
        assert streaming_focus._saturation_fraction(clipped_12_bit()) == 0.0
    assert any("bit depth" in r.getMessage() for r in caplog.records)


def test_a_configuration_without_the_fractions_skips_the_checks_and_names_the_key(caplog):
    with caplog.at_level(logging.WARNING):
        camera_checks.update_saturation_reference(hardware(), {}, logging.getLogger("t"))
        assert workflow._check_saturation(clipped_12_bit(), "tile", logging.getLogger("t")) is None
    assert any("saturation.near_full_scale_fraction" in r.getMessage() for r in caplog.records)


def test_8_bit_tiles_keep_their_limit_of_250():
    camera_checks.update_saturation_reference(hardware(8, None), SETTINGS, None)
    image = np.full((10, 10, 3), 249, np.uint8)
    image[0, 0] = 250
    assert workflow._check_saturation(image, "tile", logging.getLogger("t")) == {
        "R": 1.0,
        "G": 1.0,
        "B": 1.0,
    }


def test_underexposure_uses_the_camera_bits_not_the_pixel_values():
    # p99 of 1200 on a 12-bit camera is 29 % of full scale: not underexposed for PPM
    # (limit 60/255 = 23.5 %); 800 is 19.5 %, underexposed. The old rule saw "<= 4096, so
    # 8-bit", compared both with 60 and called neither underexposed.
    stats = {"p99_gray": 1200.0}
    camera_checks.update_saturation_reference(hardware(16, "Mono12p"), SETTINGS, None)
    assert workflow._stats_underexposed(stats, "ppm_20x") is False
    assert workflow._stats_underexposed({"p99_gray": 800.0}, "ppm_20x") is True
    camera_checks.update_saturation_reference(hardware(16, "Mono16"), SETTINGS, None)
    assert workflow._stats_underexposed(stats, "ppm_20x") is True


def test_underexposure_is_not_claimed_when_the_bits_are_unknown():
    assert workflow._stats_underexposed({"p99_gray": 5.0}, "ppm_20x") is False


def _warnings(caplog):
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]


def test_a_missing_saturation_block_is_warned_about_when_the_configuration_loads(caplog):
    # A rig that updated the server but not its configuration must see this at CONFIG,
    # not only when the first check is skipped.
    with caplog.at_level(logging.INFO):
        camera_checks.update_saturation_reference(hardware(), {}, logging.getLogger("t"))
    lines = [w for w in _warnings(caplog) if "will be skipped" in w]
    assert len(lines) == 1, _warnings(caplog)
    assert "saturation.near_full_scale_fraction" in lines[0]
    assert "saturation.autofocus_channel_fraction" in lines[0]


def test_an_unknown_bit_depth_is_warned_about_when_the_configuration_loads(caplog):
    with caplog.at_level(logging.INFO):
        camera_checks.update_saturation_reference(
            hardware(None, None), SETTINGS, logging.getLogger("t")
        )
    lines = [w for w in _warnings(caplog) if "will be skipped" in w]
    assert len(lines) == 1 and "bit depth" in lines[0], _warnings(caplog)


def test_a_complete_reference_warns_about_nothing(caplog):
    with caplog.at_level(logging.INFO):
        camera_checks.update_saturation_reference(hardware(), SETTINGS, logging.getLogger("t"))
    assert _warnings(caplog) == []


class CountingCore(Core):
    def __init__(self):
        super().__init__(16, "Mono12p")
        self.property_listings = 0

    def get_device_property_names(self, camera):
        self.property_listings += 1
        return super().get_device_property_names(camera)


def _config_step(hw, settings):
    from microscope_command_server.server.handlers.system import apply_active_detector

    manager = SimpleNamespace(active_detector=None)
    return apply_active_detector(manager, hw, settings)


def test_one_config_sets_and_warns_about_the_reference_once(caplog):
    import inspect

    from microscope_command_server.server.handlers import system

    # The detector step is the one place a CONFIG sets the reference.
    assert "_update_saturation(" not in inspect.getsource(system.handle_config)
    hw = hardware()
    hw._active_detector_id, hw._camera_name = "DET", "Cam"
    with caplog.at_level(logging.INFO):
        _config_step(hw, {})
    assert len([w for w in _warnings(caplog) if "will be skipped" in w]) == 1
    assert len([r for r in caplog.records if "Saturation reference:" in r.getMessage()]) == 1


def test_a_repeated_config_for_the_same_camera_does_not_list_its_properties_again():
    # Auxiliary connections re-send CONFIG on every reconnect; listing every camera property
    # while a sequence acquisition streams has timed the client out before (OWS3, 2026-04-09).
    hw = hardware()
    hw.core = CountingCore()
    hw._active_detector_id, hw._camera_name = "DET", "Cam"
    _config_step(hw, SETTINGS)
    assert hw.core.property_listings == 1
    _config_step(hw, SETTINGS)
    _config_step(hw, {"saturation": {"near_full_scale_fraction": 0.9}})
    assert hw.core.property_listings == 1
    assert saturation.significant_bits() == 12
    assert saturation.near_saturation_level(clipped_12_bit()) == pytest.approx(0.9 * 4095)
    hw._active_detector_id = "OTHER"
    _config_step(hw, SETTINGS)
    assert hw.core.property_listings == 2
