"""The sunburst calibration states the image's white level; it is never guessed from the pixels.

ppm_library's radial calibration used to guess a bit depth from the brightest pixel of a
calibration image wider than 8 bits, so a dim 12-bit image was read as 10-bit. The server
knows the camera's significant bits when it takes the image and records them in the saved
file, so a later re-analysis of that file knows them too. With no known white level the
calibration refuses and says what to do.
"""

import logging
import sys
import types

import numpy as np
import pytest
import tifffile

from microscope_command_server.calibration import sunburst_workflow


class FakeCore:
    def __init__(self, bit_depth, pixel_type):
        self._bit_depth = bit_depth
        self._pixel_type = pixel_type

    def get_camera_device(self):
        return "Cam"

    def get_image_bit_depth(self):
        if self._bit_depth is None:
            raise RuntimeError("not reported")
        return self._bit_depth

    def get_bytes_per_pixel(self):
        return 2

    def get_image_width(self):
        return 16

    def get_image_height(self):
        return 16

    def get_device_property_names(self, camera):
        return ["PixelType"] if self._pixel_type else []

    def get_property(self, camera, name):
        return self._pixel_type


class FakeHardware:
    def __init__(self, image, bit_depth=16, pixel_type="Mono12p"):
        self.image = image
        self.core = FakeCore(bit_depth, pixel_type)
        self.camera = types.SimpleNamespace(supports_per_channel_exposure=lambda: False)

    def get_exposure(self):
        return 10.0

    def get_camera_name(self):
        return "Cam"

    def snap_image(self):
        return self.image, {}


@pytest.fixture
def library_calls(monkeypatch):
    """Stand in for ppm_library.calibration; record what the workflow hands it."""
    calls = {}

    class Result:
        samples = []
        r_squared = 0.99
        center = (8, 8)
        hue_offset = 0.0
        warnings = []

        def check_quality(self, expected_spokes):
            return []

        def save(self, path):
            pass

        def save_plot(self, path, image, calibrator, extra_info=None):
            calls["plot_dtype"] = image.dtype
            calls["plot_max"] = int(image.max())

    class RadialCalibrator:
        def __init__(self, **kwargs):
            pass

        def save_detection_mask(self, image, path, white_level=None):
            calls["mask_white_level"] = white_level

        def calibrate(self, image_path, center=None, debug_plot=False, white_level=None):
            calls["calibrate_white_level"] = white_level
            return Result()

    def to_uint8_rgb(image, source="image", white_level=None):
        calls["to_uint8_white_level"] = white_level
        return np.rint(image.astype(np.float64) * (255.0 / white_level)).astype(np.uint8)

    def recorded_white_level(path):
        with tifffile.TiffFile(str(path)) as tif:
            xml = tif.ome_metadata if tif.is_ome else None
        if not xml or 'SignificantBits="' not in xml:
            return None
        return float((1 << int(xml.split('SignificantBits="')[1].split('"')[0])) - 1)

    package = types.ModuleType("ppm_library")
    calibration = types.ModuleType("ppm_library.calibration")
    calibration.RadialCalibrator = RadialCalibrator
    imaging = types.ModuleType("ppm_library.imaging")
    ppm_image = types.ModuleType("ppm_library.imaging.ppm_image")
    ppm_image.to_uint8_rgb = to_uint8_rgb
    ppm_image.recorded_white_level = recorded_white_level
    for name, module in (
        ("ppm_library", package),
        ("ppm_library.calibration", calibration),
        ("ppm_library.imaging", imaging),
        ("ppm_library.imaging.ppm_image", ppm_image),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    return calls


def _run(tmp_path, hardware=None, **kwargs):
    return sunburst_workflow.run_sunburst_calibration(
        hardware,
        None,
        str(tmp_path),
        "ppm_20x",
        calibration_name="cal",
        logger=logging.getLogger("test"),
        **kwargs,
    )


def _dim_12_bit_image():
    # Brightest value 900: the pixel-based guess would have called this 10-bit (1023).
    image = np.full((16, 16, 3), 300, np.uint16)
    image[4:8, 4:8] = 900
    return image


def test_a_12_bit_camera_image_is_calibrated_with_white_level_4095(tmp_path, library_calls):
    result = _run(tmp_path, FakeHardware(_dim_12_bit_image(), bit_depth=16, pixel_type="Mono12p"))
    assert result["success"], result
    assert library_calls["calibrate_white_level"] == 4095
    assert library_calls["mask_white_level"] == 4095
    assert library_calls["to_uint8_white_level"] == 4095
    assert library_calls["plot_dtype"] == np.uint8
    assert library_calls["plot_max"] == round(900 * 255 / 4095)
    assert result["white_level"] == 4095


def test_the_saved_image_records_its_significant_bits_for_a_later_reanalysis(
    tmp_path, library_calls
):
    first = _run(tmp_path, FakeHardware(_dim_12_bit_image()))
    saved = first["image_path"]
    np.testing.assert_array_equal(tifffile.imread(saved), _dim_12_bit_image())
    library_calls.clear()
    again = _run(tmp_path, None, existing_image_path=saved)
    assert again["success"], again
    assert library_calls["calibrate_white_level"] == 4095


def test_an_8_bit_image_is_255_whatever_the_camera_says(tmp_path, library_calls):
    image = np.full((16, 16, 3), 200, np.uint8)
    result = _run(tmp_path, FakeHardware(image, bit_depth=None, pixel_type=None))
    assert result["success"], result
    assert library_calls["calibrate_white_level"] == 255
    assert "to_uint8_white_level" not in library_calls


def test_a_camera_that_reports_no_bit_depth_is_refused_with_what_to_do(tmp_path, library_calls):
    result = _run(tmp_path, FakeHardware(_dim_12_bit_image(), bit_depth=None, pixel_type=None))
    assert result["success"] is False
    assert "white level" in result["error"] and "bit depth" in result["error"]
    assert "calibrate_white_level" not in library_calls


def test_an_old_file_without_significant_bits_is_refused_on_reanalysis(tmp_path, library_calls):
    path = tmp_path / "old.tif"
    tifffile.imwrite(str(path), _dim_12_bit_image())
    result = _run(tmp_path, None, existing_image_path=str(path))
    assert result["success"] is False
    assert "white level" in result["error"] and "again" in result["error"]
    assert "calibrate_white_level" not in library_calls


def test_the_real_library_reads_back_what_the_server_records(tmp_path):
    ppm_image = pytest.importorskip("ppm_library.imaging.ppm_image")
    path = tmp_path / "cal_image.tif"
    sunburst_workflow._save_calibration_image(
        _dim_12_bit_image(), path, logging.getLogger("test"), significant_bits=12
    )
    assert ppm_image.recorded_white_level(path) == 4095
    np.testing.assert_array_equal(tifffile.imread(str(path)), _dim_12_bit_image())
