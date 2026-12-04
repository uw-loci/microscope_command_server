"""AF brightness doubling must start from a real exposure.

Channel-based modalities (widefield, LC-PolScope) never set ctx.exposure_90, the PPM 90-degree
angle exposure, so doubling it gave 0 ms: on MH_384 (2026-11-20) every dim autofocus frame was
"doubled" to 0.00 ms 57 times, leaving autofocus with a darker frame instead of a brighter one.
"""

from types import SimpleNamespace

from microscope_command_server.acquisition import workflow


class _Camera:
    def __init__(self, exposure_ms):
        self.exposure_ms = exposure_ms
        self.set_calls = []

    def get_exposure(self):
        return self.exposure_ms

    def set_exposure(self, ms):
        self.set_calls.append(ms)
        self.exposure_ms = ms


def _ctx(exposure_90):
    return SimpleNamespace(exposure_90=exposure_90, is_jai_camera=False, jai_calibration=None)


def test_a_channel_modality_doubles_the_camera_exposure():
    cam, ctx = _Camera(20.0), _ctx(0.0)
    assert workflow._double_af_exposure(ctx, cam) == 40.0
    assert cam.exposure_ms == 40.0
    assert ctx.exposure_90 == 0.0  # left alone: it switches on the PPM saturation guard


def test_an_angle_modality_doubles_its_angle_exposure():
    cam, ctx = _Camera(5.0), _ctx(12.0)
    assert workflow._double_af_exposure(ctx, cam) == 24.0
    assert ctx.exposure_90 == 24.0
    assert cam.exposure_ms == 24.0
