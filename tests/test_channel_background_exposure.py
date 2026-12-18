"""A channel with no exposure in the config gets no background, not one taken at a made-up 100 ms.

The channel background collector takes each channel's background at the exposure the profile
acquires it with. When the config gave none it used 100 ms, so the saved background did not
match the acquisition it would later divide. Now that channel is skipped with an ERROR naming
the missing setting; the other channels are still collected.
"""

import logging
from types import SimpleNamespace

import numpy as np

from microscope_command_server.acquisition.workflow import _collect_channel_backgrounds


def _hardware(exposures):
    return SimpleNamespace(
        core=SimpleNamespace(
            set_property=lambda *a: None,
            wait_for_device=lambda *a: None,
            get_property=lambda *a: "0",
        ),
        snap_image=lambda **_: (np.full((4, 4), 500, np.uint16), {}),
        set_exposure=lambda ms: exposures.append(ms),
        get_exposure=lambda: exposures[-1],
        get_camera_name=lambda: "Cam",
        get_pixel_size_um=lambda: 0.5,
    )


def _settings():
    return {
        "acquisition_profiles": {"fluorescence_20x": {"modality": "fluorescence"}},
        "modalities": {
            "fluorescence": {
                "channels": [
                    {"id": "DAPI", "exposure_ms": 30},
                    {"id": "FITC"},
                    {"id": "TRITC", "exposure_ms": 0},
                ]
            }
        },
    }


def test_a_channel_without_an_exposure_is_skipped_and_named(tmp_path, caplog):
    exposures = []
    with caplog.at_level(logging.ERROR):
        _collect_channel_backgrounds(
            ["DAPI", "FITC", "TRITC"],
            str(tmp_path),
            "fluorescence",
            "fluorescence_20x",
            _hardware(exposures),
            _settings(),
            lambda *a: None,
            logging.getLogger("t"),
            None,
            None,
        )
    assert exposures == [30.0], f"exposures written to the camera: {exposures}"
    written = sorted(p.name for p in tmp_path.rglob("*.tif"))
    assert any("DAPI" in name for name in written), written
    assert not any("FITC" in name or "TRITC" in name for name in written), written
    errors = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
    for channel in ("FITC", "TRITC"):
        assert any(channel in e and "exposure_ms" in e for e in errors), errors
