"""Streaming AF names the objective from the pixel size only when one objective fits it.

OWS3's water and oil 40x share 0.16 um, and its water and oil 60x share 0.11 um.
"""

from microscope_command_server.server.handlers import streaming_focus as sf


class _Core:
    def __init__(self, px):
        self.px = px

    def get_pixel_size_um(self):
        return self.px


SETTINGS = {
    "hardware": {
        "objectives": [
            {"id": "0.5NA_AIR_10x", "pixel_size_xy_um": {"CAM": 0.653}},
            {"id": "1.15NA_WATER_LWD_40x", "pixel_size_xy_um": {"CAM": 0.16}},
            {"id": "1.3NA_OIL_40x", "pixel_size_xy_um": {"CAM": 0.16}},
        ]
    }
}


def test_a_pixel_size_two_objectives_share_names_neither():
    assert sf._resolve_objective(_Core(0.16), SETTINGS, None) == (None, "unknown")


def test_a_pixel_size_one_objective_has_names_it():
    assert sf._resolve_objective(_Core(0.653), SETTINGS, None) == ("0.5NA_AIR_10x", "pixel-match")


def test_the_client_objective_wins():
    assert sf._resolve_objective(_Core(0.16), SETTINGS, "1.3NA_OIL_40x") == (
        "1.3NA_OIL_40x",
        "client",
    )


def test_the_last_objective_change_settles_a_shared_pixel_size():
    settings = dict(SETTINGS, objective_in_use="1.3NA_OIL_40x")
    assert sf._resolve_objective(_Core(0.16), settings, None) == (
        "1.3NA_OIL_40x",
        "pixel-match+objective-change",
    )


def test_an_objective_change_the_pixel_size_contradicts_is_not_used():
    settings = dict(SETTINGS, objective_in_use="0.5NA_AIR_10x")
    assert sf._resolve_objective(_Core(0.16), settings, None) == (None, "unknown")
