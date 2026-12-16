"""The focus Z the slide's reference points predict at a tile, and the band autofocus may use.

PPM 2026-12-16, gLiver_L006: tissue focus about 110-160 um, a five-point setup plane, insert
sample-side limit -200 um, 20x search range 40 um. An autofocus asked for Z = -350.9 um and
another accepted a false peak at about 90 um; both are far outside the band built here.
"""

import math

import pytest

from microscope_command_server.acquisition import z_reference as zr

SETTINGS = zr.ZBandSettings(
    tissue_height_um=3.0,
    min_prediction_error_um=1.0,
    plane_min_spread_um=500.0,
    max_slide_tilt_um_per_mm=6.2,
)


# A plane z = 150 + 2.6 um/mm in x - 1.0 um/mm in y, five points over a 20 x 10 mm slide.
def _plane_z(x, y):
    return 150.0 + 2.6e-3 * x - 1.0e-3 * y


PLANE_POINTS = [
    (x, y, _plane_z(x, y))
    for x, y in [(0.0, 0.0), (20000.0, 0.0), (0.0, 10000.0), (20000.0, 10000.0), (10000.0, 5000.0)]
]


def test_parse_reads_points_and_rejects_malformed_text():
    assert zr.parse_z_reference("1,2,3; 4.5,-6,7.25;") == [(1.0, 2.0, 3.0), (4.5, -6.0, 7.25)]
    for bad in ("", "1,2", "1,2,3,4", "a,b,c", "1,2,nan"):
        with pytest.raises(ValueError):
            zr.parse_z_reference(bad)


def test_a_plane_through_well_spread_points_predicts_with_its_floor_error_at_the_centre():
    ref = zr.ZReference(PLANE_POINTS, SETTINGS)
    assert ref.has_plane
    p = ref.predict(10000.0, 5000.0)
    assert p.source == "plane"
    assert p.z == pytest.approx(_plane_z(10000.0, 5000.0), abs=1e-6)
    # Exact plane: residual RMS 0, so the error is the floor times sqrt(1 + 1/n).
    assert p.error_um == pytest.approx(
        SETTINGS.min_prediction_error_um * math.sqrt(1 + 1 / 5), rel=1e-6
    )


def test_the_error_grows_when_the_tile_lies_outside_the_points():
    ref = zr.ZReference(PLANE_POINTS, SETTINGS)
    inside = ref.predict(15000.0, 5000.0).error_um
    outside = ref.predict(60000.0, 5000.0).error_um
    far = ref.predict(110000.0, 5000.0).error_um
    assert inside < outside < far
    assert ref.predict(60000.0, 5000.0).z == pytest.approx(_plane_z(60000.0, 5000.0), abs=1e-6)


def test_residual_scatter_raises_the_error_above_the_floor():
    noisy = [(x, y, z + d) for (x, y, z), d in zip(PLANE_POINTS, [3.0, -3.0, -3.0, 3.0, 0.0])]
    ref = zr.ZReference(noisy, SETTINGS)
    assert ref.predict(10000.0, 5000.0).error_um > 2.0


def test_collinear_or_bunched_points_use_the_nearest_point():
    line = [(0.0, 0.0, 100.0), (5000.0, 0.0, 110.0), (10000.0, 0.0, 120.0)]
    ref = zr.ZReference(line, SETTINGS)
    assert not ref.has_plane
    p = ref.predict(5100.0, 2000.0)
    assert p.source == "nearest point"
    assert p.z == 110.0
    dist_mm = math.hypot(100.0, 2000.0) / 1000.0
    assert p.error_um == pytest.approx(
        SETTINGS.min_prediction_error_um + SETTINGS.max_slide_tilt_um_per_mm * dist_mm
    )
    bunched = [(0.0, 0.0, 100.0), (200.0, 0.0, 101.0), (0.0, 200.0, 99.0)]
    assert not zr.ZReference(bunched, SETTINGS).has_plane
    assert not zr.ZReference([(0.0, 0.0, 100.0)], SETTINGS).has_plane


def test_band_half_width_is_search_range_plus_twice_the_error_plus_tissue():
    ref = zr.ZReference(PLANE_POINTS, SETTINGS)
    band = ref.band_at(10000.0, 5000.0, search_range_um=40.0)
    err = ref.predict(10000.0, 5000.0).error_um
    half = 40.0 + 2 * err + SETTINGS.tissue_height_um
    assert band.half_width_um == pytest.approx(half)
    z = _plane_z(10000.0, 5000.0)
    assert band.bounds == pytest.approx((z - half, z + half))
    # 20x on PPM: about +/-44 um, which never reaches the 90 um false peak or -350.9.
    assert 43.0 < half < 47.0
    assert band.side_of(90.0) == "low"
    assert band.side_of(-350.9) == "low"
    assert band.side_of(z) is None


def test_band_is_cut_by_stage_travel_and_by_the_insert_on_the_sample_side():
    ref = zr.ZReference([(0.0, 0.0, -180.0)], SETTINGS)
    # PPM: retract_sign positive, so the insert limit -200 is a floor.
    band = ref.band_at(
        0.0, 0.0, 40.0, stage_low=-350.0, stage_high=400.0, insert_z_limit=-200.0, retract_sign=+1.0
    )
    assert band.low == -200.0
    assert band.high == pytest.approx(-180.0 + band.half_width_um)
    assert band.predicted_z == -180.0
    # Retract sign unknown: the side is read off the predicted focus.
    unknown = ref.band_at(0.0, 0.0, 40.0, insert_z_limit=-200.0, retract_sign=None)
    assert unknown.low == -200.0
    # Stage travel cuts the band too.
    travel = ref.band_at(0.0, 0.0, 40.0, stage_low=-190.0)
    assert travel.low == -190.0


def test_a_band_the_limits_exclude_collapses_onto_the_limit_and_holds_the_prediction_there():
    ref = zr.ZReference([(0.0, 0.0, 150.0)], SETTINGS)
    band = ref.band_at(0.0, 0.0, 40.0, insert_z_limit=300.0, retract_sign=+1.0)
    assert band.empty
    assert band.low == band.high == 300.0
    assert band.predicted_z == 300.0
    assert band.raw_predicted_z == 150.0


def test_stage_limits_come_from_the_yaml_and_missing_ones_are_none():
    assert zr.stage_z_limits({"stage": {"limits": {"z_um": {"low": -350, "high": 400}}}}) == (
        -350.0,
        400.0,
    )
    assert zr.stage_z_limits({}) == (None, None)
    assert zr.stage_z_limits(None) == (None, None)


def test_settings_come_from_the_yaml_section():
    settings, problem = zr.ZBandSettings.from_section(
        {
            "tissue_height_um": 3,
            "min_prediction_error_um": 1,
            "plane_min_spread_um": 500,
            "max_slide_tilt_um_per_mm": 6.2,
        }
    )
    assert problem is None
    assert settings.max_slide_tilt_um_per_mm == 6.2


def test_a_missing_or_bad_section_turns_the_band_off_with_a_reason():
    assert zr.ZBandSettings.from_section(None) == (None, "autofocus YAML has no z_band section")
    settings, problem = zr.ZBandSettings.from_section({"tissue_height_um": 3})
    assert settings is None and "min_prediction_error_um" in problem
    settings, problem = zr.ZBandSettings.from_section(
        {
            "tissue_height_um": -1,
            "min_prediction_error_um": 1,
            "plane_min_spread_um": 500,
            "max_slide_tilt_um_per_mm": 6,
        }
    )
    assert settings is None and "tissue_height_um" in problem
