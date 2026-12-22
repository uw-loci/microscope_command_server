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
    slide_tilt_um_per_mm=3.0,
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


def test_well_spread_points_predict_the_plane_with_nearly_the_floor_error():
    ref = zr.ZReference(PLANE_POINTS, SETTINGS)
    p = ref.predict(10000.0, 5000.0)
    assert p.z == pytest.approx(_plane_z(10000.0, 5000.0), abs=0.1)
    assert p.error_um == pytest.approx(
        SETTINGS.min_prediction_error_um * math.sqrt(1 + 1 / 5), rel=0.01
    )
    t = ref.tilt()
    assert (t["x"], t["y"]) == pytest.approx((2.6, -1.0), abs=0.05)


def test_one_point_leaves_the_tilt_unknown_in_every_direction():
    ref = zr.ZReference([(0.0, 0.0, 150.0)], SETTINGS)
    for x, y in [(12000.0, 0.0), (0.0, 12000.0)]:
        p = ref.predict(x, y)
        assert p.z == 150.0
        assert p.error_um == pytest.approx(math.sqrt(2 * 1.0**2 + (3.0 * 12) ** 2), rel=1e-6)


def test_two_distant_points_teach_the_tilt_along_their_line_and_nothing_across_it():
    ref = zr.ZReference([(0.0, 0.0, 150.0), (10000.0, 0.0, 170.0)], SETTINGS)
    along = ref.predict(12000.0, 0.0)
    across = ref.predict(5000.0, 6000.0)
    assert along.z == pytest.approx(174.0, abs=0.5)
    assert along.error_um < 2.5
    assert across.z == pytest.approx(160.0, abs=0.5)
    # Across the line the tilt is as unknown as with one point: 3 um/mm over 6 mm.
    assert across.error_um == pytest.approx(18.0, rel=0.02)


def test_two_close_points_teach_almost_nothing():
    ref = zr.ZReference([(0.0, 0.0, 150.0), (100.0, 0.0, 151.0)], SETTINGS)
    one = zr.ZReference([(0.0, 0.0, 150.0)], SETTINGS)
    p = ref.predict(12000.0, 0.0)
    assert p.error_um > 0.9 * one.predict(12000.0, 0.0).error_um
    # A line through them would put this tile 120 um higher.
    assert p.z == pytest.approx(150.5, abs=12.0)


def test_heights_no_slide_could_have_widen_the_band_instead_of_setting_a_slope():
    """60 um apart over 1 mm: tissue is odd or one focus is false. A line would predict -570 um."""
    ref = zr.ZReference([(0.0, 0.0, 150.0), (1000.0, 0.0, 90.0)], SETTINGS)
    assert ref.points_disagree
    p = ref.predict(12000.0, 0.0)
    assert 90.0 <= p.z <= 150.0
    assert p.error_um > 40.0
    near = ref.predict(500.0, 0.0)
    assert abs(near.z - 150.0) < 2 * near.error_um and abs(near.z - 90.0) < 2 * near.error_um


def test_a_steep_but_consistent_slide_is_believed():
    """9.6 um/mm, the steepest well-fitted slide in the logs, from five points on a plane."""
    points = [(x, y, 100.0 + 9.6e-3 * x) for x, y, _ in PLANE_POINTS]
    ref = zr.ZReference(points, SETTINGS)
    assert not ref.points_disagree
    p = ref.predict(20000.0, 5000.0)
    assert p.z == pytest.approx(292.0, abs=1.0)
    assert p.error_um < 2.0


def test_scatter_about_the_plane_raises_the_error_above_the_floor():
    noisy = [(x, y, z + d) for (x, y, z), d in zip(PLANE_POINTS, [3.0, -3.0, -3.0, 3.0, 0.0])]
    assert zr.ZReference(noisy, SETTINGS).predict(10000.0, 5000.0).error_um > 2.0


def test_the_log_line_says_how_well_the_tilt_is_known_each_way():
    text = zr.ZReference([(0.0, 0.0, 150.0), (10000.0, 0.0, 170.0)], SETTINGS).describe()
    assert "tilt X +2.0" in text and "along 0 deg" in text and "+/- 6.0 across" in text
    assert "one point shows no tilt" in zr.ZReference([(0.0, 0.0, 1.0)], SETTINGS).describe()


def test_tiles_that_touch_are_one_piece_and_a_gap_makes_two():
    row = [(450.0 * i, 0.0) for i in range(4)]
    assert list(zr.tissue_pieces(row + [(1800.0, 360.0)], 640.0)) == [0] * 5
    assert list(zr.tissue_pieces(row + [(5000.0, 0.0), (5450.0, 0.0)], 640.0)) == [0] * 4 + [1] * 2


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
            "slide_tilt_um_per_mm": 3.0,
        }
    )
    assert problem is None
    assert settings.slide_tilt_um_per_mm == 3.0


def test_a_missing_or_bad_section_turns_the_band_off_with_a_reason():
    assert zr.ZBandSettings.from_section(None) == (None, "autofocus YAML has no z_band section")
    settings, problem = zr.ZBandSettings.from_section({"tissue_height_um": 3})
    assert settings is None and "min_prediction_error_um" in problem
    settings, problem = zr.ZBandSettings.from_section(
        {
            "tissue_height_um": -1,
            "min_prediction_error_um": 1,
            "slide_tilt_um_per_mm": 3,
        }
    )
    assert settings is None and "tissue_height_um" in problem
    settings, problem = zr.ZBandSettings.from_section(
        {"tissue_height_um": 3, "min_prediction_error_um": 0, "slide_tilt_um_per_mm": 3}
    )
    assert settings is None and "above zero" in problem
