"""Autofocus inside the band the slide's reference points allow, in the acquisition loop.

PPM 2026-12-16, slide gLiver_L006 (focus about 150 um, insert sample-side limit -200 um):
- 11:03 the first full autofocus of a region (tile 1, 19.9% tissue) accepted a false peak at
  about 90 um, and every later tile was seeded from it: out of focus.
- 04:20 an autofocus asked the stage for Z = -350.9 um; "Position out of range" ended the run.
A failed search's fallback Z (the hint) was also recorded as a measured focus and seeded the
tiles around it. The fake scope below stands in for microscope_control: given ``z_bounds`` it
keeps every window inside them, as PycromanagerHardware.autofocus does, and reports a
focus it could not reach as ``at_bound``.
"""

import logging
import types
from pathlib import Path

import numpy as np
import pytest

from microscope_command_server.acquisition import workflow as wf
from microscope_control.hardware import Position

FOCUS_Z = 150.0
FALSE_PEAK_Z = 90.0
SEARCH_RANGE = 40.0
# Five setup points on a flat slide at 150 um, spread over 20 x 10 mm.
REFERENCE = [
    (x, y, FOCUS_Z)
    for x, y in [(0.0, 0.0), (20000.0, 0.0), (0.0, 10000.0), (20000.0, 10000.0), (10000.0, 5000.0)]
]
# Tiles 2 mm apart along X, inside the reference points.
TILE_XY = [(1000.0 + 2000.0 * i, 5000.0) for i in range(8)]
# The rest of the region, so the tiles and the reference points are one connected piece.
REGION_XY = [(450.0 * i, 360.0 * j) for i in range(46) for j in range(29)]


def _fail(z, at_bound=None, message="no focus peak"):
    return {
        "success": False,
        "message": message,
        "quality_score": 0.1,
        "peak_prominence": 0.1,
        "attempted_z": z,
        "at_bound": at_bound,
    }


class FakeScope:
    """Stage + camera + autofocus. ``peak`` is where the score peaks (focus or a false one).

    ``honor_bounds`` False makes autofocus return the peak whatever bounds it was given,
    the defensive case of a caller or hardware that ignores them.
    """

    def __init__(self, peak=FOCUS_Z, honor_bounds=True, z=0.0, raise_on_af=None):
        self.x, self.y, self.z = 0.0, 0.0, z
        self.peak = peak
        self.honor_bounds = honor_bounds
        self.raise_on_af = raise_on_af
        self.af_calls = []
        self.sweep_calls = []
        self.z_moves = []
        self.last_autofocus_validation = {"peak_prominence": 2.0}

    def get_current_position(self):
        return Position(self.x, self.y, self.z)

    def move_to_position(self, pos):
        if pos.x is not None:
            self.x = pos.x
        if pos.y is not None:
            self.y = pos.y
        if pos.z is not None:
            self.z = pos.z
            self.z_moves.append(pos.z)

    def move_xy_no_wait(self, x, y):
        self.x, self.y = x, y

    def snap_image(self):
        return np.full((8, 8), 128, dtype=np.uint8), {}

    def get_fov(self):
        return (500.0, 400.0)

    def autofocus(self, **kw):
        self.af_calls.append(kw)
        if self.raise_on_af is not None:
            raise self.raise_on_af
        bounds = kw.get("z_bounds")
        if bounds is not None and self.honor_bounds:
            low, high = bounds
            if self.peak < low:
                self.z = low
                return _fail(low, "low")
            if self.peak > high:
                self.z = high
                return _fail(high, "high")
        self.z = float(self.peak)
        return float(self.peak)

    def autofocus_sweep_drift_check(self, **kw):
        self.sweep_calls.append(kw)
        bounds = kw.get("z_bounds")
        z = float(self.peak)
        if bounds is not None and self.honor_bounds:
            z = min(max(z, bounds[0]), bounds[1])
        self.z = z
        return z


class _Strategy:
    def __init__(self):
        from microscope_control.autofocus.strategies import StrategyFailureMode

        self.on_failure = StrategyFailureMode.DEFER

    def brightness_acceptable(self, img):
        return True, {}

    def is_valid(self, img, logger_=None):
        return True, {}


def _ctx(scope, tmp_path, reference=True, hint_z=None, z_stack=False, n_tiles=len(TILE_XY)):
    positions = [(Position(x, y, 0.0), f"{i}.tif") for i, (x, y) in enumerate(TILE_XY[:n_tiles])]
    ctx = wf.AcquisitionContext(
        params={"angles": [], "exposures": []},
        hardware=scope,
        config_manager=None,
        logger=logging.getLogger("test_z_band"),
        client_addr=("test", 0),
        output_path=Path(tmp_path),
        modality="ppm",
        mod_config=types.SimpleNamespace(autofocus_angle=None),
        ppm_settings={
            "stage": {
                "limits": {"z_um": {"low": -350, "high": 400}},
                "focus": {"retract_sign": "positive"},
            }
        },
        positions=positions,
        xy_positions=np.array(TILE_XY[:n_tiles] + REGION_XY),
    )
    ctx.af_strategy = _Strategy()
    ctx.af_strategy_name = "fake"
    ctx.af_search_range = SEARCH_RANGE
    ctx.af_positions = [0]
    ctx.af_min_distance = 500.0
    ctx.is_cancelled = lambda: False
    ctx.request_manual_focus = lambda retries: "skip"
    ctx.hint_z = hint_z
    ctx.z_stack_enabled = z_stack
    if reference:
        # The flags as the parser leaves them in params, applied the way the run applies them.
        ctx.params["z_reference"] = list(REFERENCE)
        ctx.params["z_limit"] = -200.0
        from microscope_command_server.acquisition.z_reference import ZBandSettings

        ctx.z_band_settings = ZBandSettings(
            tissue_height_um=3.0,
            min_prediction_error_um=1.0,
            slide_tilt_um_per_mm=3.0,
        )
        if hasattr(wf, "_apply_z_reference"):
            wf._apply_z_reference(ctx)
    return ctx


def _tile(ctx, idx):
    x, y = TILE_XY[idx]
    pos = Position(x, y, 0.0)
    ctx.dynamic_af_positions.add(idx)
    return wf._handle_tile_autofocus(ctx, idx, pos, f"{idx}.tif"), pos


def _recorded_z(ctx):
    return [z for _, _, z in ctx.completed_af_positions]


# --- the 11:03 false peak -------------------------------------------------------------


def test_a_false_peak_far_below_the_prediction_is_never_reached_by_the_initial_autofocus(tmp_path):
    scope = FakeScope(peak=FALSE_PEAK_Z)
    ctx = _ctx(scope, tmp_path, hint_z=150.7)
    wf._run_pre_acquisition_autofocus(ctx)
    # The search was told to stay in the band, and the stage never went near 90 um.
    assert scope.af_calls and scope.af_calls[-1].get("z_bounds") is not None
    low, high = scope.af_calls[-1]["z_bounds"]
    assert low > FALSE_PEAK_Z + 5.0 and high < FOCUS_Z + 60.0
    assert min(scope.z_moves) >= low
    # The tile is imaged at the predicted Z, which is not a measurement.
    assert scope.z == pytest.approx(FOCUS_Z)
    assert FALSE_PEAK_Z not in _recorded_z(ctx)
    assert ctx.completed_af_positions == []
    assert ctx.last_accepted_af_z is None


def test_a_false_peak_from_a_tile_autofocus_does_not_seed_later_tiles(tmp_path):
    scope = FakeScope(peak=FALSE_PEAK_Z)
    ctx = _ctx(scope, tmp_path)
    (needs_af, af_type, _, af_failed, _), _ = _tile(ctx, 1)
    assert needs_af and af_failed
    assert scope.af_calls[-1].get("z_bounds") is not None
    assert scope.z == pytest.approx(FOCUS_Z)
    assert ctx.completed_af_positions == []
    assert ctx.last_accepted_af_z is None
    # The next tile starts from the prediction, not from 90 um.
    scope.peak = FOCUS_Z
    _tile(ctx, 2)
    assert all(z > FALSE_PEAK_Z + 5.0 for z in scope.z_moves)


def test_an_out_of_band_result_from_a_search_that_ignored_the_bounds_is_not_a_seed(tmp_path):
    scope = FakeScope(peak=FALSE_PEAK_Z, honor_bounds=False)
    ctx = _ctx(scope, tmp_path)
    (_, af_type, _, af_failed, _), _ = _tile(ctx, 1)
    assert af_failed
    assert FALSE_PEAK_Z not in _recorded_z(ctx)
    assert ctx.last_accepted_af_z is None
    assert scope.z == pytest.approx(FOCUS_Z)


def test_an_in_band_focus_is_measured_and_recorded(tmp_path):
    scope = FakeScope(peak=FOCUS_Z + 8.0)
    ctx = _ctx(scope, tmp_path)
    (_, af_type, _, af_failed, _), _ = _tile(ctx, 1)
    assert af_type == "standard" and not af_failed
    assert _recorded_z(ctx) == [pytest.approx(FOCUS_Z + 8.0)]
    assert ctx.last_accepted_af_z == pytest.approx(FOCUS_Z + 8.0)


# --- a fallback is never a measured focus (with or without a reference) ---------------


def test_a_failed_initial_autofocus_does_not_record_its_fallback_as_focus(tmp_path):
    class NoPeak(FakeScope):
        def autofocus(self, **kw):
            self.af_calls.append(kw)
            return _fail(self.z)

    scope = NoPeak()
    ctx = _ctx(scope, tmp_path, reference=False, hint_z=150.7)
    wf._run_pre_acquisition_autofocus(ctx)
    assert scope.z == pytest.approx(150.7)
    assert ctx.completed_af_positions == []
    assert ctx.last_accepted_af_z is None
    # The next tile's seed is not the unmeasured hint taken for a focus.
    _tile(ctx, 1)
    assert scope.af_calls[-1] is not None


# --- 04:20: a Z outside the travel ends one tile's search, not the run ----------------


def test_position_out_of_range_inside_a_tile_autofocus_is_a_failed_autofocus(tmp_path):
    scope = FakeScope(raise_on_af=ValueError("Position out of range: Z=-350.9"))
    ctx = _ctx(scope, tmp_path, reference=False)
    ctx.last_accepted_af_z = 151.0
    (needs_af, af_type, _, af_failed, _), _ = _tile(ctx, 1)
    assert af_failed
    assert scope.z == pytest.approx(151.0)
    assert ctx.completed_af_positions == []


def test_position_out_of_range_with_a_reference_falls_back_to_the_prediction(tmp_path):
    scope = FakeScope(raise_on_af=ValueError("Position out of range"))
    ctx = _ctx(scope, tmp_path)
    (_, _, _, af_failed, _), _ = _tile(ctx, 1)
    assert af_failed
    assert scope.z == pytest.approx(FOCUS_Z)


# --- seed moves are clamped into the band ---------------------------------------------


def test_a_seed_far_outside_the_band_is_clamped_into_it(tmp_path):
    scope = FakeScope(peak=FOCUS_Z)
    ctx = _ctx(scope, tmp_path, hint_z=-330.9)
    wf._run_pre_acquisition_autofocus(ctx)
    assert min(scope.z_moves) > FOCUS_Z - 60.0


# --- suspected Z-frame shift -----------------------------------------------------------


def _three_far_tiles(ctx):
    for idx in (1, 3, 5):  # 4 mm apart
        _tile(ctx, idx)


def test_focus_beyond_the_band_on_one_side_at_three_places_stops_a_2d_run(tmp_path):
    scope = FakeScope(peak=FOCUS_Z + 400.0)  # the stage frame moved by +400 um
    ctx = _ctx(scope, tmp_path)
    with pytest.raises(Exception, match="re-zeroed"):
        _three_far_tiles(ctx)


def test_measured_offsets_beyond_half_the_band_that_agree_stop_a_2d_run(tmp_path):
    scope = FakeScope(peak=FOCUS_Z - 35.0)
    ctx = _ctx(scope, tmp_path)
    with pytest.raises(Exception, match="re-zeroed"):
        _three_far_tiles(ctx)


def test_a_z_stack_is_never_stopped_for_a_frame_shift(tmp_path):
    scope = FakeScope(peak=FOCUS_Z + 400.0)
    ctx = _ctx(scope, tmp_path, z_stack=True)
    _three_far_tiles(ctx)
    assert ctx.completed_af_positions == []


def test_three_shifted_results_within_one_mm_do_not_stop_the_run(tmp_path):
    scope = FakeScope(peak=FOCUS_Z + 400.0)
    ctx = _ctx(scope, tmp_path)
    for idx in (1, 1, 1):
        _tile(ctx, idx)


# --- the wire flags and the trace record -----------------------------------------------

REQUIRED = "--yaml c.yml --projects /p --sample s --scan-type ppm_20x_1 --region r"


def test_the_acquisition_message_carries_the_reference_points_and_the_insert_limit():
    params = wf.parse_acquisition_message(
        f'{REQUIRED} --z-reference "0,0,150;20000,0,152.5;0,10000,149" --z-limit -200 ENDOFSTR'
    )
    assert params["z_reference"] == [
        (0.0, 0.0, 150.0),
        (20000.0, 0.0, 152.5),
        (0.0, 10000.0, 149.0),
    ]
    assert params["z_limit"] == -200.0
    plain = wf.parse_acquisition_message(f"{REQUIRED} ENDOFSTR")
    assert "z_reference" not in plain and "z_limit" not in plain


def test_a_fallback_tile_is_marked_in_the_log_and_the_trace(tmp_path, caplog):
    from microscope_command_server.server.af_events import AF_EVENTS

    trace = tmp_path / "af_trace.ndjson"
    AF_EVENTS.attach_file(trace)
    try:
        scope = FakeScope(peak=FALSE_PEAK_Z)
        ctx = _ctx(scope, tmp_path)
        with caplog.at_level(logging.WARNING):
            _tile(ctx, 1)
    finally:
        AF_EVENTS.detach_file()
    assert "predicted from the slide's reference points" in caplog.text
    records = [line for line in trace.read_text().splitlines() if '"fallback"' in line]
    assert len(records) == 1 and '"z": 150.0' in records[0]
    assert ctx.af_band_fallback_positions == [1]


def test_without_the_yaml_section_the_band_is_off_and_says_why(tmp_path):
    ctx = _ctx(FakeScope(peak=150.0), tmp_path, reference=False)
    ctx.params["z_reference"] = list(REFERENCE)
    ctx.z_band_settings = None
    ctx.z_band_problem = "autofocus YAML has no z_band section"
    wf._apply_z_reference(ctx)
    assert ctx.z_reference is None


def test_each_piece_of_tissue_uses_only_its_own_reference_points(tmp_path, caplog):
    """Separate pieces sit at unrelated heights: a point on one must not bound the other."""
    ctx = _ctx(FakeScope(), tmp_path, reference=False)
    near, far = [(0.0, 0.0), (450.0, 0.0)], [(9000.0, 0.0), (9450.0, 0.0)]
    ctx.xy_positions = np.array(near + far)
    ctx.params["z_reference"] = [(0.0, 0.0, 150.0), (40000.0, 0.0, 10.0)]
    ctx.z_band_settings = _ctx(FakeScope(), tmp_path).z_band_settings
    with caplog.at_level(logging.INFO):
        wf._apply_z_reference(ctx)
    assert wf._tile_z_band(ctx, 450.0, 0.0).predicted_z == pytest.approx(150.0)
    assert wf._tile_z_band(ctx, 9000.0, 0.0) is None
    assert "1 of 2 point(s) lie outside this region" in caplog.text
    assert "1 of 2 piece(s) of this region have no reference point" in caplog.text


def test_a_region_without_a_point_of_its_own_has_no_band(tmp_path):
    ctx = _ctx(FakeScope(), tmp_path, reference=False)
    ctx.xy_positions = np.array([(0.0, 0.0), (450.0, 0.0)])
    ctx.params["z_reference"] = [(9000.0, 0.0, 10.0)]
    ctx.z_band_settings = _ctx(FakeScope(), tmp_path).z_band_settings
    wf._apply_z_reference(ctx)
    assert ctx.z_reference is None


def test_contradictory_reference_points_are_reported(tmp_path, caplog):
    ctx = _ctx(FakeScope(), tmp_path, reference=False)
    ctx.params["z_reference"] = [(5000.0, 5000.0, 150.0), (6000.0, 5000.0, 90.0)]
    ctx.z_band_settings = _ctx(FakeScope(), tmp_path).z_band_settings
    with caplog.at_level(logging.WARNING):
        wf._apply_z_reference(ctx)
    assert "reference points disagree" in caplog.text
