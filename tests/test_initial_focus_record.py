"""The starting autofocus is recorded where it ran, and a sweep that found no focus says so.

LC-PolScope 2026-12-04, 730-tile run: the tissue check rejected position 0, the search moved to
tile 407 (10.5 mm away, 24 um higher on a tilted slide) and focused there at -660.29, and that Z
was recorded at position 0's XY. Positions 13 and 14, next to position 0, were seeded with it,
their drift sweeps refused to follow focus that far and held, and both were acquired about 24 um
out of focus with nothing flagged. XY and Z values below are from that run's server log.
"""

import contextlib
import logging
from pathlib import Path
import types
from unittest.mock import MagicMock

import pytest

from microscope_command_server.acquisition import workflow as wf

SOURCE = Path(wf.__file__).read_text(encoding="utf-8")

P0 = (-25515.52, 14590.072)
TILE_407 = (-18064.4, 7138.9)
INITIAL_Z = -660.2913734595463
TILES = {
    4: (-12600.218, 14093.33),
    5: (-13096.96, 14093.33),
    11: (-24522.035, 14093.33),
    12: (-25018.778, 14093.33),
    13: (-25515.52, 14093.33),
    14: (-26012.263, 14093.33),
}
FOCUSED_BEFORE_13 = [(4, -644.9), (5, -647.7), (11, -684.0), (12, -684.2)]


class _Stop(BaseException):
    pass


class _Stage:
    def get_current_position(self):
        return types.SimpleNamespace(x=0.0, y=0.0, z=-999.0)

    def move_to_position(self, pos):
        raise _Stop()


def _seed_for(idx, first_entry_xy):
    """The Z ``_handle_tile_autofocus`` gives position ``idx`` before it moves the stage."""
    done = [(first_entry_xy[0], first_entry_xy[1], INITIAL_Z)]
    done += [(TILES[i][0], TILES[i][1], z) for i, z in FOCUSED_BEFORE_13 if i < idx]
    ctx = MagicMock()
    ctx.logger = logging.getLogger("test")
    ctx.hardware = _Stage()
    ctx.params = {}
    ctx.dynamic_af_positions = {idx}
    ctx.positions = [None] * 730
    ctx.af_gap_index_multiplier, ctx.af_n_tiles, ctx.last_af_pos_idx = 3, 1, idx - 1
    ctx.af_gap_spatial_multiplier, ctx.af_min_distance = 1.0, 552.0
    ctx.completed_af_positions = done
    ctx.af_tissue_tiles = None
    ctx.af_wanted_since_glass = False
    ctx.focus_surface = None
    pos = types.SimpleNamespace(x=TILES[idx][0], y=TILES[idx][1], z=0.0)
    with contextlib.suppress(_Stop):
        wf._handle_tile_autofocus(ctx, idx, pos, "%d.tif" % idx)
    return pos.z


def test_a_search_that_left_the_planned_tile_is_not_on_it():
    planned = types.SimpleNamespace(x=P0[0], y=P0[1])
    assert wf._on_planned_tile(planned, types.SimpleNamespace(x=P0[0] + 1.5, y=P0[1] - 2.0))
    assert not wf._on_planned_tile(planned, types.SimpleNamespace(x=TILE_407[0], y=TILE_407[1]))


def test_the_neighbor_is_seeded_from_its_focused_neighbor_once_the_record_is_right():
    # Recorded at position 0 (the defect): its neighbor inherits the Z from 10 mm away.
    assert _seed_for(13, P0) == pytest.approx(INITIAL_Z)
    # Recorded where it ran: the neighbor takes the adjacent tile's focus.
    assert _seed_for(13, TILE_407) == pytest.approx(-684.2)


def _pre_acquisition_tail():
    body = SOURCE[SOURCE.index("def _run_pre_acquisition_autofocus(") :]
    body = body[: body.index("\ndef ")]
    return body[body.index("Initial autofocus completed") :]


def test_the_starting_focus_is_recorded_at_the_searched_position():
    tail = _pre_acquisition_tail()
    assert "completed_af_positions.append((search_pos.x, search_pos.y, initial_z))" in tail
    assert "first_af_pos.x, first_af_pos.y, initial_z" not in tail
    # The planned tile is marked focused only when the search stayed on it.
    guard = tail.index("if on_planned_tile:")
    assert guard < tail.index("ctx.dynamic_af_positions.discard(first_af_idx)")
    assert guard < tail.index("ctx.last_af_pos_idx = first_af_idx")


def test_a_sweep_that_held_is_a_failed_focus_and_not_a_seed():
    tile = SOURCE[SOURCE.index("def _handle_tile_autofocus(") :]
    tile = tile[: tile.index("\ndef ")]
    call = tile[tile.index("hardware.autofocus_sweep_drift_check(") :]
    call = call[: call.index(")\n")]
    assert "outcome_out=sweep_outcome" in call
    held = tile[tile.index('if sweep_outcome.get("held"):') :]
    held = held[: held.index("# Track this position as the last AF position")]
    assert 'af_type_for_this_tile = "sweep_held"' in held
    assert "af_failed_for_this_tile = True" in held
    assert "ctx.af_held_positions.append(pos_idx)" in held
    record = tile[tile.index('if af_type_for_this_tile == "sweep_held":') :]
    assert record.index("pass") < record.index("ctx.completed_af_positions.append(")


def test_held_positions_are_named_at_the_end_of_the_run():
    final = SOURCE[SOURCE.index("def _finalize_acquisition(") :]
    final = final[: final.index("\ndef ")]
    assert "if ctx.af_held_positions:" in final
    assert "possibly " in final and "out of focus" in final
