"""The progress sanity check compares like with like and names the right cause."""

from microscope_command_server.acquisition.workflow import progress_slowdown_message


def tiles(*pairs):
    return [{"tile_time_ms": t * 1000, "af_performed": af} for t, af in pairs]


def test_steady_tiles_with_periodic_autofocus_do_not_warn():
    # The first tile was a no-AF 10 s tile; AF tiles take 40 s every few tiles.
    run = tiles(
        (10, False),
        (40, True),
        (10, False),
        (10, False),
        (40, True),
        (11, False),
        (10, False),
        (41, True),
        (10, False),
        (10, False),
        (40, True),
        (10, False),
    )
    assert progress_slowdown_message(run) is None


def test_slower_plain_tiles_name_a_cause_outside_autofocus():
    run = tiles(*([(10, False)] * 3 + [(40, True)] * 3 + [(35, False)] * 5))
    msg = progress_slowdown_message(run, 0, "dense_texture")
    assert msg and "outside autofocus" in msg and "dense_texture" not in msg


def test_slower_autofocus_tiles_alone_point_at_the_strategy():
    run = tiles(*([(30, True)] * 3 + [(10, False)] * 6 + [(120, True)] * 4))
    msg = progress_slowdown_message(run, 0, "dense_texture")
    assert msg and "dense_texture" in msg and "did not slow down" in msg
    assert "starting Z" in progress_slowdown_message(run, 2, "dense_texture")


def test_a_first_tile_without_autofocus_is_not_the_baseline_for_autofocus_tiles():
    # The old check compared the last 10 tiles with the first tile alone: 34 s vs 10.6 s.
    run = tiles((10.6, False), *([(34, True)] * 12))
    assert progress_slowdown_message(run) is None
