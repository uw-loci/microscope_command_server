"""Background correction method "subtract" is refused before an acquisition starts.

microscope_imageprocessing has no subtraction formula (the old one returned the image unchanged),
so a run asking for it stops with a message naming the setting, before the stage or camera is used.
"""

import pytest

from microscope_command_server.acquisition import stack_timelapse
from microscope_command_server.acquisition.flatfield import refuse_unavailable_background_method


class UntouchableHardware:
    """Any use of the microscope fails the test."""

    def __getattr__(self, name):
        raise AssertionError(f"hardware.{name} used before the method was refused")


def test_subtract_is_refused_when_correction_is_on():
    with pytest.raises(ValueError, match="'subtract' is not available"):
        refuse_unavailable_background_method(True, "subtract")


@pytest.mark.parametrize(
    "enabled, method", [(False, "subtract"), (True, "divide"), (True, None), (False, None)]
)
def test_other_requests_pass(enabled, method):
    refuse_unavailable_background_method(enabled, method)


def test_z_stack_refuses_subtract_before_using_the_microscope(tmp_path):
    with pytest.raises(ValueError, match="'subtract' is not available"):
        stack_timelapse.acquire_z_stack(
            UntouchableHardware(),
            str(tmp_path),
            z_start=0.0,
            z_end=1.0,
            z_step=0.5,
            background_correction_enabled=True,
            background_folder=str(tmp_path),
            background_correction_method="subtract",
        )


def test_time_lapse_refuses_subtract_before_using_the_microscope(tmp_path):
    with pytest.raises(ValueError, match="'subtract' is not available"):
        stack_timelapse.acquire_time_lapse(
            UntouchableHardware(),
            str(tmp_path),
            n_timepoints=2,
            interval_seconds=0.0,
            background_correction_enabled=True,
            background_folder=str(tmp_path),
            background_correction_method="subtract",
        )


def test_tile_acquisition_checks_the_method_before_its_first_log_line():
    import inspect

    from microscope_command_server.acquisition import workflow

    source = inspect.getsource(workflow)
    call = source.index("refuse_unavailable_background_method(")
    assert call < source.index('logger.info(f"Save raw tiles:')
