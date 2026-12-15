"""A background correction method the processing package does not accept is refused up front.

'subtract' was removed from microscope_imageprocessing (it never subtracted anything). A run asking
for it, or for any other name the package rejects, stops before the stage or camera is used, with
a message naming the setting. Old configs may still carry 'subtract', so its message says what to
use instead.
"""

import pytest

from microscope_command_server.acquisition import stack_timelapse
from microscope_command_server.acquisition.flatfield import refuse_unavailable_background_method


class UntouchableHardware:
    """Any use of the microscope fails the test."""

    def __getattr__(self, name):
        raise AssertionError(f"hardware.{name} used before the method was refused")


def test_subtract_is_refused_with_what_replaces_it():
    with pytest.raises(ValueError) as error:
        refuse_unavailable_background_method(True, "subtract")
    message = str(error.value)
    assert "'subtract' was removed" in message
    assert "'divide'" in message
    assert "flat-field profile" in message and "offset" in message
    assert "background_correction" in message


def test_any_name_the_processing_package_rejects_is_refused():
    with pytest.raises(ValueError) as error:
        refuse_unavailable_background_method(True, "median")
    message = str(error.value)
    assert "'median'" in message and "'divide'" in message
    assert "was removed" not in message


def test_the_accepted_names_come_from_the_processing_package(monkeypatch):
    from microscope_imageprocessing.correction import background

    monkeypatch.setattr(background, "BACKGROUND_CORRECTION_METHODS", ("divide", "median"))
    refuse_unavailable_background_method(True, "median")


@pytest.mark.parametrize(
    "enabled, method",
    [
        (False, "subtract"),
        (False, "median"),
        (True, "divide"),
        # LC-PolScope sends enabled with 'none': its background goes into the reconstruction.
        (True, "none"),
        (True, None),
        (False, None),
    ],
)
def test_other_requests_pass(enabled, method):
    refuse_unavailable_background_method(enabled, method)


def test_z_stack_refuses_subtract_before_using_the_microscope(tmp_path):
    with pytest.raises(ValueError, match="'subtract' was removed"):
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
    with pytest.raises(ValueError, match="'subtract' was removed"):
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
