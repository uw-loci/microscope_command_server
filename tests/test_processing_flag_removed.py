"""The --processing flag and its metadata key are gone; an older client that sends it is not harmed.

Nothing ever ran the "processing pipeline" the flag named, but acquisition_metadata.json
recorded it as if something had.
"""

import json

from microscope_command_server.acquisition import workflow


def _message(extra=""):
    return (
        "--yaml C:/cfg/config.yml --projects C:/p --sample s1 --scan-type ppm_20x_1 "
        f'--region r1 {extra} --save-raw true --angles "(7.0,-7.0)" --exposures "(10,12)"'
    )


def test_a_message_with_the_old_flag_parses_like_one_without_it():
    with_flag = workflow.parse_acquisition_message(
        _message('--processing "(debayer,background_correction)"')
    )
    without = workflow.parse_acquisition_message(_message())
    assert "processing_pipeline" not in with_flag
    assert with_flag == without
    assert with_flag["save_raw"] is True and with_flag["angles"] == [7.0, -7.0]


def test_metadata_no_longer_names_a_processing_pipeline(tmp_path):
    params = {
        "sample_label": "s",
        "scan_type": "bf_10x",
        "angles": [],
        "exposures": [10.0],
        "processing_pipeline": "(debayer)",
    }
    workflow.write_acquisition_metadata(
        output_path=tmp_path, params=params, tile_measurements=[], sat_monitor=None
    )
    text = (tmp_path / "acquisition_metadata.json").read_text()
    json.loads(text)
    assert "processing_pipeline" not in text
