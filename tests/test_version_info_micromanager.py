"""The version block carries the Micro-Manager details of the latest connection."""

import json

from microscope_command_server import version_info
from microscope_control.hardware import mm_info


def test_version_block_includes_micromanager_details(monkeypatch):
    monkeypatch.setattr(
        mm_info,
        "_current",
        {"Micro-Manager": "2.0.3 20261022", "Micro-Manager folder": "C:\\MM"},
    )
    versions = version_info.collect_versions()
    assert versions["Micro-Manager"] == "2.0.3 20261022"
    assert versions["Micro-Manager folder"] == "C:\\MM"
    json.dumps(versions).encode("ascii")  # the CONFIG reply sends this to QuPath
    assert "Micro-Manager: 2.0.3 20261022" in version_info.format_log_header()


def test_version_block_without_a_connection_has_no_micromanager_keys(monkeypatch):
    monkeypatch.setattr(mm_info, "_current", {})
    assert "Micro-Manager" not in version_info.collect_versions()
