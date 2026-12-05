"""HWSTAT: the per-part hardware status, answered at once from failures already seen."""

import json
import struct

from microscope_command_server.server.handlers.hwstat import handle_hwstat
from microscope_control.hardware.health import CAMERA, health


class _Conn:
    def __init__(self):
        self.sent = b""

    def sendall(self, data):
        self.sent += data

    def reply(self):
        (n,) = struct.unpack("!I", self.sent[:4])
        return json.loads(self.sent[4 : 4 + n])


class _Cache:
    def down_status(self):
        return {"ok": False, "since": 1.0, "message": "Stage not responding", "failures": 4}


class _Hardware:
    stage_cache = _Cache()


def test_the_reply_names_each_part_and_the_failing_one():
    health.succeeded(CAMERA)
    health.failed(CAMERA, RuntimeError("snap failed"))
    try:
        conn = _Conn()
        handle_hwstat(conn, None, _Hardware(), {})
        report = conn.reply()
    finally:
        health.succeeded(CAMERA)
    assert report["camera"]["ok"] is False
    assert report["camera"]["message"] == "snap failed"
    assert report["stage"]["ok"] is False and report["stage"]["known"] is True
    assert report["micromanager"]["ok"] is True


def test_hardware_without_a_stage_cache_reports_the_stage_as_unknown():
    conn = _Conn()
    handle_hwstat(conn, None, object(), {})
    assert conn.reply()["stage"]["known"] is False


def test_the_reply_carries_server_errors_logged_since_the_last_check():
    import logging

    from microscope_command_server.server import error_feed

    feed = error_feed.install()
    log = logging.getLogger("microscope_command_server.test_live")
    before = feed.latest_seq
    log.error("Live frame failed: camera buffer overflow")
    log.error("Live frame failed: camera buffer overflow")  # a repeat: one record, counted
    log.warning("only a warning")  # below ERROR: not sent
    try:
        raise ValueError("bad µ value")
    except ValueError:
        log.exception("Sequence stopped")
    conn = _Conn()
    handle_hwstat(conn, None, _Hardware(), {})
    report = conn.reply()
    new = [e for e in report["errors"] if e["seq"] > before]
    assert [e["message"] for e in new] == [
        "Live frame failed: camera buffer overflow",
        "Sequence stopped (ValueError: bad ? value)",
    ]
    assert new[0]["repeats"] == 2 and new[0]["level"] == "ERROR"
    assert report["error_seq"] == new[-1]["seq"] and report["error_seq"] > before


def test_getframe_sends_no_frame_once_the_stream_has_stopped():
    """Micro-Manager keeps the last image after the sequence stops; it must not be served as live."""
    import numpy as np

    from microscope_command_server.server.handlers.live import handle_getframe

    class Core:
        running = True

        def is_sequence_running(self):
            return self.running

    class Camera:
        core = Core()

        def get_live_frame(self):  # the buffer still holds the last image either way
            return np.full((4, 6), 7, dtype=np.uint16), {}

    hw = Camera()
    live = _Conn()
    handle_getframe(live, None, hw, {})
    assert struct.unpack(">5i", live.sent[:20]) == (6, 4, 1, 2, 48)
    hw.core.running = False
    stopped = _Conn()
    handle_getframe(stopped, None, hw, {})
    assert stopped.sent == struct.pack(">5i", 0, 0, 0, 0, 0)


def test_errors_from_several_pollers_in_turn_are_counted_not_listed_again():
    import logging

    from microscope_command_server.server import error_feed

    feed = error_feed.install()
    before = feed.latest_seq
    a = logging.getLogger("microscope_command_server.test_poll_a")
    b = logging.getLogger("microscope_command_server.test_poll_b")
    for _ in range(5):
        a.error("Stage read failed: bridge timeout")
        b.error("GETFRAME failed: bridge timeout")
    recent = [r for r in feed.recent(50) if r["seq"] > before]
    assert [r["message"] for r in recent] == [
        "Stage read failed: bridge timeout",
        "GETFRAME failed: bridge timeout",
    ]
    assert [r["repeats"] for r in recent] == [5, 5]


def test_a_java_stack_trace_is_cut_to_its_first_line():
    import logging

    from microscope_command_server.server import error_feed

    feed = error_feed.install()
    before = feed.latest_seq
    logging.getLogger("microscope_command_server.test_mm").error(
        'Error: java.lang.Exception: Error in device "Flash4": Unknown error in the device (1)\n'
        "mmcorej.MMCoreJJNI.CMMCore_snapImage(Native Method)\n"
        "mmcorej.CMMCore.snapImage(CMMCore.java:951)"
    )
    new = [r for r in feed.recent(50) if r["seq"] > before]
    assert [r["message"] for r in new] == [
        'Error: java.lang.Exception: Error in device "Flash4": Unknown error in the device (1)'
    ]
