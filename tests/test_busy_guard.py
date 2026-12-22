"""Stage-moving commands refuse to run under someone else's acquisition.

The 2026-10-12 case: the client timed out of an acquisition without cancelling it, the
server thread sat at a manual-focus prompt in state RUNNING, and the alignment gate's
STRMAFZ then moved Z by 30 um under that thread before the next ACQUIRE was refused.
"""

from enum import Enum
from pathlib import Path

from microscope_command_server.server.handlers.busy import acquisition_in_progress, busy_reply

HANDLER_SRC = (
    Path(__file__).resolve().parents[1]
    / "microscope_command_server"
    / "server"
    / "handlers"
    / "streaming_focus.py"
)


class State(Enum):
    IDLE = "IDLE"
    RUNNING = "RUNNING"
    CANCELLING = "CANCELLING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


MAIN = ("127.0.0.1", 25460)
AUX = ("127.0.0.1", 25461)


def test_nothing_running_is_not_busy():
    assert acquisition_in_progress({MAIN: State.IDLE, AUX: State.COMPLETED}) is None
    assert acquisition_in_progress({}) is None
    assert acquisition_in_progress(None) is None


def test_a_running_acquisition_on_any_socket_is_busy():
    # The acquisition may be on the other of QuPath's two sockets.
    assert acquisition_in_progress({AUX: State.IDLE, MAIN: State.RUNNING}) == MAIN


def test_cancelling_still_owns_the_stage():
    # A cancel is acknowledged before the thread has stopped moving.
    assert acquisition_in_progress({MAIN: State.CANCELLING}) == MAIN


def test_finished_states_release_it():
    for done in (State.COMPLETED, State.FAILED):
        assert acquisition_in_progress({MAIN: done}) is None


def test_string_states_work_too():
    # The admission tests mirror the enum as plain strings; so may older callers.
    assert acquisition_in_progress({MAIN: "RUNNING"}) == MAIN
    assert acquisition_in_progress({MAIN: "IDLE"}) is None


def test_the_reply_is_a_failed_the_client_already_understands():
    reply = busy_reply(MAIN, "move the focus stage")
    assert reply.startswith("FAILED:")
    assert "25460" in reply
    assert reply.isascii()


def test_streaming_focus_asks_before_it_touches_the_stage():
    """The guard has to precede the first hardware access, or it is decoration."""
    src = HANDLER_SRC.read_text()
    handler_at = src.index("def _handle_streaming_focus(")
    body = src[handler_at:]
    guard_at = body.index('acquisition_in_progress(kwargs.get("acquisition_states"))')
    first_hardware = body.index("STREAM_AF:focus device =")
    assert guard_at < first_hardware
    # And a refusal returns rather than falling through into the scan.
    refusal = body[guard_at : guard_at + 500]
    assert "return" in refusal


# ---- every stage-moving command is refused at dispatch, before its handler runs ----


class FakeConn:
    def __init__(self, incoming=b""):
        self.incoming = incoming
        self.sent = b""

    def recv(self, n):
        chunk, self.incoming = self.incoming[:n], self.incoming[n:]
        return chunk

    def sendall(self, data):
        self.sent += data

    def settimeout(self, value):
        pass


def _command_bytes(name):
    from microscope_command_server.server.protocol import ExtendedCommand

    return getattr(ExtendedCommand, name)


def test_every_command_is_classified_as_moving_the_stage_or_not():
    """A new command must be put in one list or the other; it cannot be forgotten."""
    from microscope_command_server.server import handlers
    from microscope_command_server.server.handlers import busy

    names = {handlers.COMMAND_NAMES[cmd] for cmd in handlers.COMMAND_HANDLERS}
    moving = set(busy.STAGE_MOVING_COMMANDS)
    allowed = set(busy.ALLOWED_WHILE_ACQUIRING)
    assert not moving & allowed
    assert names - moving - allowed == set(), "unclassified commands"
    assert (moving | allowed) - names == set(), "names that are not commands"


def test_the_stage_moving_handlers_named_in_the_review_are_all_listed():
    from microscope_command_server.server.handlers import busy

    for name in (
        "PROBEZ",
        "PRBSAFZ",
        "FINDTISS",
        "ZSTACK",
        "TLAPSE",
        "BGACQUIRE",
        "TESTAF",
        "TESTADAF",
        "TESTAFV",
        "AFBENCH",
        "RPDSCAN",
        "POLCAL",
        "PPMSENS",
        "PPMBIREF",
        "WBPPM",
        "WBCALIBR",
        "WBSIMPLE",
    ):
        assert name in busy.STAGE_MOVING_COMMANDS, name


def test_a_stage_moving_command_is_refused_and_its_message_swallowed():
    from microscope_command_server.server.handlers import busy
    from microscope_command_server.server.protocol import END_MARKER

    conn = FakeConn(("--output D:/x --z-start 0" + END_MARKER).encode())
    refused = busy.refuse_stage_move(conn, _command_bytes("ZSTACK"), {MAIN: State.RUNNING}, AUX)
    assert refused is True
    assert conn.sent.startswith(b"FAILED:busy")
    assert b"25460" in conn.sent
    assert conn.incoming == b"", "the refused message must not be left for the dispatch loop"


def test_probez_has_no_message_and_keeps_its_own_failure_reply():
    from microscope_command_server.server.handlers import busy

    following = b"getxy___"
    conn = FakeConn(following)
    assert busy.refuse_stage_move(conn, _command_bytes("PROBEZ"), {MAIN: "RUNNING"}, AUX)
    assert conn.sent == b"PROBEZFL"
    assert conn.incoming == following


def test_nothing_is_refused_when_no_acquisition_runs():
    from microscope_command_server.server.handlers import busy

    conn = FakeConn(b"--output D:/x")
    assert (
        busy.refuse_stage_move(conn, _command_bytes("ZSTACK"), {MAIN: State.COMPLETED}, AUX)
        is False
    )
    assert conn.sent == b"" and conn.incoming == b"--output D:/x"


def test_operator_moves_and_status_are_never_refused():
    """A manual-focus prompt needs MOVE and MOVEZ while the acquisition is parked."""
    from microscope_command_server.server.handlers import busy

    for name in ("MOVE", "MOVEZ", "MOVEXYZ", "STATUS", "CANCEL", "ACKMF", "GETFRAME"):
        conn = FakeConn(b"payload")
        assert (
            busy.refuse_stage_move(conn, _command_bytes(name), {MAIN: State.RUNNING}, MAIN) is False
        )
        assert conn.sent == b""


def test_the_dispatch_loop_asks_before_calling_the_handler():
    src = (HANDLER_SRC.parents[1] / "qp_server.py").read_text()
    loop = src[src.index("handler = COMMAND_HANDLERS.get(data)") :]
    assert loop.index("refuse_stage_move(") < loop.index("result = handler(")


# ---- commands that use the camera, the liquid crystals or the alignment under an acquisition ----


def test_camera_and_calibration_commands_are_refused_too():
    from microscope_command_server.server.handlers import busy
    from microscope_command_server.server.protocol import END_MARKER

    for name in ("SNAP", "SBCALIB", "LCCALIB", "LCSWEEP", "SIFTAL", "SIFTIM"):
        conn = FakeConn(("--output D:/x" + END_MARKER).encode())
        assert busy.refuse_stage_move(conn, _command_bytes(name), {MAIN: State.RUNNING}, AUX), name
        assert conn.sent.startswith(b"FAILED:busy"), (name, conn.sent)
        assert conn.incoming == b"", name


def test_lcsignal_is_refused_in_its_own_reply_format():
    import json
    import struct

    from microscope_command_server.server.handlers import busy

    conn = FakeConn(b"p" * 32 + struct.pack("!dd", 10.0, 0.5))
    assert busy.refuse_stage_move(conn, _command_bytes("LCSIGNAL"), {MAIN: State.RUNNING}, AUX)
    (length,) = struct.unpack("!I", conn.sent[:4])
    report = json.loads(conn.sent[4 : 4 + length].decode("utf-8"))
    assert len(conn.sent) == 4 + length
    assert "busy" in report["error"] and "25460" in report["error"]
    assert conn.incoming == b"", "the 48-byte payload must be read off the socket"


def test_what_a_waiting_acquisition_needs_stays_allowed():
    """Live frames, the Live switch and the readiness read are used at a manual-focus prompt."""
    from microscope_command_server.server.handlers import busy

    for name in ("GETFRAME", "CORRECTFRAME", "SETLIVE", "GETLIVE", "STRTSEQ", "STOPSEQ", "LCREADY"):
        conn = FakeConn(b"payload")
        assert not busy.refuse_stage_move(conn, _command_bytes(name), {MAIN: State.RUNNING}, MAIN)
        assert conn.sent == b""


def test_the_busy_wording_qpsc_recognizes_is_unchanged():
    """QPSC's MicroscopeSocketClient.busyRefusal() looks for these exact words
    (qupath-extension-qpsc SOCKET_PROTOCOL.md). Change both sides together."""
    assert busy_reply(MAIN, "run an autofocus test").startswith(
        "FAILED:busy: an acquisition is running for "
    )
