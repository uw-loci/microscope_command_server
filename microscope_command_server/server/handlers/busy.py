"""Is any client's acquisition running right now?

ACQUIRE has had cross-client admission control since 2026-08-06, but nothing else did.
On 2026-10-12 the alignment gate's STRMAFZ drove the focus stage 30 um under an acquisition
thread that the server still considered running -- the client had abandoned it on a
timeout, the thread was parked at a manual-focus prompt, and the next ACQUIRE was then
refused as BUSY while the stage had already been moved out from under it.

Any handler that moves the stage on its own initiative asks here first. Kept free of
hardware imports so it can be tested anywhere.
"""

import contextlib
import json
import logging
import socket
import struct
from typing import Any, Mapping, Optional

from microscope_command_server.server.protocol import END_MARKER, ExtendedCommand

logger = logging.getLogger(__name__)

# The states in which the acquisition thread may still command the stage. Compared by
# name so this works with the server's enum and with the string mirrors the tests use.
_IN_PROGRESS = ("RUNNING", "CANCELLING")


def _state_name(state: Any) -> str:
    return str(getattr(state, "value", state))


def acquisition_in_progress(acquisition_states: Optional[Mapping[Any, Any]]) -> Optional[Any]:
    """Return the address whose acquisition is running or cancelling, else None."""
    if not acquisition_states:
        return None
    for addr, state in list(acquisition_states.items()):
        if _state_name(state) in _IN_PROGRESS:
            return addr
    return None


def busy_reply(addr: Any, what: str) -> str:
    """The FAILED reply for a stage-moving command refused while acquiring."""
    return f"FAILED:busy: an acquisition is running for {addr}; refusing to {what} under it"


# Commands that move the stage, the focus drive or the polarizer on their own initiative,
# with what the refusal says they would have done. The dispatch loop refuses these while an
# acquisition is running or cancelling, before the handler is called.
STAGE_MOVING_COMMANDS = {
    "TESTAF": "run an autofocus test",
    "TESTADAF": "run an adaptive autofocus test",
    "TESTAFV": "run an autofocus validation",
    "AFBENCH": "run an autofocus benchmark",
    "PROBEZ": "probe the focus stage",
    "PRBSAFZ": "probe the stage for streaming autofocus",
    "FINDTISS": "search for tissue",
    "RPDSCAN": "run a rapid scan",
    "BGACQUIRE": "collect background images",
    "ZSTACK": "acquire a Z-stack",
    "TLAPSE": "acquire a time-lapse",
    "WBCALIBR": "run a white balance calibration",
    "WBSIMPLE": "run a white balance calibration",
    "WBPPM": "run a PPM white balance calibration",
    "POLCAL": "calibrate the polarizer",
    "PPMSENS": "run the PPM sensitivity test",
    "PPMBIREF": "run the PPM birefringence test",
    "OBJSWAP": "change the objective",
    # These use the camera, the liquid crystals or the alignment, not the stage: under an
    # acquisition they would change the exposure, the LC state or Live behind its back.
    "SNAP": "take a snapshot",
    "SBCALIB": "run the sunburst calibration",
    "LCCALIB": "run the LC calibration",
    "LCSWEEP": "run the LC voltage sweep",
    "LCSIGNAL": "measure the LC states",
    "SIFTAL": "run the SIFT alignment",
    "SIFTIM": "run the SIFT image match",
}

# Every other command, listed so that a new one has to be put in one set or the other
# (tests/test_busy_guard.py). MOVE, MOVEZ, MOVEXYZ and MOVER are the operator's own moves,
# needed at a manual-focus prompt, as are the Live frame commands (GETFRAME, CORRECTFRAME,
# SETLIVE, STRTSEQ, STOPSEQ) the Live Viewer shows it with; ACQUIRE has its own admission
# check and STRMAFZ its own guard, because their replies differ.
ALLOWED_WHILE_ACQUIRING = frozenset(
    {
        "GETXY",
        "GETZ",
        "GETXYZ",
        "GETFOV",
        "GETPXSZ",
        "GETR",
        "GETZF",
        "MOVE",
        "MOVEZ",
        "MOVZNW",
        "MOVEXYZ",
        "MOVER",
        "GETCAM",
        "GETMODE",
        "SETMODE",
        "GETEXP",
        "SETEXP",
        "GETGAIN",
        "SETGAIN",
        "SETCAM",
        "GETBIN",
        "SETBIN",
        "GETCAP",
        "GETLIVE",
        "SETLIVE",
        "GETFRAME",
        "CORRECTFRAME",
        "STRTSEQ",
        "STOPSEQ",
        "STATUS",
        "PROGRESS",
        "CANCEL",
        "REQMANF",
        "ACKMF",
        "SKIPAF",
        "REQHWER",
        "ACKHWER",
        "REQTWARN",
        "REQFINSH",
        "REQSAT",
        "ACKSAT",
        "LCREADY",
        "MMPRESET",
        "HWSTAT",
        "DARKFRM",
        "GETNOISE",
        "NOISCHAR",
        "ACQUIRE",
        "GETILLM",
        "SETILLM",
        "SETILLMD",
        "SETPROP",
        "GETPROPL",
        "APPLYPR",
        "APPLYCH",
        "CONFIG",
        "RECONFG",
        "DISCONNECT",
        "SHUTDOWN",
        "FLATFIT",
        "FLATPOLL",
        "GETLOG",
        "STRMAFZ",
        "ABORTAF",
        "AFTRACE",
    }
)

# Commands sent with no message after the 8-byte header, and their own refusal bytes.
_NO_MESSAGE_REPLIES = {"PROBEZ": b"PROBEZFL"}

# Commands with a fixed-length payload and a length-prefixed JSON reply whose error is a field:
# command name -> payload bytes to read off the socket.
_JSON_REPLY_PAYLOAD_BYTES = {"LCSIGNAL": 48}

COMMAND_NAMES = {
    value: name
    for name, value in vars(ExtendedCommand).items()
    if isinstance(value, bytes) and not name.startswith("_")
}


def drain_rejected_message(conn, addr, timeout_s: float = 2.0, max_bytes: int = 10000) -> int:
    """Consume the message that follows a refused command (ACQUIRE, or a stage-moving one).

    The client writes the 8-byte command and then the message body without waiting for
    the acknowledgement, so by the time BUSY has been sent the body is already on the
    wire. Left unread, the dispatch loop takes it 8 bytes at a time as commands: 82
    "Unknown command" lines per refusal on 2026-10-12, and had any 8-byte slice matched
    a real command the server would have executed it. Reads until END_MARKER, the size
    cap, a closed socket or the timeout, and returns how many bytes were swallowed.
    """
    swallowed = 0
    seen = ""
    try:
        conn.settimeout(timeout_s)
        while swallowed < max_bytes:
            chunk = conn.recv(1024)
            if not chunk:
                break
            swallowed += len(chunk)
            seen += chunk.decode("utf-8", errors="replace")
            if END_MARKER in seen:
                break
    except (socket.timeout, OSError) as e:
        logger.debug("Stopped draining the refused message from %s: %s", addr, e)
    finally:
        with contextlib.suppress(OSError):
            conn.settimeout(None)
    if swallowed:
        logger.info("Discarded %d byte(s) of the refused message from %s", swallowed, addr)
    return swallowed


def _read_fixed_payload(conn, n_bytes: int, addr: Any) -> None:
    """Read a refused command's fixed-length payload off the socket (best effort)."""
    remaining = n_bytes
    try:
        while remaining > 0:
            chunk = conn.recv(remaining)
            if not chunk:
                break
            remaining -= len(chunk)
    except OSError as e:
        logger.debug("Stopped reading the refused payload from %s: %s", addr, e)


def refuse_stage_move(conn, command: bytes, acquisition_states, addr: Any) -> bool:
    """Refuse a stage-moving command while an acquisition is running or cancelling.

    Args:
        conn: the client's socket; the command's message is read off it and the refusal sent.
        command: the 8-byte command just read.
        acquisition_states: address -> acquisition state, for every connection.
        addr: the requesting client's address, for the log.

    Returns:
        True when the command was refused and answered (``FAILED:busy: ...``, the command's
        own failure bytes, or its JSON error field); the caller must not run its handler.
        False otherwise.
    """
    name = COMMAND_NAMES.get(command)
    what = STAGE_MOVING_COMMANDS.get(name)
    if what is None:
        return False
    busy_addr = acquisition_in_progress(acquisition_states)
    if busy_addr is None:
        return False
    logger.warning("%s from %s refused: an acquisition is running for %s", name, addr, busy_addr)
    if name in _NO_MESSAGE_REPLIES:
        reply = _NO_MESSAGE_REPLIES[name]
    elif name in _JSON_REPLY_PAYLOAD_BYTES:
        _read_fixed_payload(conn, _JSON_REPLY_PAYLOAD_BYTES[name], addr)
        body = json.dumps({"error": busy_reply(busy_addr, what)[len("FAILED:") :]}).encode("utf-8")
        reply = struct.pack("!I", len(body)) + body
    else:
        drain_rejected_message(conn, addr)
        reply = busy_reply(busy_addr, what).encode()
    try:
        conn.sendall(reply)
    except OSError as e:
        logger.warning("Could not send the busy refusal to %s: %s", addr, e)
    return True
