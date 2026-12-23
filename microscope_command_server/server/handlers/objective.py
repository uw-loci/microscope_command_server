"""OBJSWAP: change the objective on a motorized turret.

Request: text message, ``--objective <id> [--pause-for-medium] [--medium-confirmed]
[--clearance-confirmed]`` followed by ENDOFSTR. ``--pause-for-medium`` says a person can answer
questions; ``--clearance-confirmed`` says that person has moved the focus by hand, away from
the sample, so every objective clears the slide (only asked when no usable safe retract Z is configured).

Replies (UTF-8 text):
    SUCCESS:<json>   changed or already in place; the JSON is ObjectiveChangeResult
    MEDIUM:<json>    an immersion change: the turret has not turned (Z retracted when a safe
                     retract Z is configured); send again with --medium-confirmed once the
                     user has added or cleaned the medium
    CONFIRM:<json>   no usable safe retract Z: nothing moved; send again with
                     --clearance-confirmed (and --medium-confirmed when the JSON says
                     medium_change) once the user has cleared the objectives by hand
    FAILED:refused: <message>   nothing moved (missing config key, immersion change or missing
                                safe retract Z with no person, server not configured, unknown
                                objective)
    FAILED:moved: <message>     something moved; the message says where Z and the turret are
    FAILED:busy: ...            from the dispatch loop while an acquisition runs
"""

import json
import logging
import socket

from microscope_command_server.server.handlers.utils import (
    parse_flags,
    read_message_string,
    split_flag_message,
)

logger = logging.getLogger(__name__)


def parse_objswap_message(message: str) -> dict:
    """Parse the OBJSWAP message into objective, pause_for_medium and medium_confirmed."""
    tokens = split_flag_message(message)
    values = parse_flags(
        message,
        ["--objective", "--pause-for-medium", "--medium-confirmed", "--clearance-confirmed"],
    )
    return {
        "objective": values.get("objective", "").strip(),
        "pause_for_medium": "--pause-for-medium" in tokens,
        "medium_confirmed": "--medium-confirmed" in tokens,
        "clearance_confirmed": "--clearance-confirmed" in tokens,
    }


def handle_objswap(conn, client, hardware, settings, **kwargs):
    """Change the objective (see the module docstring for the message and replies)."""
    from microscope_control.hardware.objective_change import (
        ObjectiveChangeFailed,
        ObjectiveChangeRefused,
    )

    addr = client if isinstance(client, tuple) else getattr(client, "addr", client)
    try:
        message = read_message_string(conn)
    except (socket.timeout, ConnectionError, ValueError) as e:
        logger.error("OBJSWAP: could not read the message from %s: %s", addr, e)
        conn.sendall(f"FAILED:refused: could not read the request: {e}".encode())
        return

    request = parse_objswap_message(message or "")
    if not request["objective"]:
        conn.sendall(b"FAILED:refused: no --objective given")
        return
    if not kwargs.get("server_configured", False):
        conn.sendall(b"FAILED:refused: the server is not configured (send CONFIG first)")
        return
    swap = getattr(hardware, "swap_objective", None)
    if swap is None:
        conn.sendall(b"FAILED:refused: this microscope has no motorized objective change")
        return

    logger.info("OBJSWAP from %s: %s", addr, request)
    try:
        result = swap(
            request["objective"],
            medium_confirmed=request["medium_confirmed"],
            pause_for_medium=request["pause_for_medium"],
            clearance_confirmed=request["clearance_confirmed"],
        )
    except ObjectiveChangeRefused as e:
        logger.warning("OBJSWAP refused: %s", e)
        conn.sendall(f"FAILED:refused: {e}".encode())
        return
    except ObjectiveChangeFailed as e:
        logger.error("OBJSWAP failed: %s", e)
        conn.sendall(f"FAILED:moved: {e}".encode())
        return
    except Exception as e:
        logger.error("OBJSWAP failed unexpectedly: %s", e, exc_info=True)
        conn.sendall(
            f"FAILED:moved: {e}. Z and the turret may have moved; read them before going on.".encode()
        )
        return

    payload = json.dumps(result.to_dict())
    prefix = {"medium_needed": "MEDIUM", "confirm_needed": "CONFIRM"}.get(result.status, "SUCCESS")
    logger.info("OBJSWAP %s: %s", prefix, result.message)
    conn.sendall(f"{prefix}:{payload}".encode())
