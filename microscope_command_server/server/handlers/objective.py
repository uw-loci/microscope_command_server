"""OBJSWAP: change the objective on a motorized turret.

Request: text message, ``--objective <id> [--pause-for-medium] [--medium-confirmed]``
followed by ENDOFSTR.

Replies (UTF-8 text):
    SUCCESS:<json>   changed or already in place; the JSON is ObjectiveChangeResult
    MEDIUM:<json>    an immersion change: Z is retracted, the turret has not turned;
                     send again with --medium-confirmed once the user has added or
                     cleaned the medium
    FAILED:refused: <message>   nothing moved (missing config key, immersion change with no
                                person, server not configured, unknown objective)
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
    values = parse_flags(message, ["--objective", "--pause-for-medium", "--medium-confirmed"])
    return {
        "objective": values.get("objective", "").strip(),
        "pause_for_medium": "--pause-for-medium" in tokens,
        "medium_confirmed": "--medium-confirmed" in tokens,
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
    prefix = "MEDIUM" if result.status == "medium_needed" else "SUCCESS"
    logger.info("OBJSWAP %s: %s", prefix, result.message)
    conn.sendall(f"{prefix}:{payload}".encode())
