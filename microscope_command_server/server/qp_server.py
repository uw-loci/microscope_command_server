"""
Microscope Command Server
=========================

A socket-based server that provides remote control of a microscope through Micro-Manager.
Can be used by any client software (QuPath, custom applications, scripts, etc.).
Handles stage movement, image acquisition, and multi-angle imaging workflows.

Enhanced Features:
- Acquisition status monitoring
- Real-time progress updates
- Acquisition cancellation support
- Non-blocking socket communication during acquisition
- Improved state management and logging
"""

import socket
import threading
import sys
import pathlib
import enum
from threading import Lock
import logging
from datetime import datetime


from microscope_control.config import ConfigManager
import contextlib


def check_for_existing_server(host: str, port: int, timeout: float = 0.5) -> bool:
    """
    Check if a server is already running on the specified host and port.

    Attempts to connect to the port and send a simple query command.
    If successful, another server instance is already running.

    Args:
        host: The host to check (typically 127.0.0.1 for localhost)
        port: The port to check
        timeout: Connection timeout in seconds. 0.5s is plenty for a
            localhost connect -- RST on a closed port is returned in ms.
            Windows Firewall can occasionally drop SYN to a closed local
            port (so connect() hits the timeout instead of failing fast),
            and 0.5s caps the damage without risking false negatives.

    Returns:
        True if a server is already running, False otherwise
    """
    try:
        test_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        test_socket.settimeout(timeout)
        test_socket.connect((host, port))

        # Try to send a simple command to verify it's our server
        # GETXY command is safe and quick
        test_socket.sendall(b"getxy___")

        # If we get here without exception, a server is responding
        test_socket.close()
        return True

    except (ConnectionRefusedError, socket.timeout, OSError):
        # Connection refused or timeout means no server is running
        return False
    except Exception:
        # Any other error - assume no server running
        return False
    finally:
        with contextlib.suppress(Exception):
            test_socket.close()


from microscope_control.hardware.pycromanager import (  # noqa: E402
    PycromanagerHardware,
    init_pycromanager,
    MicroManagerConnectionError,
)
from microscope_command_server.server.protocol import (  # noqa: E402
    TCP_PORT,
)
from microscope_command_server.acquisition.workflow import (  # noqa: E402
    _acquisition_workflow,
)
from microscope_command_server.version_info import (  # noqa: E402
    format_log_header,
    shadowed_modules,
)
from microscope_command_server.trace.recorder import (  # noqa: E402
    SessionRecorder,
    command_scope,
)

# Boot/pre-connection logging is configured by initialize_server() at startup.
# The logger itself is defined at import time because module-level functions
# (e.g. _start_session_logging) reference it in their bodies.
logger = logging.getLogger(__name__)


def _log_version_header() -> None:
    """Log the version/commit block, then an ERROR per lab package whose install is shadowed.

    A shadowed package shows up in the block as "unknown (namespace package ...)" and
    would otherwise fail only when something first does ``from <package> import``.
    """
    logger.info(format_log_header())
    for _display_name, message in shadowed_modules():
        logger.error(message)


# Session log handler - added to root logger when CONFIG provides a config path,
# removed on client disconnect. Writes to <config_dir>/logs/server_session_*.log
_session_log_handler = None


_session_log_config_path = None  # Track which config started the current session


def _start_session_logging(config_path: str) -> None:
    """
    Start session-based file logging in the config file's parent directory.

    Creates a log file at <config_parent>/logs/server_session_YYYYMMDD_HHMMSS.log.
    The handler is added to the root logger so all module loggers are captured.
    The handler flushes immediately on each log record (no buffered data lost on crash).

    If a session log is already active for the same config path, keeps the
    existing log file rather than creating a new one (prevents log splitting
    when QuPath sends multiple CONFIG commands during a single session).

    Args:
        config_path: Path to the YAML config file sent by QuPath via CONFIG command
    """
    global _session_log_handler, _session_log_config_path

    # If already logging for the same config, keep existing log
    if _session_log_handler is not None and _session_log_config_path == config_path:
        logger.info("Session logging already active for this config, continuing in same log")
        return

    # Different config or no active handler -- start fresh
    _stop_session_logging()
    _session_log_config_path = config_path

    try:
        config_dir = pathlib.Path(config_path).resolve().parent
        session_log_dir = config_dir / "logs"
        session_log_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        session_log_file = session_log_dir / f"server_session_{timestamp}.log"

        # Create a handler that flushes after every log record.
        # Without this, Python buffers log output and an 18-hour acquisition
        # can lose all diagnostic data if the server crashes.
        class FlushingFileHandler(logging.FileHandler):
            def emit(self, record):
                super().emit(record)
                self.flush()

        handler = FlushingFileHandler(session_log_file, encoding="utf-8")
        handler.setLevel(logging.DEBUG)
        handler.setFormatter(
            logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
        )

        # Add to root logger so all child loggers are captured
        logging.getLogger().addHandler(handler)
        _session_log_handler = handler

        logger.info(f"Session logging started: {session_log_file}")
        _log_version_header()
    except Exception as e:
        logger.error(f"Failed to start session logging: {e}", exc_info=True)


def _stop_session_logging() -> None:
    """
    Stop session-based file logging and clean up the handler.

    Flushes and closes the session log handler, then removes it from the root logger.
    """
    global _session_log_handler, _session_log_config_path

    if _session_log_handler is not None:
        try:
            logger.info("Session logging stopped")
            _session_log_handler.flush()
            _session_log_handler.close()
            logging.getLogger().removeHandler(_session_log_handler)
        except Exception as e:
            logger.debug(f"Error closing session log handler: {e}")
        finally:
            _session_log_handler = None
            _session_log_config_path = None


def get_session_log_path():
    """Return the path of the active session log file, or None if none.

    Used by the GETLOG command handler to ship the server's log tail to the
    QuPath in-app bug reporter.
    """
    if _session_log_handler is not None:
        return getattr(_session_log_handler, "baseFilename", None)
    return None


# Server configuration
HOST = "0.0.0.0"  # Listen on all interfaces
PORT = TCP_PORT  # Default: 5000

# Threading events for coordination
shutdown_event = threading.Event()


# Global acquisition state management
class AcquisitionState(enum.Enum):
    IDLE = "IDLE"
    RUNNING = "RUNNING"
    CANCELLING = "CANCELLING"
    CANCELLED = "CANCELLED"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


# Admission control for acquisitions. The per-addr locks below serialize each
# CLIENT's own state transitions; this one guards the MICROSCOPE, which every
# client shares. Without it the mutual exclusion is per-connection, and a single
# QuPath -- which opens a main and an auxiliary connection, each with its own
# source port and therefore its own addr -- can start two acquisitions that both
# drive one stage. Each loop's snap then catches the other loop's move, and the
# mosaic comes out scrambled with no error anywhere. Observed 2026-08-06 on OWS3.
acquisition_admission_lock = threading.Lock()

# How long a disconnect waits for the client's acquisition thread to stop after cancel.
DISCONNECT_JOIN_TIMEOUT_S = 10

# Global acquisition tracking
acquisition_states = {}  # addr -> AcquisitionState
acquisition_progress = {}  # addr -> (current, total)
acquisition_locks = {}  # addr -> Lock
acquisition_cancel_events = {}  # addr -> Event
acquisition_failure_messages = {}  # addr -> str (error message when FAILED)
acquisition_final_z = {}  # addr -> float (final Z position when COMPLETED, for tilt model)
acquisition_saturation_summary = {}  # addr -> str (saturation summary when COMPLETED)
manual_focus_request_events = {}  # addr -> Event (set when manual focus needed)
manual_focus_complete_events = {}  # addr -> Event (set when user acknowledges)
manual_focus_user_choice = {}  # addr -> str ("retry", "skip", "cancel")
manual_focus_retries_remaining = {}  # addr -> int (number of retries remaining)
hardware_error_request_events = {}  # addr -> Event (set when hardware error needs user decision)
hardware_error_complete_events = {}  # addr -> Event (set when user acknowledges hardware error)
hardware_error_user_choice = {}  # addr -> str ("retry", "skip", "cancel")
hardware_error_message = {}  # addr -> str (error message string per client)
saturation_request_events = {}  # addr -> Event (set when a saturation decision is needed)
saturation_complete_events = {}  # addr -> Event (set when user answers the saturation prompt)
saturation_user_choice = {}  # addr -> str ("continue", "cancel")
saturation_message = {}  # addr -> str (saturation-abort reason shown to the user)
time_lapse_warnings = {}  # addr -> Optional[str] (time-lapse "falling behind" warning)
finishing_notices = {}  # addr -> Optional[str] (set once a run no longer needs the microscope)

# Server configuration state - CRITICAL FOR SAFETY
# NEVER allow hardware operations with generic config - could damage microscope!
server_configured = False  # True only after CONFIG command received with valid microscope config
active_connection_addr = None  # Track single active client connection (blocks other connections)
active_connection_config_path = None  # Path to config file provided by active connection
connection_state_lock = Lock()  # Protect connection state from race conditions
# Serializes calls into MM core's sequence-acquisition state machine
# (start_sequence_acquisition / stop_sequence_acquisition / is_sequence_running).
# MM core itself is not safe for concurrent calls into these methods, and a
# concurrent re-entry deadlocks the server. Held by handle_stopseq for the
# duration of the stop call, and try-acquired (with a short timeout) by the
# CONFIG-takeover orphaned-stop path so a pending Java-initiated stop doesn't
# get clobbered by a same-IP reconnect's takeover (witnessed 2026-05-02 OWS3:
# stopseq from old client + takeover orphan-stop from new client deadlocked
# the dispatch thread, hanging every subsequent CONFIG handler).
sequence_op_lock = Lock()
# Track all connected clients from the configured IP so we only unconfigure
# when ALL connections from that IP disconnect (Java uses main + aux sockets).
active_ip_connections = set()  # Set of (ip, port) tuples from the active IP

# Module-level placeholders populated by initialize_server() at startup.
# They must exist at import time so other modules can safely
# `from microscope_command_server.server.qp_server import ...` without
# triggering hardware initialization (see initialize_server docstring).
config_manager = None
startup_settings = None
package_dir = None
core = None
studio = None
hardware = None
# Record-and-replay: set by initialize_server() when --trace-dir or
# MICROSCOPE_TRACE_DIR is given; None in normal operation.
trace_recorder = None


def init_pycromanager_with_logger():
    """
    Initialize Pycro-Manager connection to Micro-Manager.

    Provides clean error messages if connection fails.
    """
    logger.info("Initializing Pycro-Manager connection...")
    try:
        core, studio = init_pycromanager()
        if not core:
            logger.error("Failed to initialize Micro-Manager connection")
            sys.exit(1)
        logger.info("Pycro-Manager initialized successfully")
        return core, studio

    except MicroManagerConnectionError as e:
        # Clean, informative error message
        logger.error("")
        logger.error("=" * 70)
        logger.error("MICRO-MANAGER CONNECTION FAILED")
        logger.error("=" * 70)
        logger.error("")
        for line in str(e).split("\n"):
            logger.error(line)
        logger.error("")
        logger.error("=" * 70)
        logger.error("Server cannot start without Micro-Manager.")
        logger.error("Please fix the issue above and restart the server.")
        logger.error("=" * 70)
        sys.exit(1)

    except Exception as e:
        # Unexpected error - still provide clean output
        logger.error("")
        logger.error("=" * 70)
        logger.error("UNEXPECTED ERROR CONNECTING TO MICRO-MANAGER")
        logger.error("=" * 70)
        logger.error(f"Error type: {type(e).__name__}")
        logger.error(f"Error: {e}")
        logger.error("")
        logger.error("Please ensure Micro-Manager is running and responsive.")
        logger.error("=" * 70)
        sys.exit(1)


def _cancelled_while_waiting_for_operator(complete_event, cancel_event) -> bool:
    """Block until the operator answers a prompt or the acquisition is cancelled.

    Args:
        complete_event: set when the client acknowledges the prompt.
        cancel_event: the acquisition's cancel event.

    Returns:
        True when the wait ended because of the cancel, False when the operator answered.
    """
    while not complete_event.wait(timeout=0.2):
        if cancel_event.is_set():
            return True
    return False


def _remove_client_acquisition_state(addr) -> None:
    """Delete the per-client acquisition entries of a connection that has gone."""
    for per_client in (
        acquisition_locks,
        acquisition_states,
        acquisition_progress,
        acquisition_cancel_events,
        acquisition_failure_messages,
        acquisition_final_z,
        acquisition_saturation_summary,
        time_lapse_warnings,
        finishing_notices,
    ):
        per_client.pop(addr, None)


def _remove_client_acquisition_state_when_done(addr, acquisition_thread, lock) -> None:
    """Wait for an acquisition thread that outlived its connection, then delete its state.

    Args:
        addr: the disconnected client's address.
        acquisition_thread: the thread still running that client's acquisition.
        lock: the client's acquisition lock at disconnect; the state is left alone when a
            new connection from the same address has replaced it meanwhile.
    """
    acquisition_thread.join()
    if acquisition_locks.get(addr) is lock:
        logger.info(f"Acquisition of disconnected client {addr} has ended; removing its state")
        _remove_client_acquisition_state(addr)


def acquisitionWorkflow(message, client_addr):
    """Wrapper for acquisition workflow with state management."""

    def _update_progress(current: int, total: int):
        with acquisition_locks[client_addr]:
            acquisition_progress[client_addr] = (current, total)

    def _set_state(
        state_str: str,
        error_message: str = None,
        final_z: float = None,
        saturation_summary: str = None,
    ):
        with acquisition_locks[client_addr]:
            try:
                new_state = AcquisitionState[state_str]
                acquisition_states[client_addr] = new_state
                # Store error message if state is FAILED
                if new_state == AcquisitionState.FAILED and error_message:
                    acquisition_failure_messages[client_addr] = error_message
                # Store final Z position if state is COMPLETED (for tilt correction model)
                if new_state == AcquisitionState.COMPLETED and final_z is not None:
                    acquisition_final_z[client_addr] = final_z
                # Store saturation summary if provided
                if new_state == AcquisitionState.COMPLETED and saturation_summary:
                    acquisition_saturation_summary[client_addr] = saturation_summary
            except KeyError:
                acquisition_states[client_addr] = AcquisitionState.FAILED
                if error_message:
                    acquisition_failure_messages[client_addr] = error_message

    def _is_cancelled() -> bool:
        return acquisition_cancel_events[client_addr].is_set()

    def _report_finishing(msg: str):
        """Store the 'microscope no longer needed' notice for REQFINSH polling."""
        with acquisition_locks[client_addr]:
            finishing_notices[client_addr] = msg

    with acquisition_locks[client_addr]:
        finishing_notices[client_addr] = None

    def _report_time_lapse_warning(msg: str):
        """Store a time-lapse 'falling behind' warning for REQTWARN polling.

        The server keeps returning the same warning on every poll until the
        acquisition ends; the Java client de-dupes and shows it once.
        """
        with acquisition_locks[client_addr]:
            time_lapse_warnings[client_addr] = msg

    def _request_manual_focus(retries_remaining: int):
        """Signal manual focus needed and wait for user acknowledgment.

        Args:
            retries_remaining: Number of autofocus retries remaining after this

        Returns:
            str: User's choice - "retry", "skip", or "cancel"
        """
        logger.info(
            f"Manual focus requested for client {client_addr} (retries remaining: {retries_remaining})"
        )
        # Store retries remaining so REQMANF can return it
        manual_focus_retries_remaining[client_addr] = retries_remaining
        # Set request event to signal client
        manual_focus_request_events[client_addr].set()
        # Clear previous choice
        manual_focus_user_choice[client_addr] = None
        # Wait for user to acknowledge (blocks acquisition thread). Poll both
        # the manual-focus-complete event AND the acquisition-cancel event so
        # clients that cancel via CANC while the focus dialog is open don't
        # hang forever -- the cancel path now short-circuits to user_choice
        # ="cancel" even if SKPAF/ACKMF never arrives.
        logger.info("Waiting for manual focus acknowledgment from user...")
        if _cancelled_while_waiting_for_operator(
            manual_focus_complete_events[client_addr], acquisition_cancel_events[client_addr]
        ):
            logger.info(
                "Acquisition cancelled while waiting for manual focus; "
                "treating as user_choice='cancel'"
            )
            manual_focus_user_choice[client_addr] = "cancel"
        # Get user's choice
        user_choice = manual_focus_user_choice[client_addr] or "cancel"
        # Clear events for next potential use
        manual_focus_request_events[client_addr].clear()
        manual_focus_complete_events[client_addr].clear()
        manual_focus_user_choice[client_addr] = None
        manual_focus_retries_remaining[client_addr] = 0
        logger.info(f"Manual focus acknowledged, user chose: {user_choice}")
        return user_choice

    def _request_hardware_error_recovery(error_message: str) -> str:
        """Signal hardware error and wait for user to choose retry/skip/cancel.

        Args:
            error_message: Detailed error message to show to user

        Returns:
            str: User's choice - "retry", "skip", or "cancel"
        """
        logger.info(f"Hardware error recovery requested for {client_addr}")
        hardware_error_message[client_addr] = error_message
        hardware_error_request_events[client_addr].set()
        hardware_error_user_choice[client_addr] = None
        logger.info("Waiting for user to resolve hardware error...")
        if _cancelled_while_waiting_for_operator(
            hardware_error_complete_events[client_addr], acquisition_cancel_events[client_addr]
        ):
            logger.info(
                "Acquisition cancelled while waiting for the hardware error decision; "
                "treating as user_choice='cancel'"
            )
            hardware_error_user_choice[client_addr] = "cancel"
        user_choice = hardware_error_user_choice[client_addr] or "cancel"
        # Clear events
        hardware_error_request_events[client_addr].clear()
        hardware_error_complete_events[client_addr].clear()
        hardware_error_user_choice[client_addr] = None
        hardware_error_message[client_addr] = ""
        logger.info(f"Hardware error resolved, user chose: {user_choice}")
        return user_choice

    def _request_saturation_decision(saturation_reason: str) -> str:
        """Signal a saturation limit was hit and wait for the user to decide.

        Args:
            saturation_reason: Human-readable saturation-abort reason.

        Returns:
            str: User's choice - "continue" (acquire anyway) or "cancel".
        """
        logger.info(f"Saturation decision requested for {client_addr}")
        saturation_message[client_addr] = saturation_reason
        saturation_request_events[client_addr].set()
        saturation_user_choice[client_addr] = None
        # Block the acquisition thread until the user answers. Poll the
        # complete event alongside the acquisition-cancel event so a CANCEL
        # sent while the dialog is open short-circuits to "cancel" instead
        # of hanging forever.
        logger.info("Waiting for user to resolve saturation prompt...")
        if _cancelled_while_waiting_for_operator(
            saturation_complete_events[client_addr], acquisition_cancel_events[client_addr]
        ):
            logger.info(
                "Acquisition cancelled while waiting for saturation "
                "decision; treating as user_choice='cancel'"
            )
            saturation_user_choice[client_addr] = "cancel"
        user_choice = saturation_user_choice[client_addr] or "cancel"
        # Clear events for next potential use
        saturation_request_events[client_addr].clear()
        saturation_complete_events[client_addr].clear()
        saturation_user_choice[client_addr] = None
        saturation_message[client_addr] = ""
        logger.info(f"Saturation prompt resolved, user chose: {user_choice}")
        return user_choice

    return _acquisition_workflow(
        message=message,
        client_addr=client_addr,
        hardware=hardware,
        config_manager=config_manager,
        logger=logger,
        update_progress=_update_progress,
        set_state=_set_state,
        is_cancelled=_is_cancelled,
        request_manual_focus=_request_manual_focus,
        request_hardware_error_recovery=_request_hardware_error_recovery,
        request_saturation_decision=_request_saturation_decision,
        connection_config_path=active_connection_config_path,
        report_time_lapse_warning=_report_time_lapse_warning,
        report_finishing=_report_finishing,
    )


def handle_client(conn, addr):
    """Handle commands from a connected client via dispatch table.

    Each 8-byte command is looked up in COMMAND_HANDLERS and dispatched
    to the appropriate handler function. Per-client state is tracked in
    the global dicts (will migrate to ClientState in a future pass).
    """
    global server_configured, active_connection_addr, active_connection_config_path, startup_settings
    from microscope_command_server.server.handlers import COMMAND_HANDLERS, refuse_stage_move
    from microscope_command_server.server.client_state import ClientState

    logger.info(f">>> New client connected from {addr}")

    if trace_recorder is not None:
        conn = trace_recorder.wrap_connection(conn, addr)

    # Track this connection for disconnect cleanup
    with connection_state_lock:
        active_ip_connections.add(addr)

    # Initialize per-client state in global dicts
    # (legacy pattern -- will migrate to ClientState object)
    acquisition_locks[addr] = Lock()
    acquisition_states[addr] = AcquisitionState.IDLE
    acquisition_progress[addr] = (0, 0)
    acquisition_cancel_events[addr] = threading.Event()
    acquisition_failure_messages[addr] = None
    manual_focus_request_events[addr] = threading.Event()
    manual_focus_complete_events[addr] = threading.Event()
    manual_focus_user_choice[addr] = None
    manual_focus_retries_remaining[addr] = 0
    hardware_error_request_events[addr] = threading.Event()
    hardware_error_complete_events[addr] = threading.Event()
    hardware_error_user_choice[addr] = None
    hardware_error_message[addr] = ""
    saturation_request_events[addr] = threading.Event()
    saturation_complete_events[addr] = threading.Event()
    saturation_user_choice[addr] = None
    saturation_message[addr] = ""
    time_lapse_warnings[addr] = None
    finishing_notices[addr] = None

    # ClientState object for handlers that use the new pattern
    client = ClientState(addr)
    acquisition_thread = None

    # Shared kwargs passed to every handler for access to global state.
    # This dict contains everything any handler might need. Handlers
    # pick what they need via kwargs["key"] or kwargs.get("key").
    handler_kwargs = {
        # Identity
        "addr": addr,
        # Server state
        "server_configured": server_configured,
        "shutdown_event": shutdown_event,
        "connection_state_lock": connection_state_lock,
        "sequence_op_lock": sequence_op_lock,
        "active_connection_addr": active_connection_addr,
        "active_connection_config_path": active_connection_config_path,
        # Config manager (for CONFIG handler to reload settings)
        "config_manager": config_manager,
        # AcquisitionState enum (handlers import-free access)
        "AcquisitionState": AcquisitionState,
        # Acquisition workflow function (for ACQUIRE handler)
        "acquisitionWorkflow": acquisitionWorkflow,
        # Session logging control (for CONFIG handler)
        "start_session_logging": _start_session_logging,
        # Guards the hardware rather than a single client; see its definition.
        "acquisition_admission_lock": acquisition_admission_lock,
        # Per-client state dicts (legacy -- handlers access by addr)
        "acquisition_states": acquisition_states,
        "acquisition_progress": acquisition_progress,
        "acquisition_locks": acquisition_locks,
        "acquisition_cancel_events": acquisition_cancel_events,
        "acquisition_failure_messages": acquisition_failure_messages,
        "acquisition_final_z": acquisition_final_z,
        "acquisition_saturation_summary": acquisition_saturation_summary,
        "manual_focus_request_events": manual_focus_request_events,
        "manual_focus_complete_events": manual_focus_complete_events,
        "manual_focus_user_choice": manual_focus_user_choice,
        "manual_focus_retries_remaining": manual_focus_retries_remaining,
        "hardware_error_request_events": hardware_error_request_events,
        "hardware_error_complete_events": hardware_error_complete_events,
        "hardware_error_user_choice": hardware_error_user_choice,
        "hardware_error_message": hardware_error_message,
        "saturation_request_events": saturation_request_events,
        "saturation_complete_events": saturation_complete_events,
        "saturation_user_choice": saturation_user_choice,
        "saturation_message": saturation_message,
        "time_lapse_warnings": time_lapse_warnings,
        "finishing_notices": finishing_notices,
        # Acquisition thread tracking
        "acquisition_thread": acquisition_thread,
    }

    try:
        while True:
            data = conn.recv(8)
            if not data:
                logger.info(f"Client {addr} disconnected (no data)")
                break

            logger.debug(f"Received command from {addr}: {data}")

            # Look up handler in dispatch table
            handler = COMMAND_HANDLERS.get(data)
            if handler is None:
                logger.warning(f"Unknown command from {addr}: {data}")
                continue

            # A stage-moving command is refused while any acquisition is running.
            if refuse_stage_move(conn, data, acquisition_states, addr):
                continue

            # Update kwargs with current mutable state before each dispatch
            handler_kwargs["server_configured"] = server_configured
            handler_kwargs["active_connection_addr"] = active_connection_addr
            handler_kwargs["active_connection_config_path"] = active_connection_config_path
            handler_kwargs["acquisition_thread"] = acquisition_thread

            with command_scope(conn, data):
                result = handler(conn, client, hardware, startup_settings, **handler_kwargs)

            # Handle special return values from handlers
            if result == "DISCONNECT":
                logger.info(f"Client {addr} requested to disconnect")
                break
            elif result == "SHUTDOWN":
                logger.warning(f"Client {addr} requested server shutdown")
                shutdown_event.set()
                break
            elif isinstance(result, dict):
                # CONFIG handler returns updated server state
                if "server_configured" in result:
                    server_configured = result["server_configured"]
                if "active_connection_addr" in result:
                    active_connection_addr = result["active_connection_addr"]
                if "active_connection_config_path" in result:
                    active_connection_config_path = result["active_connection_config_path"]
                if "settings" in result:
                    startup_settings = result["settings"]
            elif isinstance(result, threading.Thread):
                # ACQUIRE handler returns the spawned acquisition thread
                acquisition_thread = result

            # All commands dispatched via COMMAND_HANDLERS above
            # (old 4,300-line if/elif chain removed -- see handlers/ modules)

    except Exception as e:
        logger.error(f"Error handling client {addr}: {str(e)}", exc_info=True)
    finally:
        # Cleanup
        if acquisition_thread and acquisition_thread.is_alive():
            logger.info(f"Cancelling acquisition for disconnected client {addr}")
            acquisition_cancel_events[addr].set()
            acquisition_thread.join(timeout=DISCONNECT_JOIN_TIMEOUT_S)

        if acquisition_thread and acquisition_thread.is_alive():
            # The thread may still move the stage: its state stays, so ACQUIRE and the
            # stage-moving handlers keep refusing until it has ended.
            logger.error(
                f"Acquisition for disconnected client {addr} is still running "
                f"{DISCONNECT_JOIN_TIMEOUT_S} s after cancel; keeping its state so no other "
                "acquisition is admitted until it ends"
            )
            threading.Thread(
                target=_remove_client_acquisition_state_when_done,
                args=(addr, acquisition_thread, acquisition_locks.get(addr)),
                name=f"acquisition-state-cleanup-{addr}",
                daemon=True,
            ).start()
        else:
            _remove_client_acquisition_state(addr)

        # Remove this connection from tracking and check if all connections from
        # the active IP are gone before unconfiguring.  Java uses main + aux sockets,
        # so we must NOT unconfigure when just one of them disconnects.
        with connection_state_lock:
            active_ip_connections.discard(addr)

            if active_connection_addr == addr:
                # The CONFIG-owning connection disconnected.  Check if any other
                # connections from the same IP are still alive.
                active_ip = addr[0]
                remaining = [a for a in active_ip_connections if a[0] == active_ip]
                if remaining:
                    # Hand ownership to the remaining connection
                    active_connection_addr = remaining[0]
                    logger.info(
                        f"Active connection {addr} disconnected - "
                        f"handing ownership to {active_connection_addr} "
                        f"({len(remaining)} connection(s) still active from same IP)"
                    )
                else:
                    # No more connections from this IP -- truly unconfigure
                    logger.info(
                        f"All connections from {active_ip} disconnected - server now UNCONFIGURED"
                    )
                    logger.info("Next connection will need to provide CONFIG command")
                    # Stop any orphaned sequence acquisition left running by
                    # the departed client. If the live viewer crashed or the
                    # main connection timed out mid-stream, the camera keeps
                    # streaming into MM's circular buffer indefinitely --
                    # this can hard-lock the Hamamatsu sCMOS driver and
                    # MicroManager itself (observed on OWS3 2026-04-09).
                    try:
                        if hardware is not None and hardware.core.is_sequence_running():
                            logger.warning(
                                "Stopping orphaned sequence acquisition left by disconnected client"
                            )
                            hardware.core.stop_sequence_acquisition()
                    except Exception as stop_err:
                        logger.error("Failed to stop orphaned sequence acquisition: %s", stop_err)
                    _stop_session_logging()
                    server_configured = False
                    active_connection_addr = None
                    active_connection_config_path = None
            else:
                # Not the active connection -- just remove from tracking
                logger.debug(f"Non-active connection {addr} disconnected")

        conn.close()
        logger.info(f"<<< Client {addr} disconnected and cleaned up")


def _configure_boot_logging() -> None:
    """Boot/pre-connection logging goes to the console and a fallback file."""
    current_file_path = pathlib.Path(__file__).resolve()
    base_dir = current_file_path.parent
    log_dir = base_dir / "server_logfiles"
    log_dir.mkdir(parents=True, exist_ok=True)
    boot_log_filename = log_dir / f'qp_server_boot_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[logging.FileHandler(boot_log_filename), logging.StreamHandler()],
    )


def load_startup_settings() -> dict:
    """Load the generic startup configuration into the module globals and return it.

    The microscope-specific config is loaded later by the CONFIG command. The
    generic one only allows exploratory XYZ movements.
    """
    global config_manager, startup_settings, package_dir

    logger.info("Loading generic startup configuration...")
    config_manager = ConfigManager()
    package_dir = pathlib.Path(__file__).parent.parent

    # config_generic.yml ships inside the package (configurations/), so the
    # wheel and an editable install find it the same way. The fallback below
    # mirrors it and only runs if the file has been removed.
    generic_config_path = package_dir / "configurations" / "config_generic.yml"
    if generic_config_path.exists():
        logger.info(f"Loading generic startup config from {generic_config_path}")
        startup_settings = config_manager.load_config_file(str(generic_config_path))
    else:
        logger.warning("Generic config file not found, using hardcoded minimal defaults")
        startup_settings = {
            "microscope": {"name": "Generic", "type": "Unconfigured"},
            "stage": {
                "stage_id": "GENERIC_STAGE",
                "limits": {
                    "x_um": {"low": -100000, "high": 100000},
                    "y_um": {"low": -100000, "high": 100000},
                    "z_um": {"low": -20000, "high": 20000},
                },
            },
            "ppm_optics": "NA",
            "modalities": {},
            "hardware": {},
            "id_stage": {},
            "id_detector": {},
            "id_camera": {},
        }

    # Load LOCI resources if available (for device lookup during ACQUIRE)
    loci_rsc_file = package_dir / "configurations" / "resources" / "resources_LOCI.yml"
    if loci_rsc_file.exists():
        loci_resources = config_manager.load_config_file(str(loci_rsc_file))
        startup_settings.update(loci_resources)
        logger.info("Loaded LOCI resources for hardware device lookup")
    else:
        logger.warning("LOCI resources file not found - device lookups may fail during ACQUIRE")
    return startup_settings


def build_hardware(new_core, new_studio):
    """Build the PycromanagerHardware over ``new_core``/``new_studio`` into the module globals.

    Used by initialize_server() for the live or demo core and by the trace
    replayer for a ReplayCore; the same code path either way.
    """
    global core, studio, hardware

    core = new_core
    studio = new_studio
    hardware = PycromanagerHardware(core, studio, startup_settings)
    # A camera switch (set_active_camera) tells the ConfigManager, so later config
    # loads merge the new camera's per_detector values.
    hardware.config_manager = config_manager
    # Every stop-and-snap autofocus reports its progress to the operator's display.
    from microscope_command_server.server.af_events import AF_EVENTS

    hardware.autofocus_listener = AF_EVENTS
    logger.info("Hardware initialized with generic config")
    return hardware


def reset_connection_state() -> None:
    """Forget every client: the server is unconfigured again (used between replays)."""
    global server_configured, active_connection_addr, active_connection_config_path

    with connection_state_lock:
        server_configured = False
        active_connection_addr = None
        active_connection_config_path = None
        active_ip_connections.clear()
    shutdown_event.clear()


def initialize_server(demo: bool = False, trace_dir: str = None):
    """Configure boot logging and initialize hardware for the server process.

    ``demo=True`` skips Micro-Manager entirely and drives the simulated
    microscope in :mod:`microscope_command_server.demo` instead.
    ``trace_dir`` (or the MICROSCOPE_TRACE_DIR environment variable) records
    the session for replay; see :mod:`microscope_command_server.trace`.

    Must be called exactly once, by main(), before any handler thread runs.
    Splitting these side effects out of module top level is what makes
    `from microscope_command_server.server.qp_server import AcquisitionState`
    (the lazy import in handlers/status.py) safe -- otherwise Python would
    re-run hardware init the second time the module is loaded under its
    package-qualified name, on top of the script-name `__main__` load.
    """
    global trace_recorder

    _configure_boot_logging()
    # Every ERROR record, kept for HWSTAT so QPSC can show it to the operator.
    from microscope_command_server.server import error_feed

    error_feed.install()
    load_startup_settings()

    # Initialize hardware with generic config (will be replaced during ACQUIRE)
    if demo:
        # No Micro-Manager and no hardware: the production camera/stage classes
        # and every handler run unchanged against an in-memory core.
        from microscope_command_server.demo.virtual_microscope import DemoCore, DemoStudio

        logger.info("=" * 60)
        logger.info("DEMO MODE: no Micro-Manager, driving a simulated microscope")
        logger.info("=" * 60)
        new_core = DemoCore()
        new_studio = DemoStudio(new_core)
    else:
        # OPTION 1 (ACTIVE): Fail-fast - require Micro-Manager at startup
        logger.info("Initializing Micro-Manager connection...")
        new_core, new_studio = init_pycromanager_with_logger()

    trace_recorder = SessionRecorder.from_flag_or_env(trace_dir, demo=demo)
    if trace_recorder is not None:
        new_core = trace_recorder.wrap_core(new_core)
        new_studio = trace_recorder.wrap_studio(new_studio)

    build_hardware(new_core, new_studio)
    logger.info(
        "Server ready - microscope-specific config will be loaded from ACQUIRE --yaml parameter"
    )


def parse_args(argv=None):
    """Command-line options. ``--demo`` runs without Micro-Manager or hardware."""
    import argparse

    parser = argparse.ArgumentParser(
        prog="microscope-command-server",
        description="Socket server that lets QuPath (QPSC) drive a Micro-Manager microscope.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help=(
            "Start without Micro-Manager, driving a simulated microscope "
            "(a virtual H&E slide on an XYZ stage). For trying QPSC on any computer."
        ),
    )
    parser.add_argument(
        "--trace-dir",
        metavar="DIR",
        default=None,
        help=(
            "Record this session (client commands, replies, every Micro-Manager call) "
            "into a new folder under DIR for later replay. Off by default; the "
            "MICROSCOPE_TRACE_DIR environment variable does the same."
        ),
    )
    return parser.parse_args(argv)


def main(argv=None):
    """Main server loop that accepts client connections and spawns handler threads."""
    args = parse_args(argv)
    initialize_server(demo=args.demo, trace_dir=args.trace_dir)
    logger.info("=" * 60)
    logger.info(
        "Microscope Command Server" + (" (DEMO -- simulated microscope)" if args.demo else "")
    )
    logger.info("=" * 60)
    _log_version_header()

    # Check for existing server instance BEFORE attempting to bind
    logger.info("Checking for existing server instance...")
    if check_for_existing_server("127.0.0.1", PORT):
        logger.error("=" * 60)
        logger.error("ANOTHER SERVER INSTANCE IS ALREADY RUNNING!")
        logger.error("=" * 60)
        logger.error(f"A server is already listening on port {PORT}.")
        logger.error("Please close the existing server before starting a new one.")
        logger.error("")
        logger.error("To find the existing server:")
        logger.error("  Windows: Use Task Manager to find python.exe processes")
        logger.error("  Linux: Run 'lsof -i :5000' or 'netstat -tlnp | grep 5000'")
        logger.error("=" * 60)
        print("\n" + "=" * 60)
        print("ERROR: Another server instance is already running on port {}!".format(PORT))
        print("Please close the existing server before starting a new one.")
        print("=" * 60 + "\n")
        sys.exit(1)

    logger.info("No existing server instance found. Proceeding with startup...")

    logger.info("Server configuration:")
    logger.info(f"  Host: {HOST}")
    logger.info(f"  Port: {PORT}")
    if args.demo:
        logger.info("  Micro-Manager core: SIMULATED (demo mode, no hardware)")
    else:
        logger.info(f"  Micro-Manager core: {'Connected' if core else 'Not connected'}")
    logger.info(f"  Hardware: {'Initialized' if hardware else 'Not initialized'}")
    if trace_recorder is not None:
        logger.info(f"  Trace recording: {trace_recorder.directory}")

    # Log loaded configuration
    microscope_info = startup_settings.get("microscope", {})
    logger.info(f"  Microscope: {microscope_info.get('name', 'Unknown')}")
    logger.info(f"  Type: {microscope_info.get('type', 'Unknown')}")

    logger.info("Features:")
    logger.info("  - Status monitoring")
    logger.info("  - Progress tracking")
    logger.info("  - Cancellation support")
    logger.info("  - Enhanced logging")
    logger.info("  - Multi-instance detection")
    logger.info("=" * 60)

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((HOST, PORT))
        s.listen()
        logger.info(f"Server listening on {HOST}:{PORT}")
        logger.info("Ready for connections...")

        threads = []

        while not shutdown_event.is_set():
            try:
                s.settimeout(1.0)
                conn, addr = s.accept()
                thread = threading.Thread(target=handle_client, args=(conn, addr), daemon=True)
                thread.start()
                threads.append(thread)
            except socket.timeout:
                continue
            except OSError:
                break

        logger.info("Server shutting down. Waiting for client threads to finish...")
        shutdown_event.set()

        for t in threads:
            t.join(timeout=5.0)

        if trace_recorder is not None:
            trace_recorder.close()
        logger.info("Server has shut down.")


if __name__ == "__main__":
    main()
