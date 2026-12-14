"""An operator prompt ends on cancel, and a disconnect does not forget a running acquisition.

The hardware-error prompt waited for its acknowledgment with no cancel poll, so a canceled run
stayed CANCELLING until the client disconnected. On disconnect the per-client acquisition state
was deleted after a 10 s join whether or not the thread had ended, after which a second
acquisition was admitted onto the same stage.
"""

import threading
import time

import pytest

from microscope_command_server.server import qp_server
from microscope_command_server.server.handlers import COMMAND_HANDLERS
from microscope_command_server.server.handlers.busy import acquisition_in_progress

ADDR = ("127.0.0.1", 59991)

_PER_CLIENT = [
    "acquisition_locks",
    "acquisition_states",
    "acquisition_progress",
    "acquisition_cancel_events",
    "acquisition_failure_messages",
    "manual_focus_request_events",
    "manual_focus_complete_events",
    "manual_focus_user_choice",
    "manual_focus_retries_remaining",
    "hardware_error_request_events",
    "hardware_error_complete_events",
    "hardware_error_user_choice",
    "hardware_error_message",
    "saturation_request_events",
    "saturation_complete_events",
    "saturation_user_choice",
    "saturation_message",
    "time_lapse_warnings",
    "finishing_notices",
]


@pytest.fixture
def client_state():
    """Per-client entries as handle_client creates them, removed afterwards."""
    qp_server.acquisition_locks[ADDR] = threading.Lock()
    qp_server.acquisition_states[ADDR] = qp_server.AcquisitionState.RUNNING
    qp_server.acquisition_cancel_events[ADDR] = threading.Event()
    for name in ("manual_focus", "hardware_error", "saturation"):
        getattr(qp_server, f"{name}_request_events")[ADDR] = threading.Event()
        getattr(qp_server, f"{name}_complete_events")[ADDR] = threading.Event()
        getattr(qp_server, f"{name}_user_choice")[ADDR] = None
    yield
    for name in _PER_CLIENT:
        getattr(qp_server, name).pop(ADDR, None)


def _run_prompt(monkeypatch, ask):
    """Run acquisitionWorkflow with a workflow that only asks one prompt; return (thread, result)."""
    result = {}

    def fake_workflow(**kwargs):
        result["choice"] = ask(kwargs)

    monkeypatch.setattr(qp_server, "_acquisition_workflow", fake_workflow)
    thread = threading.Thread(target=qp_server.acquisitionWorkflow, args=("msg", ADDR), daemon=True)
    thread.start()
    return thread, result


@pytest.mark.parametrize(
    "ask",
    [
        lambda kw: kw["request_hardware_error_recovery"]("stage did not move"),
        lambda kw: kw["request_manual_focus"](2),
        lambda kw: kw["request_saturation_decision"]("too bright"),
    ],
    ids=["hardware error", "manual focus", "saturation"],
)
def test_cancel_releases_an_open_prompt(monkeypatch, client_state, ask):
    thread, result = _run_prompt(monkeypatch, ask)
    time.sleep(0.3)
    assert thread.is_alive(), "the prompt is waiting for the operator"

    qp_server.acquisition_cancel_events[ADDR].set()
    thread.join(timeout=3)
    try:
        assert not thread.is_alive(), "the prompt was still waiting 3 s after cancel"
        assert result["choice"] == "cancel"
    finally:
        # Release a prompt that ignored the cancel so the thread does not outlive the test.
        for name in ("manual_focus", "hardware_error", "saturation"):
            getattr(qp_server, f"{name}_complete_events")[ADDR].set()
        thread.join(timeout=3)


def test_an_answered_hardware_error_prompt_returns_the_answer(monkeypatch, client_state):
    thread, result = _run_prompt(
        monkeypatch, lambda kw: kw["request_hardware_error_recovery"]("stage did not move")
    )
    time.sleep(0.3)
    assert qp_server.hardware_error_request_events[ADDR].is_set()
    qp_server.hardware_error_user_choice[ADDR] = "retry"
    qp_server.hardware_error_complete_events[ADDR].set()
    thread.join(timeout=3)
    assert result["choice"] == "retry"
    assert not qp_server.hardware_error_request_events[ADDR].is_set()


class OneCommandConnection:
    """A client that sends one command and disconnects."""

    def __init__(self, command):
        self._pending = [command, b""]
        self.closed = False

    def recv(self, n):
        return self._pending.pop(0)

    def sendall(self, data):
        pass

    def close(self):
        self.closed = True


def test_disconnect_keeps_the_state_of_an_acquisition_that_is_still_running(monkeypatch):
    command = b"TESTACQ_"
    release = threading.Event()

    def stuck_acquisition():
        # A long step that does not notice the cancel flag (a multi-second exposure).
        release.wait(timeout=30)
        qp_server.acquisition_progress[ADDR] = (1, 1)
        qp_server.acquisition_states[ADDR] = qp_server.AcquisitionState.CANCELLED

    def fake_acquire(conn, client, hardware, settings, **kwargs):
        kwargs["acquisition_states"][ADDR] = qp_server.AcquisitionState.RUNNING
        thread = threading.Thread(target=stuck_acquisition, daemon=True)
        thread.start()
        return thread

    monkeypatch.setitem(COMMAND_HANDLERS, command, fake_acquire)
    monkeypatch.setattr(qp_server, "trace_recorder", None)
    monkeypatch.setattr(qp_server, "DISCONNECT_JOIN_TIMEOUT_S", 0.2, raising=False)
    conn = OneCommandConnection(command)
    try:
        qp_server.handle_client(conn, ADDR)

        assert conn.closed
        assert qp_server.acquisition_cancel_events[ADDR].is_set(), "the run was told to stop"
        assert (
            acquisition_in_progress(qp_server.acquisition_states) == ADDR
        ), "a new acquisition would be admitted while the old thread still drives the stage"

        release.set()
        deadline = time.time() + 5
        while ADDR in qp_server.acquisition_states and time.time() < deadline:
            time.sleep(0.05)
        assert ADDR not in qp_server.acquisition_states, "state is removed once the thread ends"
        assert ADDR not in qp_server.acquisition_locks
        assert ADDR not in qp_server.acquisition_cancel_events
    finally:
        release.set()
        for name in _PER_CLIENT:
            getattr(qp_server, name).pop(ADDR, None)


def test_disconnect_with_no_acquisition_removes_the_state_at_once(monkeypatch):
    monkeypatch.setattr(qp_server, "trace_recorder", None)
    try:
        qp_server.handle_client(OneCommandConnection(b""), ADDR)
        assert ADDR not in qp_server.acquisition_states
        assert ADDR not in qp_server.acquisition_locks
    finally:
        for name in _PER_CLIENT:
            getattr(qp_server, name).pop(ADDR, None)
