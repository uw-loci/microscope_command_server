"""The server's recent ERROR log records, kept so the client can show them to the operator.

Every record logged at ERROR or above anywhere in the server is kept here (the last
``MAX_RECORDS``), numbered in order. HWSTAT returns them, so QPSC sees a server error within a
few seconds even when no command was waiting on it (a Live stream that stops, a background
thread that dies) and can tell the operator instead of leaving it in a log file.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from typing import Dict, List

#: How many records are kept.
MAX_RECORDS = 50

#: Longest message sent, in characters.
MAX_MESSAGE = 400

#: How many of the newest records a new error is compared with to count it as a repeat.
REPEAT_WINDOW = 10


class ErrorFeed(logging.Handler):
    """A logging handler that keeps the last ERROR records, each with a sequence number.

    A record whose logger and message equal one of the last ``REPEAT_WINDOW`` records is not
    stored again; that record's ``repeats`` count goes up and it moves to the end instead, so
    pollers failing every second in turn show as a few lines.
    """

    def __init__(self, level: int = logging.ERROR, max_records: int = MAX_RECORDS):
        super().__init__(level)
        self._records: deque = deque(maxlen=max_records)
        self._seq = 0
        self._lock2 = threading.Lock()

    def emit(self, record: logging.LogRecord) -> None:
        try:
            # The first line only: a Micro-Manager error carries the bridge's Java stack trace
            # on the lines after it, which the operator does not need (the log keeps it).
            message = _first_line(record.getMessage())
            if record.exc_info and record.exc_info[1] is not None:
                exc = record.exc_info[1]
                message = f"{message} ({type(exc).__name__}: {_first_line(str(exc))})"
            message = message.encode("ascii", errors="replace").decode("ascii")
            message = " ".join(message.split())[:MAX_MESSAGE]
            with self._lock2:
                # A repeat of any of the recent records is counted on that record and moved to
                # the end, so several pollers failing in turn (Micro-Manager closed) stay a few
                # records instead of filling the feed.
                for i in range(
                    len(self._records) - 1, max(-1, len(self._records) - 1 - REPEAT_WINDOW), -1
                ):
                    rec = self._records[i]
                    if rec["logger"] == record.name and rec["message"] == message:
                        del self._records[i]
                        rec["repeats"] += 1
                        rec["last_time"] = record.created
                        self._seq += 1
                        rec["seq"] = self._seq
                        self._records.append(rec)
                        return
                self._seq += 1
                self._records.append(
                    {
                        "seq": self._seq,
                        "time": record.created,
                        "last_time": record.created,
                        "level": record.levelname,
                        "logger": record.name,
                        "message": message,
                        "repeats": 1,
                    }
                )
        except Exception:  # noqa: BLE001 -- a logging handler must never raise
            self.handleError(record)

    @property
    def latest_seq(self) -> int:
        """The sequence number of the newest record; 0 when none."""
        with self._lock2:
            return self._seq

    def recent(self, limit: int = 20) -> List[Dict]:
        """Copies of the newest ``limit`` records, oldest first."""
        with self._lock2:
            items = list(self._records)[-limit:]
        return [dict(r) for r in items]


def _first_line(text: str) -> str:
    """The first non-blank line of ``text``, stripped; "" when there is none."""
    for line in (text or "").splitlines():
        if line.strip():
            return line.strip()
    return ""


#: The one feed for the server process, attached to the root logger by ``install``.
error_feed = ErrorFeed()


def install() -> ErrorFeed:
    """Attaches the feed to the root logger once and returns it."""
    root = logging.getLogger()
    if error_feed not in root.handlers:
        root.addHandler(error_feed)
    return error_feed


def snapshot(limit: int = 20) -> Dict:
    """What HWSTAT adds: ``{"error_seq": n, "errors": [...], "server_time": epoch s}``."""
    return {
        "error_seq": error_feed.latest_seq,
        "errors": error_feed.recent(limit),
        "server_time": time.time(),
    }
