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


class ErrorFeed(logging.Handler):
    """A logging handler that keeps the last ERROR records, each with a sequence number.

    A record whose logger and message equal the previous record's is not stored again; the
    previous record's ``repeats`` count goes up instead, so a loop failing every 100 ms shows
    as one line.
    """

    def __init__(self, level: int = logging.ERROR, max_records: int = MAX_RECORDS):
        super().__init__(level)
        self._records: deque = deque(maxlen=max_records)
        self._seq = 0
        self._lock2 = threading.Lock()

    def emit(self, record: logging.LogRecord) -> None:
        try:
            message = record.getMessage()
            if record.exc_info and record.exc_info[1] is not None:
                exc = record.exc_info[1]
                message = f"{message} ({type(exc).__name__}: {exc})"
            message = message.encode("ascii", errors="replace").decode("ascii")
            message = " ".join(message.split())[:MAX_MESSAGE]
            with self._lock2:
                last = self._records[-1] if self._records else None
                if last and last["logger"] == record.name and last["message"] == message:
                    last["repeats"] += 1
                    last["last_time"] = record.created
                    self._seq += 1
                    last["seq"] = self._seq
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
