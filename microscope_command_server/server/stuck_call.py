"""Says so in the log when a hardware call that should be quick has not returned.

A call into Micro-Manager that never returns blocks its connection and every later command
that needs the same device, and the server otherwise logs nothing about it (2026-12-05: a
camera stop hung for good and the only sign was a client timing out).
"""

from __future__ import annotations

import logging
import threading
from contextlib import contextmanager

logger = logging.getLogger(__name__)

#: A quick hardware call still running after this long is reported, s.
STUCK_AFTER_S = 15.0


@contextmanager
def report_if_stuck(what: str, after_s: float = STUCK_AFTER_S, log=None):
    """Log one ERROR if the block is still running after ``after_s`` seconds.

    ``what`` names the call ("stopping the camera"). Nothing is interrupted: a call stuck in
    Micro-Manager cannot be cancelled from here, only reported.
    """
    out = log or logger

    def report():
        out.error(
            "Micro-Manager has not returned from %s for %.0f s. Commands that need the same "
            "device will wait behind it. If it does not return, restart Micro-Manager or the "
            "hardware, then this server.",
            what,
            after_s,
        )

    timer = threading.Timer(after_s, report)
    timer.daemon = True
    timer.start()
    try:
        yield
    finally:
        timer.cancel()
