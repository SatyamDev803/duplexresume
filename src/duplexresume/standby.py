"""The standby's side of restore-disk-remote's control channel, kept free of Modal so it can
be tested without it (modal_app.py passes a modal.Dict's get and set).

Container A and the standby (container B) share a key-value store. A writes "request"
({"id", "op", "session_id"}) and bumps a "beat" counter every few seconds for as long as it
runs; B answers each request in "ack" ({"id", "error", "url"}). Ids only grow, so neither side
mistakes an old message for a new one.

The beat exists because A's own clean-up (sending "stop") does not run when A's container is
preempted or replaced: without it, B would wait for a "stop" that never comes and hold a GPU
until its function timeout.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

STOPPED = "stop"  # A asked B to stop
ORPHANED = "orphaned"  # A stopped beating: it died or was replaced without stopping B


def answer_requests(
    get: Callable[[str], Any],
    put: Callable[[str, Any], None],
    reload: Callable[[], None],
    server_exit_code: Callable[[], int | None],
    url: str,
    *,
    liveness_s: float,
    poll_s: float,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> str:
    """Serve A's requests until A asks B to stop (returns STOPPED) or A's beat has not
    changed for `liveness_s` seconds (returns ORPHANED). On "reload", call `reload` (make A's
    latest Volume commit visible here) and acknowledge with B's URL, or with the error if
    the reload failed. Raises if the server process has exited.

    The beat is compared with the last value seen, timed by B's own clock, so the two
    containers' clocks never need to agree."""
    done = 0
    last_beat = get("beat")
    beat_seen_at = clock()
    while True:
        code = server_exit_code()
        if code is not None:
            raise RuntimeError(f"standby server exited with code {code}")
        beat = get("beat")
        if beat != last_beat:
            last_beat, beat_seen_at = beat, clock()
        elif clock() - beat_seen_at > liveness_s:
            return ORPHANED
        request = get("request")
        if request is None or request["id"] <= done:
            sleep(poll_s)
            continue
        if request["op"] == "stop":
            return STOPPED
        error = None
        try:
            reload()
        except RuntimeError as exc:  # e.g. a file on the Volume is open in this container
            error = str(exc)
        put("ack", {"id": request["id"], "error": error, "url": url})
        done = request["id"]
