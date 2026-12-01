"""The standby's request loop (restore-disk-remote), driven with a dict and a fake clock."""

from __future__ import annotations

from collections.abc import Callable

import pytest

from duplexresume.standby import ORPHANED, STOPPED, answer_requests

URL = "wss://standby.example/api/chat"


class Clock:
    """A fake monotonic clock; `sleep` advances it and runs scheduled actions."""

    def __init__(self) -> None:
        self.now = 0.0
        self.events: list[tuple[float, Callable[[], None]]] = []

    def at(self, t: float, action) -> None:
        self.events.append((t, action))
        self.events.sort(key=lambda e: e[0])

    def sleep(self, seconds: float) -> None:
        self.now += seconds
        while self.events and self.events[0][0] <= self.now:
            self.events.pop(0)[1]()


def run(store: dict, clock: Clock, *, reload=lambda: None, exit_code=lambda: None) -> str:
    return answer_requests(
        store.get, store.__setitem__, reload, exit_code, URL,
        liveness_s=120, poll_s=1, clock=lambda: clock.now, sleep=clock.sleep,
    )


def beating(store: dict, clock: Clock, until: float, every: float = 10) -> None:
    """Schedule A's beat every `every` seconds until `until`."""
    t = every
    while t <= until:
        clock.at(t, lambda: store.__setitem__("beat", store.get("beat", 0) + 1))
        t += every


def test_reload_is_acknowledged_then_stop_returns():
    store, clock, reloads = {"beat": 0}, Clock(), []
    beating(store, clock, until=1000)
    clock.at(5, lambda: store.__setitem__("request", {"id": 1, "op": "reload", "session_id": "s"}))
    clock.at(9, lambda: store.__setitem__("request", {"id": 2, "op": "stop"}))
    assert run(store, clock, reload=lambda: reloads.append(clock.now)) == STOPPED
    assert reloads == [5]
    assert store["ack"] == {"id": 1, "error": None, "url": URL}


def test_a_request_is_answered_once():
    store, clock, reloads = {"beat": 0}, Clock(), []
    beating(store, clock, until=1000)
    clock.at(5, lambda: store.__setitem__("request", {"id": 1, "op": "reload", "session_id": "s"}))
    clock.at(50, lambda: store.__setitem__("request", {"id": 2, "op": "stop"}))
    run(store, clock, reload=lambda: reloads.append(clock.now))
    assert reloads == [5]  # the same request seen on later polls is not reloaded again


def test_reload_error_is_acknowledged_not_raised():
    store, clock = {"beat": 0}, Clock()
    beating(store, clock, until=1000)
    clock.at(5, lambda: store.__setitem__("request", {"id": 1, "op": "reload", "session_id": "s"}))
    clock.at(9, lambda: store.__setitem__("request", {"id": 2, "op": "stop"}))

    def reload():
        raise RuntimeError("files are open")

    assert run(store, clock, reload=reload) == STOPPED
    assert store["ack"] == {"id": 1, "error": "files are open", "url": URL}


def test_stops_when_a_stops_beating():
    """A was preempted after 300 s: no "stop" ever arrives, and B ends on its own about
    `liveness_s` after the last beat instead of holding the GPU."""
    store, clock = {"beat": 0}, Clock()
    beating(store, clock, until=300)
    assert run(store, clock) == ORPHANED
    assert 420 < clock.now <= 422


def test_stops_when_a_never_beats():
    """A rescheduled standby whose A is gone: no beat changes after B starts."""
    store, clock = {"beat": 7}, Clock()
    assert run(store, clock) == ORPHANED
    assert 120 < clock.now <= 122


def test_keeps_serving_while_a_beats():
    store, clock = {"beat": 0}, Clock()
    beating(store, clock, until=3600)
    clock.at(3000, lambda: store.__setitem__("request", {"id": 1, "op": "stop"}))
    assert run(store, clock) == STOPPED
    assert clock.now == pytest.approx(3000)


def test_server_exit_raises():
    store, clock = {"beat": 0}, Clock()
    beating(store, clock, until=1000)
    codes = iter([None, None, 1])
    with pytest.raises(RuntimeError, match="exited with code 1"):
        run(store, clock, exit_code=lambda: next(codes))
