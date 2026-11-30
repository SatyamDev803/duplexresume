"""Session-aware server over a real websocket, Opus included, on the CPU fakes."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest
import sphn
from aiohttp import WSMsgType
from aiohttp.test_utils import TestClient, TestServer

from fakes import make_fake_bundle
from duplexresume.bundle import ModelBundle
from duplexresume.session_store import SessionStore
from duplexresume.server import SessionServer

SR = 24000
FRAME = 1920
PROMPT = "You interview backend engineers."


@dataclass
class Rig:
    server: SessionServer
    bundle: ModelBundle
    client: TestClient
    tmp: Path

    @property
    def snaps(self) -> Path:
        return self.tmp / "snaps"

    def metrics(self) -> list[dict]:
        path = self.tmp / "metrics.jsonl"
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text().splitlines()]


async def _rig(
    tmp_path: Path,
    max_pinned_frames: int = 512,
    pin_in_model: bool = False,
    store: SessionStore | None = None,
    **lm_kwargs,
) -> AsyncIterator[Rig]:
    if pin_in_model:
        lm_kwargs["max_pinned_frames"] = max_pinned_frames
    bundle = make_fake_bundle(**lm_kwargs)
    server = SessionServer(
        bundle,
        store if store is not None else SessionStore(),
        snapshot_dir=tmp_path / "snaps",
        max_pinned_frames=max_pinned_frames,
        metrics_log=tmp_path / "metrics.jsonl",
    )
    async with TestClient(TestServer(server.make_app())) as client:
        yield Rig(server, bundle, client, tmp_path)


@pytest.fixture
async def rig(tmp_path: Path) -> AsyncIterator[Rig]:
    async for r in _rig(tmp_path):
        yield r


@dataclass
class Conn:
    ws: object
    writer: sphn.OpusStreamWriter = field(default_factory=lambda: sphn.OpusStreamWriter(SR))
    events: list[dict] = field(default_factory=list)
    audio_messages: int = 0
    text: list[str] = field(default_factory=list)
    closed: bool = False
    handshake: bool = False

    async def send_pcm(self, pcm: np.ndarray) -> None:
        self.writer.append_pcm(pcm.astype(np.float32))
        data = self.writer.read_bytes()
        if len(data) > 0:
            await self.ws.send_bytes(b"\x01" + data)

    async def send_frames(self, n: int, start: int = 0) -> None:
        for i in range(start, start + n):
            t = np.arange(FRAME) + i * FRAME
            await self.send_pcm(0.3 * np.sin(t * 0.02))
            await asyncio.sleep(0)

    async def read(self, timeout: float = 0.05) -> bool:
        """Read one message; False when nothing arrived in time or the socket closed."""
        try:
            msg = await asyncio.wait_for(self.ws.receive(), timeout)
        except asyncio.TimeoutError:
            return False
        if msg.type in (WSMsgType.CLOSE, WSMsgType.CLOSED, WSMsgType.CLOSING, WSMsgType.ERROR):
            self.closed = True
            return False
        kind, payload = msg.data[0], msg.data[1:]
        if kind == 0:
            self.handshake = True
        elif kind == 1:
            self.audio_messages += 1
        elif kind == 2:
            self.text.append(payload.decode())
        elif kind == 3:
            self.events.append(json.loads(payload.decode()))
        return True

    async def read_until(self, cond: Callable[[], bool], timeout: float = 5.0) -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while not cond():
            if loop.time() > deadline:
                raise AssertionError("condition not met in time")
            if not await self.read() and self.closed:
                if not cond():
                    raise AssertionError("socket closed before the condition was met")
                return


async def _connect(rig: Rig, **params) -> Conn:
    query = {"text_prompt": PROMPT, "voice_prompt": "NATF0.pt", "seed": "1"}
    query.update({k: str(v) for k, v in params.items()})
    ws = await rig.client.ws_connect("/api/chat", params=query)
    return Conn(ws)


async def _until(cond: Callable[[], bool], timeout: float = 5.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not cond():
        if loop.time() > deadline:
            raise AssertionError("condition not met in time")
        await asyncio.sleep(0.01)


async def _session(rig: Rig, frames: int, **params) -> Conn:
    """Connect, wait for the handshake, stream `frames` frames, wait until processed."""
    conn = await _connect(rig, **params)
    await conn.read_until(lambda: conn.handshake)
    start = rig.bundle.frames_seen()
    await conn.send_frames(frames)
    await _until(lambda: rig.bundle.frames_seen() >= start + frames - 3)  # Opus lags ~2 frames
    return conn


def _saved(rig: Rig, session_id: str) -> list[dict]:
    return [m for m in rig.metrics() if m["type"] == "saved" and m["session_id"] == session_id]


async def test_fresh_session_handshake_and_audio(rig: Rig):
    conn = await _session(rig, 10)
    await conn.read_until(lambda: conn.audio_messages > 0 and len(conn.text) > 0)
    await conn.ws.close()
    await _until(lambda: any(m["type"] == "session_end" for m in rig.metrics()))

    end = next(m for m in rig.metrics() if m["type"] == "session_end")
    assert end["steps"] >= 7
    assert {"step_ms_p50", "step_ms_p95", "step_ms_max", "steps_over_80ms"} <= end.keys()


async def test_disconnect_then_restore_continues(rig: Rig):
    first = await _session(rig, 25, session_id="s1")
    await first.ws.close()
    await _until(lambda: _saved(rig, "s1"))
    saved = _saved(rig, "s1")[0]

    second = await _connect(rig, session_id="s1", resume="restore")
    await second.read_until(lambda: second.handshake and second.events)
    restored = second.events[0]
    assert restored["type"] == "restored"
    assert restored["frames_seen"] == saved["frames_seen"]
    assert restored["tier"] == "gpu"
    assert restored["snapshot_bytes"] == saved["snapshot_bytes"] > 0
    assert restored["restore_ms"] >= 0
    assert rig.bundle.frames_seen() == saved["frames_seen"]  # not reset

    await second.send_frames(10, start=25)
    await _until(lambda: rig.bundle.frames_seen() >= saved["frames_seen"] + 7)
    await second.ws.close()


async def test_fresh_resets_state(rig: Rig):
    first = await _session(rig, 25, session_id="s1")
    await first.ws.close()
    await _until(lambda: _saved(rig, "s1"))

    again = await _connect(rig, session_id="s1", resume="fresh")
    await again.read_until(lambda: again.handshake)
    assert rig.bundle.frames_seen() == rig.bundle.lm_gen.prompt_frames()
    assert not again.events
    await again.ws.close()


async def test_restore_unknown_session_errors(rig: Rig):
    conn = await _connect(rig, session_id="nobody", resume="restore")
    await conn.read_until(lambda: conn.closed)
    assert conn.events == [{"type": "error", "code": "session_not_found"}]
    assert not conn.handshake


async def test_restore_prompt_mismatch_errors(rig: Rig):
    first = await _session(rig, 5, session_id="s1")
    await first.ws.close()
    await _until(lambda: _saved(rig, "s1"))
    frames_before = rig.bundle.frames_seen()

    conn = await _connect(rig, session_id="s1", resume="restore", text_prompt="Another role.")
    await conn.read_until(lambda: conn.closed)
    assert conn.events == [{"type": "error", "code": "prompt_mismatch"}]
    assert not conn.handshake
    assert rig.bundle.frames_seen() == frames_before  # nothing restored


@pytest.mark.parametrize("session_id", ["../x", "a/b", "x" * 200])
async def test_invalid_session_id_rejected(rig: Rig, session_id: str):
    # rig.tmp.parent is pytest's shared base directory, which also holds other tests'
    # snapshots: check that this connection created no new snapshot file anywhere in it.
    before = set(rig.tmp.parent.rglob("*.safetensors"))
    conn = await _connect(rig, session_id=session_id, tier="disk")
    await conn.read_until(lambda: conn.closed)
    assert conn.events == [{"type": "error", "code": "invalid_session_id"}]
    assert not rig.snaps.exists() or not any(rig.snaps.rglob("*"))
    assert set(rig.tmp.parent.rglob("*.safetensors")) == before


@pytest.mark.parametrize(
    "params",
    [{"resume": "later"}, {"tier": "tape"}, {"resume": "restore"}, {"seed": "abc"}, {"precision": "fp4"}],
)
async def test_bad_request_rejected(rig: Rig, params: dict):
    conn = await _connect(rig, **params)
    await conn.read_until(lambda: conn.closed)
    assert conn.events == [{"type": "error", "code": "invalid_request"}]


async def test_drop_during_prefill_saves_nothing(tmp_path: Path):
    async for slow in _rig(tmp_path, prefill_delay_s=0.3):
        conn = await _connect(slow, session_id="s1")
        await asyncio.sleep(0.05)  # server is inside the prefill now
        await conn.ws.close()
        await asyncio.sleep(0.5)  # prefill ends, server sees the client is gone
        assert not _saved(slow, "s1")

        again = await _connect(slow, session_id="s1", resume="restore")
        await again.read_until(lambda: again.closed)
        assert again.events == [{"type": "error", "code": "session_not_found"}]


async def test_partial_frame_dropped(rig: Rig):
    conn = await _connect(rig, session_id="s1")
    await conn.read_until(lambda: conn.handshake)
    start = rig.bundle.frames_seen()
    await conn.send_pcm(0.3 * np.sin(np.arange(FRAME * 3 // 2) * 0.02))
    await asyncio.sleep(0.2)
    await conn.ws.close()
    await _until(lambda: _saved(rig, "s1"))

    saved = _saved(rig, "s1")[0]
    assert saved["frames_seen"] - start <= 1  # never a half frame
    assert saved["dropped_samples"] >= 0
    assert saved["frames_seen"] == rig.bundle.frames_seen()


async def test_same_session_second_client_waits(rig: Rig):
    first = await _session(rig, 10, session_id="s1")

    second = await _connect(rig, session_id="s1", resume="restore")
    await asyncio.sleep(0.2)
    assert not await second.read(0.1)  # still waiting on the server lock
    assert not second.handshake

    await first.send_frames(10, start=10)
    await asyncio.sleep(0.3)
    await first.ws.close()

    await second.read_until(lambda: second.handshake and second.events)
    saves = _saved(rig, "s1")
    assert len(saves) == 1
    assert second.events[0]["frames_seen"] == saves[0]["frames_seen"]
    await second.ws.close()
    await _until(lambda: len(_saved(rig, "s1")) == 2)


async def test_disk_tier_restore(rig: Rig):
    first = await _session(rig, 15, session_id="s1", tier="disk")
    await first.ws.close()
    await _until(lambda: _saved(rig, "s1"))
    files = sorted(p.name for p in rig.snaps.iterdir())
    assert files == sorted(
        [f"s1.{m}.{ext}" for m in ("mimi", "other_mimi", "lm_gen") for ext in ("json", "safetensors")]
        + ["s1.manifest.json", "s1.extra.safetensors"]
    )

    second = await _connect(rig, session_id="s1", resume="restore")
    await second.read_until(lambda: second.handshake and second.events)
    assert second.events[0]["tier"] == "disk"
    assert rig.bundle.frames_seen() == _saved(rig, "s1")[0]["frames_seen"]
    await second.ws.close()


async def test_prompt_over_cap_errors(tmp_path: Path):
    # 2 s voice = 25 frames, + 6 text tokens + 11 = 42 > 30: the model's pin() raises.
    async for small in _rig(tmp_path, max_pinned_frames=30, pin_in_model=True):
        conn = await _connect(small, session_id="s1")
        await conn.read_until(lambda: conn.closed)
        assert conn.events == [{"type": "error", "code": "prompt_too_long"}]
        assert not _saved(small, "s1")


async def test_fp8_snapshot_option(rig: Rig):
    first = await _session(rig, 15, session_id="s1", tier="cpu", precision="fp8")
    await first.ws.close()
    await _until(lambda: _saved(rig, "s1"))
    saved = _saved(rig, "s1")[0]
    assert saved["fp8"] is True

    second = await _connect(rig, session_id="s1", resume="restore")
    await second.read_until(lambda: second.handshake and second.events)
    assert second.events[0]["fp8"] is True
    assert second.events[0]["snapshot_bytes"] == saved["snapshot_bytes"]
    await second.ws.close()


async def _save_on_disk(tmp_path: Path, frames: int = 15) -> dict:
    """A first server process saves session s1 on disk, then goes away."""
    async for first in _rig(tmp_path):
        conn = await _session(first, frames, session_id="s1", tier="disk")
        await conn.ws.close()
        await _until(lambda: _saved(first, "s1"))
        return _saved(first, "s1")[0]
    raise AssertionError("unreachable")


async def test_restore_in_new_process_from_disk(tmp_path: Path):
    saved = await _save_on_disk(tmp_path)
    async for second in _rig(tmp_path):  # new store and new model state, same snapshot dir
        assert len(second.server.store) == 0
        conn = await _connect(second, session_id="s1", resume="restore")
        await conn.read_until(lambda: conn.handshake and conn.events)
        event = conn.events[0]
        assert event["type"] == "restored" and event["source"] == "disk-cold"
        assert event["frames_seen"] == saved["frames_seen"]
        assert second.bundle.frames_seen() == saved["frames_seen"]
        await conn.ws.close()


async def test_restore_in_new_process_prompt_mismatch(tmp_path: Path):
    await _save_on_disk(tmp_path)
    async for second in _rig(tmp_path):
        conn = await _connect(second, session_id="s1", resume="restore", text_prompt="Other role.")
        await conn.read_until(lambda: conn.closed)
        assert conn.events == [{"type": "error", "code": "prompt_mismatch"}]


async def test_restore_in_new_process_expired(tmp_path: Path):
    await _save_on_disk(tmp_path)
    async for second in _rig(tmp_path, store=SessionStore(ttl_s=0.0)):
        conn = await _connect(second, session_id="s1", resume="restore")
        await conn.read_until(lambda: conn.closed)
        assert conn.events == [{"type": "error", "code": "session_not_found"}]


async def test_in_memory_restore_reports_source(rig: Rig):
    first = await _session(rig, 15, session_id="s1", tier="cpu")
    await first.ws.close()
    await _until(lambda: _saved(rig, "s1"))
    second = await _connect(rig, session_id="s1", resume="restore")
    await second.read_until(lambda: second.handshake and second.events)
    assert second.events[0]["source"] == "memory"
    await second.ws.close()


async def test_restored_event_reports_lock_wait(rig: Rig, monkeypatch):
    """A slow save of the first session holds the lock; the reconnect waits for it, and
    that wait is reported apart from the restore itself."""
    import duplexresume.server as server_module

    real_capture = server_module.capture

    def slow_capture(*args, **kwargs):
        import time as _time
        _time.sleep(0.3)
        return real_capture(*args, **kwargs)

    monkeypatch.setattr(server_module, "capture", slow_capture)
    first = await _session(rig, 15, session_id="s1", tier="cpu")
    await first.ws.close()
    second = await _connect(rig, session_id="s1", resume="restore")
    await second.read_until(lambda: second.handshake and second.events)
    assert second.events[0]["lock_wait_ms"] >= 200
    await second.ws.close()


async def test_failed_save_drops_the_session(rig: Rig, monkeypatch):
    """A save that fails (disk full) must not leave the earlier snapshot in the store,
    whose files may now be half rewritten: the session is gone, and the log says why."""
    import duplexresume.server as server_module

    first = await _session(rig, 15, session_id="s1", tier="disk")
    await first.ws.close()
    await _until(lambda: _saved(rig, "s1"))

    def broken_capture(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(server_module, "capture", broken_capture)
    again = await _connect(rig, session_id="s1", resume="restore")
    await again.read_until(lambda: again.handshake)
    await again.ws.close()
    await _until(lambda: any(m.get("type") == "save_failed" for m in rig.metrics()))
    assert rig.server.store.get("s1") is None
    third = await _connect(rig, session_id="s1", resume="restore")
    await third.read_until(lambda: third.closed)
    assert third.events == [{"type": "error", "code": "session_not_found"}]
