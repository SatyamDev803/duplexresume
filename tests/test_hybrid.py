"""resume=hybrid on the server, the hybrid-gpu client mode and the runner, on the CPU fakes.

The fake LMGen runs with pin_kv=True here: its memory is moshi's own PinnedRingKVCache,
pinned after the system prompt, so the server's splice runs on the real cache class.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
import torch
import yaml
from aiohttp.test_utils import TestServer
from moshi.modules.transformer import PinnedRingKVCache

from fakes import make_fake_bundle, make_test_script
from test_server import PROMPT, Rig, _connect, _rig, _saved, _session, _until
from duplexresume.bundle import ModelBundle
from duplexresume.client import DisconnectPlan, RunRecord, run_session, snapshot_params
from duplexresume.experiment import load_config, run_matrix, summarize
from duplexresume.hybrid import pinned_caches
from duplexresume.prompt import wrap_with_system_tags
from duplexresume.script import save_script
from duplexresume.server import SessionServer
from duplexresume.session_store import SessionStore

CAPACITY = 96  # the fake prompt takes 42 frames, so 60 frames of audio wrap the ring
PIN = 64
HYBRID_PROMPT = PROMPT + "\nWhat the candidate told you: name: Arjun. notice period: 45 days."
PINNED = {"capacity": CAPACITY, "pin_kv": True}


async def _pinned_rig(tmp_path: Path, max_pinned_frames: int = PIN, **kwargs) -> AsyncIterator[Rig]:
    async for r in _rig(tmp_path, max_pinned_frames=max_pinned_frames, pin_in_model=True, **PINNED, **kwargs):
        yield r


@pytest.fixture
async def pinned(tmp_path: Path) -> AsyncIterator[Rig]:
    async for r in _pinned_rig(tmp_path):
        yield r


def _cache(bundle: ModelBundle) -> PinnedRingKVCache:
    (cache,) = pinned_caches(bundle.lm_gen)
    return cache


async def _prompt_values(text: str) -> torch.Tensor:
    """The pinned values a fresh session with `text` holds (same voice as _connect)."""
    bundle = make_fake_bundle(max_pinned_frames=PIN, **PINNED)
    bundle.lm_gen.load_voice_prompt_embeddings("NATF0.pt")
    bundle.lm_gen.text_prompt_tokens = bundle.tokenizer.encode(wrap_with_system_tags(text))
    await bundle.lm_gen.step_system_prompts_async(bundle.mimi)
    cache = _cache(bundle)
    return cache.cache[1, :, :, : int(cache.pinned_n)].clone()


async def _saved_session(rig: Rig, frames: int, **params) -> dict:
    first = await _session(rig, frames, session_id="s1", **params)
    await first.ws.close()
    await _until(lambda: _saved(rig, "s1"))
    return _saved(rig, "s1")[0]


async def _hybrid(rig: Rig, text_prompt: str = HYBRID_PROMPT, **params):
    conn = await _connect(rig, session_id="s1", resume="hybrid", text_prompt=text_prompt, **params)
    await conn.read_until(lambda: conn.closed or (conn.handshake and conn.events))
    return conn


# --- server ---------------------------------------------------------------------------


async def test_hybrid_needs_session_id(pinned: Rig):
    conn = await _connect(pinned, resume="hybrid")
    await conn.read_until(lambda: conn.closed)
    assert conn.events == [{"type": "error", "code": "invalid_request"}]


async def test_hybrid_pins_new_prompt_after_wrap(pinned: Rig):
    saved = await _saved_session(pinned, 60)
    end = saved["frames_seen"]
    assert end > CAPACITY  # facts can have left the window
    cache = _cache(pinned.bundle)
    old_n = int(cache.pinned_n)
    before = cache.cache.clone()
    address = cache.cache.data_ptr()

    conn = await _hybrid(pinned)
    event = conn.events[0]
    new_n = pinned.bundle.lm_gen.prompt_frames()  # the hybrid prompt, counted as pinned
    assert event["type"] == "restored" and event["hybrid_applied"] is True
    assert (event["pinned_frames_before"], event["pinned_frames_after"]) == (old_n, new_n)
    assert new_n > old_n and event["ring_dropped"] == new_n - old_n
    assert event["hybrid_ms"] > 0 and event["restore_ms"] >= 0
    assert event["frames_seen"] == end == pinned.bundle.frames_seen()

    assert cache.cache.data_ptr() == address
    assert int(cache.pinned_n) == new_n and int(cache.end_offset) == end
    assert torch.equal(cache.cache[1, :, :, :new_n], await _prompt_values(HYBRID_PROMPT))
    for p in range(end - (CAPACITY - new_n), end):  # the most recent entries, moved
        old_slot = old_n + (p - old_n) % (CAPACITY - old_n)
        new_slot = new_n + (p - new_n) % (CAPACITY - new_n)
        assert torch.equal(cache.cache[:, :, :, new_slot], before[:, :, :, old_slot])

    await conn.send_frames(10, start=60)
    await _until(lambda: pinned.bundle.frames_seen() >= end + 7)
    await conn.ws.close()
    await _until(lambda: len(_saved(pinned, "s1")) == 2)
    ends = [m for m in pinned.metrics() if m["type"] == "session_end"]
    assert ends[-1]["resume"] == "hybrid" and ends[-1]["hybrid"]["hybrid_applied"] is True

    # The saved hybrid session restores under its new prompt, with the new prefix pinned.
    again = await _connect(pinned, session_id="s1", resume="restore", text_prompt=HYBRID_PROMPT)
    await again.read_until(lambda: again.handshake and again.events)
    assert "hybrid_applied" not in again.events[0]
    assert int(cache.pinned_n) == new_n
    await again.ws.close()


async def test_hybrid_before_wrap_is_a_plain_restore(pinned: Rig):
    saved = await _saved_session(pinned, 10)
    assert saved["frames_seen"] < CAPACITY
    cache = _cache(pinned.bundle)
    old_n = int(cache.pinned_n)
    before = cache.cache.clone()

    conn = await _hybrid(pinned)
    event = conn.events[0]
    assert event["hybrid_applied"] is False
    assert (event["pinned_frames_before"], event["pinned_frames_after"]) == (old_n, old_n)
    assert event["ring_dropped"] == 0 and event["hybrid_ms"] == 0
    assert pinned.bundle.frames_seen() == saved["frames_seen"]
    assert int(cache.pinned_n) == old_n and torch.equal(cache.cache, before)
    await conn.ws.close()


async def test_hybrid_without_pinned_cache_is_a_plain_restore(tmp_path: Path):
    async for plain in _rig(tmp_path):  # the default fake: an unpinned ring
        saved = await _saved_session(plain, 25)
        conn = await _hybrid(plain)
        assert conn.events[0]["hybrid_applied"] is False
        assert plain.bundle.frames_seen() == saved["frames_seen"]
        await conn.ws.close()


async def test_hybrid_other_voice_is_a_mismatch(pinned: Rig):
    await _saved_session(pinned, 60)
    frames = pinned.bundle.frames_seen()
    conn = await _hybrid(pinned, voice_prompt="NATF1.pt")
    assert conn.events == [{"type": "error", "code": "prompt_mismatch"}]
    assert not conn.handshake and pinned.bundle.frames_seen() == frames


async def test_hybrid_snapshot_without_voice_check_is_a_mismatch(pinned: Rig):
    await _saved_session(pinned, 60)
    entry = pinned.server.store.get("s1")
    assert entry is not None
    del entry.snapshot.info["voice_fingerprint"]  # as saved before the hybrid existed
    conn = await _hybrid(pinned)
    assert conn.events == [{"type": "error", "code": "prompt_mismatch"}]


async def test_hybrid_other_cap_in_new_process_is_a_mismatch(tmp_path: Path):
    async for first in _pinned_rig(tmp_path):
        await _saved_session(first, 60, tier="disk")
    async for second in _pinned_rig(tmp_path, max_pinned_frames=PIN - 4):
        conn = await _hybrid(second)
        assert conn.events == [{"type": "error", "code": "prompt_mismatch"}]


async def test_hybrid_in_new_process_from_disk(tmp_path: Path):
    async for first in _pinned_rig(tmp_path):
        saved = await _saved_session(first, 60, tier="disk")
    async for second in _pinned_rig(tmp_path):
        conn = await _hybrid(second)
        event = conn.events[0]
        assert event["source"] == "disk-cold" and event["hybrid_applied"] is True
        assert second.bundle.frames_seen() == saved["frames_seen"]
        await conn.ws.close()


async def test_hybrid_prompt_over_cap_keeps_the_session(pinned: Rig):
    await _saved_session(pinned, 60)
    conn = await _hybrid(pinned, text_prompt=HYBRID_PROMPT + " filler" * 20)
    assert conn.events == [{"type": "error", "code": "prompt_too_long"}]
    assert pinned.server.store.get("s1") is not None
    again = await _connect(pinned, session_id="s1", resume="restore")
    await again.read_until(lambda: again.handshake and again.events)
    assert again.events[0]["type"] == "restored"
    await again.ws.close()


# --- client ---------------------------------------------------------------------------


async def _server(tmp_path: Path) -> AsyncIterator[tuple[str, SessionServer]]:
    bundle = make_fake_bundle(max_pinned_frames=PIN, **PINNED)
    server = SessionServer(
        bundle, SessionStore(), tmp_path / "snaps", max_pinned_frames=PIN,
        metrics_log=tmp_path / "metrics.jsonl",
    )
    test_server = TestServer(server.make_app())
    await test_server.start_server()
    try:
        yield str(test_server.make_url("/api/chat")), server
    finally:
        await test_server.close()


def test_hybrid_mode_is_gpu_tier():
    assert snapshot_params("hybrid-gpu") == {"tier": "gpu", "precision": "bf16"}


@pytest.mark.parametrize(("at_s", "applied"), [(6.0, True), (0.5, False)])
async def test_client_hybrid_run(tmp_path: Path, at_s: float, applied: bool):
    script = make_test_script(tmp_path)
    async for url, server in _server(tmp_path):
        plan = DisconnectPlan(at_s=at_s, gap_s=0.2, mode="hybrid-gpu")
        record = await run_session(url, script, plan, seed=1, out_dir=tmp_path / "run", pace=0)
        assert record.errors == []
        assert record.restore_ms is not None and record.snapshot_bytes is not None
        assert record.hybrid is not None and record.hybrid["hybrid_applied"] is applied
        assert record.text_before and record.text_after
        assert record.to_json()["hybrid"] == record.hybrid

        tokens = server.bundle.lm_gen.text_prompt_tokens
        tok = server.bundle.tokenizer
        if applied:  # the hybrid prompt was run: role and facts, nothing else
            for word in ("interview", "candidate", "Arjun."):
                assert tok.encode(word)[0] in tokens
            for word in ("greet", "Questions"):
                assert tok.encode(word)[0] not in tokens


def test_other_modes_records_have_no_hybrid_key(tmp_path: Path):
    record = RunRecord(
        run_id="r", seed=1, mode="restore-gpu", at_s=6.0, boundary_s=6.0, reconnect_ms=1.0,
        first_audio_ms=None, restore_ms=1.0, snapshot_bytes=1, text_before=[], text_after=[],
        errors=[], model_wav=tmp_path / "m.wav",
    )
    assert "hybrid" not in record.to_json()


# --- runner ---------------------------------------------------------------------------


async def test_run_matrix_hybrid_end_to_end(tmp_path: Path):
    save_script(make_test_script(tmp_path), tmp_path / "script.timed.yaml")
    config = {
        "name": "h", "script": "script.timed.yaml", "max_pinned_frames": PIN, "seeds": [1],
        "disconnect_at_s": [6.0], "gap_s": 0.2, "modes": ["hybrid-gpu"], "probe": True,
    }
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(config))
    cfg = load_config(tmp_path / "config.yaml")
    async for url, _ in _server(tmp_path):
        out = await run_matrix(cfg, url, tmp_path / "results", pace=0)

    (line,) = [json.loads(x) for x in (out / "runs.jsonl").read_text().splitlines()]
    assert line["run_id"] == "hybrid-gpu-006-s1" and line["errors"] == []
    assert line["hybrid"]["hybrid_applied"] is True
    assert set(line["scores"]) == {"recall", "recall_rate", "repeated", "repeat_count", "regreeted"}
    rows = [r for r in summarize(out).splitlines() if r.startswith("| hybrid-gpu ")]
    assert len(rows) == 1
