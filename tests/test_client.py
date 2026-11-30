"""Scripted client against the real session server running on the fakes (pace 0)."""

from __future__ import annotations

import asyncio
import json

from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path

import pytest
from aiohttp.test_utils import TestServer

from fakes import make_fake_bundle, make_test_script
from duplexresume.bundle import ModelBundle
from duplexresume.client import DisconnectPlan, run_id, run_session, snapshot_params
from duplexresume.script import Script
from duplexresume.server import SessionServer
from duplexresume.session_store import SessionStore
from duplexresume.wav import read_wav

SR = 24000


def _script(tmp_path: Path) -> Script:
    return make_test_script(tmp_path)


@dataclass
class Live:
    url: str
    bundle: ModelBundle
    server: SessionServer


async def _live(tmp_path: Path, **lm_kwargs) -> AsyncIterator[Live]:
    pin = lm_kwargs.pop("cap", None)
    bundle = make_fake_bundle(**({"max_pinned_frames": pin} if pin else {}), **lm_kwargs)
    server = SessionServer(
        bundle, SessionStore(), tmp_path / "snaps", max_pinned_frames=pin or 512,
        metrics_log=tmp_path / "metrics.jsonl",
    )
    test_server = TestServer(server.make_app())
    await test_server.start_server()
    try:
        yield Live(str(test_server.make_url("/api/chat")), bundle, server)
    finally:
        await test_server.close()


@pytest.fixture
async def live(tmp_path: Path) -> AsyncIterator[Live]:
    async for item in _live(tmp_path):
        yield item


async def test_client_restore_run_against_fake_server(live: Live, tmp_path: Path):
    script = _script(tmp_path)
    plan = DisconnectPlan(at_s=6.0, gap_s=0.5, mode="restore-gpu")
    record = await run_session(live.url, script, plan, seed=1, out_dir=tmp_path / "run", pace=0)
    assert record.lock_wait_ms is not None and record.lock_wait_ms >= 0

    assert record.errors == []
    assert record.run_id == run_id("restore-gpu", 6.0, 1)
    assert record.restore_ms is not None and record.restore_ms >= 0
    assert record.snapshot_bytes is not None and record.snapshot_bytes > 0
    assert record.reconnect_ms is not None and record.first_audio_ms is not None
    assert record.text_before and record.text_after
    assert all(t <= 6.0 for t, _ in record.text_before)  # script time stops at the boundary
    assert all(t >= 6.0 for t, _ in record.text_after)
    pcm, sample_rate = read_wav(record.model_wav)
    assert sample_rate == SR and pcm.size > SR  # model audio from both connections


async def test_client_fresh_mode_starts_over(live: Live, tmp_path: Path):
    script = _script(tmp_path)
    plan = DisconnectPlan(at_s=6.0, gap_s=0.5, mode="fresh")
    record = await run_session(live.url, script, plan, seed=1, out_dir=tmp_path / "run", pace=0)
    assert record.errors == []
    assert record.restore_ms is None and record.snapshot_bytes is None
    assert record.reconnect_ms is not None
    assert len(live.server.store) == 0  # no session id, so nothing was saved


async def test_client_text_mode_sends_resume_prompt(live: Live, tmp_path: Path):
    script = _script(tmp_path)
    plan = DisconnectPlan(at_s=6.0, gap_s=0.5, mode="text")
    record = await run_session(live.url, script, plan, seed=1, out_dir=tmp_path / "run", pace=0)
    assert record.errors == []
    tokens = live.bundle.lm_gen.text_prompt_tokens
    tok = live.bundle.tokenizer
    for word in ("candidate", "greet", "Arjun."):  # pieces of the resume prompt
        assert tok.encode(word)[0] in tokens


async def test_client_text_mode_too_long_reports_error(tmp_path: Path):
    async for small in _live(tmp_path, cap=50):  # the role prompt fits, the resume prompt not
        script = _script(tmp_path)
        plan = DisconnectPlan(at_s=6.0, gap_s=0.5, mode="text")
        record = await run_session(small.url, script, plan, seed=1, out_dir=tmp_path / "run", pace=0)
        assert record.errors == ["prompt_too_long"]
        assert record.text_before and not record.text_after


async def test_client_none_mode_no_reconnect(live: Live, tmp_path: Path):
    script = _script(tmp_path)
    plan = DisconnectPlan(at_s=6.0, gap_s=0.5, mode="none")
    record = await run_session(live.url, script, plan, seed=1, out_dir=tmp_path / "run", pace=0)
    assert record.errors == []
    assert record.reconnect_ms is None and record.restore_ms is None
    assert record.text_after == []
    assert max(t for t, _ in record.text_before) > 6.0  # the whole script on one connection
    assert record.boundary_s == 6.0  # where the disconnect would have been, for scoring


async def test_client_restore_disk_saves_to_disk_tier(live: Live, tmp_path: Path):
    script = _script(tmp_path)
    plan = DisconnectPlan(at_s=4.0, gap_s=0.2, mode="restore-disk")
    record = await run_session(live.url, script, plan, seed=2, out_dir=tmp_path / "run", pace=0)
    assert record.errors == []
    assert any(p.suffix == ".safetensors" for p in (tmp_path / "snaps").iterdir())


async def test_client_restore_cpu_fp8_mode(live: Live, tmp_path: Path):
    script = _script(tmp_path)
    plan = DisconnectPlan(at_s=6.0, gap_s=0.2, mode="restore-cpu-fp8")
    record = await run_session(live.url, script, plan, seed=1, out_dir=tmp_path / "run", pace=0)
    assert record.errors == []
    assert record.restore_ms is not None and record.snapshot_bytes is not None
    saved = [json.loads(x) for x in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert any(m["type"] == "saved" and m["fp8"] and m["tier"] == "cpu" for m in saved)


@pytest.mark.parametrize("mode", ["restore-gpu", "text", "none"])
async def test_client_probe_run_ends_after_probe(live: Live, tmp_path: Path, mode: str):
    script = _script(tmp_path)  # boundary 6 s; probe clip 1 s speech + 1 s reply
    plan = DisconnectPlan(at_s=6.0, gap_s=0.2, mode=mode, probe=True)
    record = await run_session(live.url, script, plan, seed=1, out_dir=tmp_path / "run", pace=0)
    assert record.errors == []
    assert record.probe is True
    every = record.text_before + record.text_after
    assert max(t for t, _ in every) <= 8.0  # nothing after the probe window
    after = record.text_after if mode != "none" else [x for x in record.text_before if x[0] > 6.0]
    assert after and min(t for t, _ in after) >= 6.0


def test_newproc_mode_is_disk_tier():
    assert snapshot_params("restore-disk-newproc") == {"tier": "disk", "precision": "bf16"}


async def test_client_newproc_restart_between_connections(live: Live, tmp_path: Path):
    script = _script(tmp_path)
    calls = []

    async def restart(session_id: str) -> None:
        """Stands in for a new server process: wait for the old one's save, then an empty
        session store and fresh model state."""
        for _ in range(500):
            if live.server.store.get(session_id) is not None:
                break
            await asyncio.sleep(0.01)
        else:
            raise AssertionError("the session was never saved")
        calls.append(live.bundle.frames_seen())
        live.server.store = SessionStore()
        for module in live.bundle.modules().values():
            module.reset_streaming()

    plan = DisconnectPlan(at_s=6.0, gap_s=0.1, mode="restore-disk-newproc")
    record = await run_session(
        live.url, script, plan, seed=1, out_dir=tmp_path / "run", pace=0, restart=restart
    )
    assert record.errors == []
    assert len(calls) == 1 and calls[0] > 0  # restarted after the first session
    assert record.restart_ms is not None and record.restart_ms >= 0
    assert record.restore_source == "disk-cold"
    assert record.restore_ms is not None and record.text_after


async def test_client_newproc_needs_restart_hook(live: Live, tmp_path: Path):
    plan = DisconnectPlan(at_s=6.0, gap_s=0.1, mode="restore-disk-newproc")
    with pytest.raises(ValueError, match="restart"):
        await run_session(live.url, _script(tmp_path), plan, seed=1, out_dir=tmp_path / "r", pace=0)
