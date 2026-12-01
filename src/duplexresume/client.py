"""Scripted client: plays the interview in real time, drops the connection at a turn
boundary, and reconnects with one recovery mode.

Times in the record are script time (seconds of user audio sent so far). The model's
clock is paused during the gap: no audio is sent, so the model takes no steps.
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from collections.abc import Awaitable, Callable
from typing import Any, Literal

import aiohttp
import numpy as np
import sphn

from duplexresume.prompt import build_hybrid_prompt, build_resume_prompt, extract_questions
from duplexresume.script import Script, facts_summary, turn_at
from duplexresume.wav import read_wav, write_wav

Mode = Literal[
    "none", "fresh", "text", "restore-gpu", "restore-cpu", "restore-disk", "restore-cpu-fp8",
    "restore-disk-newproc", "hybrid-gpu", "restore-disk-remote",
]
MODES: tuple[Mode, ...] = (
    "none", "fresh", "text", "restore-gpu", "restore-cpu", "restore-disk", "restore-cpu-fp8",
    "restore-disk-newproc", "hybrid-gpu", "restore-disk-remote",
)
NEWPROC = "restore-disk-newproc"
REMOTE = "restore-disk-remote"
# Modes whose first connection is saved under the run's session ID and resumed from it.
SAVED_PREFIXES = ("restore-", "hybrid-")
# What the server adds to the `restored` event for resume=hybrid (server.HYBRID_FIELDS).
HYBRID_FIELDS = ("hybrid_applied", "pinned_frames_before", "pinned_frames_after", "ring_dropped", "hybrid_ms")
# Errors that mean the server is down or stuck, not a result of the run (server error
# events such as prompt_too_long are results). The runner must not record these as done.
INFRA_ERRORS = ("connect_failed", "handshake_timeout", "closed", "server_closed")


def is_infra_error(error: str) -> bool:
    return error.split(":", 1)[0] in INFRA_ERRORS  # the server process is restarted during the gap
# restart(session_id): returns once the old server process has finished saving session_id
# and a new process accepts connections. Killing it earlier would lose or tear the save.
Restart = Callable[[str], Awaitable[None]]
# relocate(session_id): returns the URL of a server on another machine once that server can
# restore session_id from the snapshot this server saved to storage both of them share.
Relocate = Callable[[str], Awaitable[str]]
SAMPLE_RATE = 24000
FRAME = 1920  # 80 ms at 24 kHz
FRAME_S = FRAME / SAMPLE_RATE
DRAIN_IDLE_S = 0.25  # before a disconnect: wait until the server has been quiet this long
DRAIN_MAX_S = 5.0
HANDSHAKE_TIMEOUT_S = 300.0  # covers waiting on the server lock and the prompt prefill


@dataclass
class DisconnectPlan:
    at_s: float
    gap_s: float
    mode: Mode
    probe: bool = False  # age sweep: play the probe clip after the boundary, then stop


@dataclass
class RunRecord:
    run_id: str
    seed: int
    mode: str
    at_s: float
    boundary_s: float | None  # script time of the actual disconnect
    reconnect_ms: float | None
    first_audio_ms: float | None
    restore_ms: float | None
    snapshot_bytes: int | None
    text_before: list[tuple[float, str]]
    text_after: list[tuple[float, str]]
    errors: list[str]
    model_wav: Path
    probe: bool = False
    restart_ms: float | None = None  # restore-disk-newproc: server restart during the gap
    restore_source: str | None = None  # "memory" or "disk-cold", from the server
    lock_wait_ms: float | None = None  # reconnect time spent waiting for the previous save
    # hybrid-* only: the server's hybrid fields (hybrid_applied, pinned_frames_before, ...).
    hybrid: dict[str, Any] | None = None
    # restore-disk-remote only: from the start of the relocate hook until the other server
    # is ready to restore the session (wait for the save, share it, make it visible there).
    relocate_ms: float | None = None

    def to_json(self) -> dict[str, Any]:
        data = asdict(self)
        data["model_wav"] = str(self.model_wav)
        for key in ("hybrid", "relocate_ms"):  # the other modes' records keep their exact shape
            if data[key] is None:
                del data[key]
        return data


def snapshot_params(mode: str) -> dict[str, str]:
    """Server query parameters for a restore-* or hybrid-* mode: "restore-cpu-fp8" -> tier
    cpu, fp8; "hybrid-gpu" -> tier gpu, bf16; "restore-disk-remote" -> tier disk, bf16."""
    parts = mode.split("-")
    if parts[0] not in ("restore", "hybrid") or len(parts) not in (2, 3):
        raise ValueError(f"not a restore or hybrid mode: {mode!r}")
    precision = parts[2] if len(parts) == 3 and parts[2] not in ("newproc", "remote") else "bf16"
    return {"tier": parts[1], "precision": precision}


def run_id(mode: str, at_s: float, seed: int) -> str:
    """Stable run name, also used as the session ID (it is a valid one)."""
    return f"{mode}-{int(round(at_s)):03d}-s{seed}"


@dataclass
class _Conn:
    ws: aiohttp.ClientWebSocketResponse
    clock: Any  # () -> script time in seconds
    writer: sphn.OpusStreamWriter = field(default_factory=lambda: sphn.OpusStreamWriter(SAMPLE_RATE))
    reader: sphn.OpusStreamReader = field(default_factory=lambda: sphn.OpusStreamReader(SAMPLE_RATE))
    handshake_at: float | None = None
    first_audio_at: float | None = None
    last_message_at: float = field(default_factory=time.perf_counter)
    events: list[dict[str, Any]] = field(default_factory=list)
    text: list[tuple[float, str]] = field(default_factory=list)
    pcm: list[np.ndarray] = field(default_factory=list)
    closed: bool = False

    async def receive(self) -> None:
        try:
            async for msg in self.ws:
                if msg.type != aiohttp.WSMsgType.BINARY or not msg.data:
                    continue
                now = time.perf_counter()
                self.last_message_at = now
                kind, payload = msg.data[0], msg.data[1:]
                if kind == 0:
                    self.handshake_at = now
                elif kind == 1:
                    if self.first_audio_at is None:
                        self.first_audio_at = now
                    self.reader.append_bytes(payload)
                    pcm = self.reader.read_pcm()
                    if pcm.shape[-1]:
                        self.pcm.append(pcm)
                elif kind == 2:
                    self.text.append((self.clock(), payload.decode("utf-8")))
                elif kind == 3:
                    self.events.append(json.loads(payload.decode("utf-8")))
        finally:
            self.closed = True

    def error(self) -> str | None:
        return next((e["code"] for e in self.events if e.get("type") == "error"), None)

    async def send_frame(self, frame: np.ndarray) -> None:
        self.writer.append_pcm(frame.astype(np.float32))
        data = self.writer.read_bytes()
        if len(data) > 0 and not self.ws.closed:
            await self.ws.send_bytes(b"\x01" + data)

    async def drain(self) -> None:
        """Let the server answer the last frames before we hang up."""
        start = time.perf_counter()
        while not self.closed and time.perf_counter() - start < DRAIN_MAX_S:
            if time.perf_counter() - self.last_message_at >= DRAIN_IDLE_S:
                return
            await asyncio.sleep(0.01)


async def run_session(
    base_url: str,
    script: Script,
    plan: DisconnectPlan,
    seed: int,
    out_dir: Path,
    pace: float = 1.0,
    restart: Restart | None = None,
    relocate: Relocate | None = None,
) -> RunRecord:
    """Play `script`, disconnecting per `plan`. pace 1 = real time; 0 = as fast as possible
    (tests). The server decides whether a prompt fits the pinned cap (prompt_too_long).
    restore-disk-newproc needs `restart`; restore-disk-remote needs `relocate`, and its
    reconnect goes to the URL that returns (the next run starts on `base_url` again)."""
    if script.audio_path is None:
        raise ValueError("the script has no rendered audio; run the TTS step first")
    if plan.mode not in MODES:
        raise ValueError(f"unknown mode: {plan.mode!r}")
    if plan.mode == NEWPROC and restart is None:
        raise ValueError(f"{NEWPROC} needs a restart hook that restarts the server")
    if plan.mode == REMOTE and relocate is None:
        raise ValueError(f"{REMOTE} needs a relocate hook that returns another server's URL")
    audio, sample_rate = read_wav(script.audio_path)
    if sample_rate != SAMPLE_RATE:
        raise ValueError(f"script audio is {sample_rate} Hz; expected {SAMPLE_RATE}")
    n_frames = audio.size // FRAME
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rid = run_id(plan.mode, plan.at_s, seed)
    # The boundary is computed for every mode: `none` keeps streaming through it, but its
    # recall is scored in the same window as the modes that disconnect there.
    turn = turn_at(script, plan.at_s)
    boundary_s = script.turns[turn + 1].start_s
    assert boundary_s is not None
    boundary = min(n_frames, round(boundary_s / FRAME_S))
    k = None if plan.mode == "none" else turn
    head = audio[: boundary * FRAME]
    if plan.probe:
        if script.probe_audio_path is None:
            raise ValueError("a probe run needs the rendered probe clip (probe_audio_path)")
        tail, probe_rate = read_wav(script.probe_audio_path)
        if probe_rate != SAMPLE_RATE:
            raise ValueError(f"probe audio is {probe_rate} Hz; expected {SAMPLE_RATE}")
    else:
        tail = audio[boundary * FRAME :]

    sent = 0

    def clock() -> float:
        return sent * FRAME_S

    base = {"text_prompt": script.role_prompt, "voice_prompt": script.voice_prompt, "seed": str(seed)}
    first_params = dict(base)
    if plan.mode.startswith(SAVED_PREFIXES):
        first_params.update(session_id=rid, **snapshot_params(plan.mode))

    errors: list[str] = []
    conns: list[_Conn] = []
    record_fields: dict[str, Any] = {
        "reconnect_ms": None, "first_audio_ms": None, "restore_ms": None, "snapshot_bytes": None,
        "restart_ms": None, "restore_source": None, "lock_wait_ms": None, "hybrid": None,
        "relocate_ms": None,
    }

    async with aiohttp.ClientSession() as http:

        async def connect(
            params: dict[str, str], url: str = base_url
        ) -> tuple[_Conn | None, asyncio.Task[None] | None, float]:
            start = time.perf_counter()
            try:
                ws = await http.ws_connect(url, params=params, max_msg_size=0)
            except aiohttp.ClientError as error:
                errors.append(f"connect_failed: {error}")
                return None, None, start
            conn = _Conn(ws, clock)
            task = asyncio.create_task(conn.receive())
            deadline = start + HANDSHAKE_TIMEOUT_S
            while conn.handshake_at is None and not conn.closed and time.perf_counter() < deadline:
                await asyncio.sleep(0.002)
            if conn.handshake_at is None:
                await asyncio.sleep(0.05)  # let a trailing error event arrive
                errors.append(conn.error() or ("handshake_timeout" if not conn.closed else "closed"))
                await ws.close()
                await task
                return None, None, start
            conns.append(conn)
            return conn, task, start

        async def stream(conn: _Conn, pcm: np.ndarray, base_frame: int, drain: bool = True) -> None:
            """Send `pcm` in 80 ms frames; script time continues from `base_frame`."""
            nonlocal sent
            t0 = time.perf_counter()
            for j in range(pcm.size // FRAME):
                if conn.closed:
                    errors.append(conn.error() or "server_closed")
                    return
                await conn.send_frame(pcm[j * FRAME : (j + 1) * FRAME])
                sent = base_frame + j + 1
                if pace > 0:
                    target = t0 + (j + 1) * FRAME_S * pace
                    await asyncio.sleep(max(0.0, target - time.perf_counter()))
                else:
                    await asyncio.sleep(0)
            if drain:
                await conn.drain()

        async def hang_up(conn: _Conn, task: asyncio.Task[None]) -> None:
            await conn.ws.close()
            await task

        conn, task, _ = await connect(first_params)
        if conn is not None and task is not None:
            await stream(conn, head, 0, drain=k is not None)
            if k is None:  # `none`: no disconnect, same connection carries on
                await stream(conn, tail, boundary)
            await hang_up(conn, task)
            if k is not None and not errors:
                gap_start = time.perf_counter()
                reconnect_url = base_url
                if plan.mode == NEWPROC:
                    assert restart is not None
                    await restart(rid)
                    record_fields["restart_ms"] = (time.perf_counter() - gap_start) * 1000
                elif plan.mode == REMOTE:
                    assert relocate is not None
                    reconnect_url = await relocate(rid)
                    record_fields["relocate_ms"] = (time.perf_counter() - gap_start) * 1000
                # The gap is at least gap_s; a restart or relocation that takes longer makes it longer.
                await asyncio.sleep(max(0.0, plan.gap_s * pace - (time.perf_counter() - gap_start)))
                params = _reconnect_params(plan.mode, base, rid, script, k, conn)
                again, again_task, started = await connect(params, reconnect_url)
                if again is not None and again_task is not None:
                    assert again.handshake_at is not None
                    record_fields["reconnect_ms"] = (again.handshake_at - started) * 1000
                    restored = next((e for e in again.events if e.get("type") == "restored"), None)
                    if restored is None and plan.mode.startswith(SAVED_PREFIXES):
                        await asyncio.sleep(0.05)
                        restored = next((e for e in again.events if e.get("type") == "restored"), None)
                    if restored is not None:
                        record_fields["restore_ms"] = restored["restore_ms"]
                        record_fields["snapshot_bytes"] = restored["snapshot_bytes"]
                        record_fields["restore_source"] = restored.get("source")
                        record_fields["lock_wait_ms"] = restored.get("lock_wait_ms")
                        if "hybrid_applied" in restored:
                            record_fields["hybrid"] = {k: restored[k] for k in HYBRID_FIELDS}
                    await stream(again, tail, boundary)
                    if again.first_audio_at is not None:
                        record_fields["first_audio_ms"] = (again.first_audio_at - again.handshake_at) * 1000
                    await hang_up(again, again_task)

    model_wav = out_dir / "model.wav"
    pcm = [chunk for c in conns for chunk in c.pcm]
    write_wav(model_wav, np.concatenate(pcm) if pcm else np.zeros(0, np.float32), SAMPLE_RATE)
    record = RunRecord(
        run_id=rid,
        seed=seed,
        mode=plan.mode,
        at_s=plan.at_s,
        boundary_s=boundary_s,
        text_before=conns[0].text if conns else [],
        text_after=conns[1].text if len(conns) > 1 else [],
        errors=errors,
        model_wav=model_wav,
        probe=plan.probe,
        **record_fields,
    )
    (out_dir / "record.json").write_text(json.dumps(record.to_json(), indent=1), encoding="utf-8")
    return record


def _reconnect_params(
    mode: Mode, base: dict[str, str], rid: str, script: Script, k: int, before: _Conn
) -> dict[str, str]:
    if mode == "fresh":
        return dict(base)
    if mode == "text":
        spoken = "".join(piece for _, piece in before.text)
        prompt = build_resume_prompt(script.role_prompt, extract_questions(spoken), facts_summary(script, k))
        return {**base, "text_prompt": prompt}
    if mode.startswith("hybrid-"):
        prompt = build_hybrid_prompt(script.role_prompt, facts_summary(script, k))
        return {**base, "text_prompt": prompt, "session_id": rid, "resume": "hybrid", **snapshot_params(mode)}
    return {**base, "session_id": rid, "resume": "restore", **snapshot_params(mode)}
