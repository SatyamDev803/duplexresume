"""PersonaPlex chat server that keeps a session across a disconnect.

Based on `handle_chat` in PersonaPlex's moshi/server.py at commit 16419a2: the same query
parameters, wire protocol, one-session-at-a-time lock and receive/model/send loops. Never
import moshi.server itself: it calls main() at import time.

Added on top:
- query parameters `session_id`, `resume` (fresh | restore | hybrid) and `tier` (gpu | cpu | disk);
- message kind 0x03: a UTF-8 JSON event (`restored`, or `error` followed by a close);
- on disconnect after the handshake, the session's state is captured to `tier` and kept
  in the session store; `resume=restore` loads it instead of running the system prompt;
- `resume=hybrid` restores it too and, once facts can have left the sliding window, pins
  the request's text prompt (role and facts) in place of the saved one (see hybrid.py);
- a JSONL metrics log: one `saved` line per save, one `session_end` line per session.
- `save_sessions=False` (CLI `--no-save`): a standby that restores sessions another
  server saved to a shared snapshot directory and never writes there itself.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import random
import re
import statistics
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import aiohttp
import numpy as np
import sphn
import torch
from aiohttp import web

from duplexresume.bundle import ModelBundle
from duplexresume.hybrid import copy_prefix, pinned_caches, ring_layout, splice_all, sync
from duplexresume.prompt import fingerprint, voice_fingerprint, wrap_with_system_tags
from duplexresume.session_store import SessionEntry, SessionStore, valid_session_id
from duplexresume.snapshot import TIERS, Tier, capture, load_snapshot, restore

log = logging.getLogger("duplexresume.server")

KIND_HANDSHAKE = b"\x00"
KIND_AUDIO = b"\x01"
KIND_TEXT = b"\x02"
KIND_EVENT = b"\x03"
FRAME_BUDGET_MS = 80.0
_VOICE_FILE = re.compile(r"[A-Za-z0-9_.-]{1,128}")
IsAlive = Callable[[], Awaitable[bool]]
# What a hybrid reconnect adds to the `restored` event (and to its session_end line).
HYBRID_FIELDS = ("hybrid_applied", "pinned_frames_before", "pinned_frames_after", "ring_dropped", "hybrid_ms")


class RequestError(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


@dataclass
class ChatRequest:
    text_prompt: str
    voice_prompt: str  # as sent by the client: the name used in the fingerprint
    voice_prompt_path: str  # what LMGen loads
    seed: int | None
    session_id: str | None
    resume: str  # "fresh" | "restore" | "hybrid"
    tier: Tier
    precision: str = "bf16"  # "bf16" (exact) | "fp8" (KV caches stored as float8, lossy)


@dataclass
class _Live:
    """Per-connection state shared by the three loops."""

    ws: web.WebSocketResponse
    reader: sphn.OpusStreamReader
    writer: sphn.OpusStreamWriter
    close: bool = False
    pending_pcm: np.ndarray | None = None
    step_ms: list[float] = field(default_factory=list)


def seed_all(seed: int) -> None:
    """Same as PersonaPlex's seed_all."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = False


class SessionServer:
    def __init__(
        self,
        bundle: ModelBundle,
        store: SessionStore,
        snapshot_dir: Path,
        max_pinned_frames: int,
        metrics_log: Path | None = None,
        voice_prompt_dir: Path | None = None,
        save_sessions: bool = True,
    ) -> None:
        self.bundle = bundle
        self.store = store
        self.snapshot_dir = Path(snapshot_dir)
        self.max_pinned_frames = max_pinned_frames
        self.metrics_log = metrics_log
        self.voice_prompt_dir = voice_prompt_dir
        # False for a standby server: it only reads snapshots (cold, from snapshot_dir) that
        # another server wrote, and leaves that directory as it found it.
        self.save_sessions = save_sessions
        self.lock = asyncio.Lock()
        self._sessions: set[asyncio.Task[None]] = set()

    def make_app(self) -> web.Application:
        app = web.Application()
        app.router.add_get("/api/chat", self.handle_chat)
        return app

    async def handle_chat(self, request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        try:
            chat = self.parse_request(request.query)
        except RequestError as error:
            await self._fail(ws, error.code)
            return ws
        # aiohttp cancels this handler when the client's connection drops, which is exactly
        # when the session must be saved. The session therefore runs in its own task,
        # shielded from that cancellation, and the server keeps a reference until it ends.
        task = asyncio.create_task(self._serve_locked(ws, chat))
        self._sessions.add(task)
        task.add_done_callback(self._sessions.discard)
        await asyncio.shield(task)
        return ws

    async def _serve_locked(self, ws: web.WebSocketResponse, chat: ChatRequest) -> None:
        start = time.perf_counter()
        async with self.lock:  # one session at a time; also waits for the previous save
            await self._serve(ws, chat, lock_wait_ms=(time.perf_counter() - start) * 1000)

    def parse_request(self, query: Any) -> ChatRequest:
        session_id = query.get("session_id") or None
        if session_id is not None and not valid_session_id(session_id):
            raise RequestError("invalid_session_id")
        resume = query.get("resume", "fresh")
        tier = query.get("tier", "gpu")
        precision = query.get("precision", "bf16")
        if resume not in ("fresh", "restore", "hybrid") or tier not in TIERS or precision not in ("bf16", "fp8"):
            raise RequestError("invalid_request")
        if resume in ("restore", "hybrid") and session_id is None:
            raise RequestError("invalid_request")
        try:
            seed = int(query["seed"]) if query.get("seed") else None
        except ValueError:
            raise RequestError("invalid_request") from None
        voice_prompt = query.get("voice_prompt", "")
        return ChatRequest(
            text_prompt=query.get("text_prompt", ""),
            voice_prompt=voice_prompt,
            voice_prompt_path=self._voice_prompt_path(voice_prompt),
            seed=seed,
            session_id=session_id,
            resume=resume,
            tier=tier,  # type: ignore[arg-type]
            precision=precision,
        )

    def _voice_prompt_path(self, name: str) -> str:
        if self.voice_prompt_dir is None:
            return name
        # A bare file name inside voice_prompt_dir; never a path the client chooses.
        if not _VOICE_FILE.fullmatch(name) or name in (".", ".."):
            raise RequestError("invalid_request")
        path = self.voice_prompt_dir / name
        if not path.is_file():
            raise RequestError("invalid_request")
        return str(path)

    async def _serve(self, ws: web.WebSocketResponse, chat: ChatRequest, lock_wait_ms: float = 0.0) -> None:
        bundle = self.bundle
        fp = fingerprint(chat.voice_prompt, chat.text_prompt, self.max_pinned_frames)
        live = _Live(ws, sphn.OpusStreamReader(bundle.sample_rate), sphn.OpusStreamWriter(bundle.sample_rate))

        async def is_alive() -> bool:  # PersonaPlex's check, unchanged
            if live.close or ws.closed:
                return False
            try:
                msg = await asyncio.wait_for(ws.receive(), timeout=0.01)
                if msg.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                    return False
            except asyncio.TimeoutError:
                return True
            except aiohttp.ClientConnectionError:
                return False
            return True

        restored: dict[str, Any] | None = None
        if chat.resume in ("restore", "hybrid"):
            assert chat.session_id is not None
            entry = self.store.get(chat.session_id)
            source = "memory"
            if entry is None:
                entry = self._load_cold(chat.session_id)
                source = "disk-cold"
            if entry is None:
                await self._fail(ws, "session_not_found")
                return
            if not self._matches(entry, chat, fp):
                await self._fail(ws, "prompt_mismatch")
                return
            restore_ms = restore(bundle.modules(), entry.snapshot)
            restored = {
                "type": "restored",
                "restore_ms": restore_ms,
                "snapshot_bytes": entry.snapshot.nbytes,
                "tier": entry.snapshot.tier,
                "fp8": entry.snapshot.fp8,
                "frames_seen": entry.frames_seen,
                "source": source,
                "lock_wait_ms": lock_wait_ms,
            }
            if chat.resume == "hybrid":
                hybrid = await self._hybrid(ws, chat, entry, is_alive)
                if hybrid is None:
                    return
                restored["restore_ms"] += hybrid.pop("restore_ms")
                restored.update(hybrid)
        else:
            if chat.seed is not None and chat.seed != -1:
                seed_all(chat.seed)
            if not await self._system_prompt(ws, chat, is_alive):
                return

        if not await is_alive():
            log.info("client left before the handshake; nothing saved")
            return
        await ws.send_bytes(KIND_HANDSHAKE)
        if restored is not None:
            await self._event(ws, restored)

        await self._stream(live)

        if chat.session_id is not None and self.save_sessions:
            # In a worker thread, still under the session lock: a disk save can take seconds,
            # and the event loop must keep accepting connections meanwhile (a reconnect then
            # waits on the lock, and that wait is measured and reported).
            await asyncio.to_thread(self._save, chat, fp, live)
        self._metric(self._session_end(chat, live, restored))

    def _matches(self, entry: SessionEntry, chat: ChatRequest, fp: str) -> bool:
        """restore: every fingerprinted setting is the same. hybrid: all but the text
        prompt, which it replaces; a snapshot saved without that check value never matches."""
        if chat.resume != "hybrid":
            return entry.fingerprint == fp
        saved = entry.snapshot.info.get("voice_fingerprint")
        return saved == voice_fingerprint(chat.voice_prompt, self.max_pinned_frames)

    async def _system_prompt(self, ws: web.WebSocketResponse, chat: ChatRequest, is_alive: IsAlive) -> bool:
        """Load the request's prompts, reset every module and run the system prompt. False
        if the prompt is over the pinned cap (the client was told: prompt_too_long)."""
        bundle = self.bundle
        self._load_prompts(chat)
        for module in bundle.modules().values():
            module.reset_streaming()
        try:
            await bundle.lm_gen.step_system_prompts_async(bundle.mimi, is_alive=is_alive)
        except ValueError as error:
            if "--max-pinned-frames" not in str(error):
                raise
            log.info("system prompt over the pinned cap: %s", error)
            await self._fail(ws, "prompt_too_long")
            return False
        bundle.mimi.reset_streaming()
        return True

    async def _hybrid(
        self, ws: web.WebSocketResponse, chat: ChatRequest, entry: SessionEntry, is_alive: IsAlive
    ) -> dict[str, Any] | None:
        """After the restore of `entry`: if the window has wrapped, run the request's system
        prompt the fresh way, copy out each layer's new pinned prefix, restore again and
        splice the prefix in. Returns the `restored` event's hybrid fields (restore_ms is
        the second restore's), or None if the connection was closed or rejected."""
        bundle = self.bundle
        before = ring_layout(pinned_caches(bundle.lm_gen))
        pinned = 0 if before is None else before.pinned
        if before is None or not before.wrapped:  # nothing has aged out: the restore is exact
            return {
                "restore_ms": 0.0, "hybrid_applied": False, "pinned_frames_before": pinned,
                "pinned_frames_after": pinned, "ring_dropped": 0, "hybrid_ms": 0.0,
            }
        start = time.perf_counter()
        if not await self._system_prompt(ws, chat, is_alive):
            return None
        if not await is_alive():  # the client left during the prefill
            return None
        prefixes = [copy_prefix(cache) for cache in pinned_caches(bundle.lm_gen)]
        sync(pinned_caches(bundle.lm_gen))
        prefill_ms = (time.perf_counter() - start) * 1000
        restore_ms = restore(bundle.modules(), entry.snapshot)
        dropped, splice_ms = splice_all(pinned_caches(bundle.lm_gen), prefixes)
        return {
            "restore_ms": restore_ms,
            "hybrid_applied": True,
            "pinned_frames_before": pinned,
            "pinned_frames_after": prefixes[0].frames,
            "ring_dropped": dropped,
            "hybrid_ms": prefill_ms + splice_ms,
        }

    def _load_prompts(self, chat: ChatRequest) -> None:
        lm_gen = self.bundle.lm_gen
        if chat.voice_prompt_path and lm_gen.voice_prompt != chat.voice_prompt_path:
            if chat.voice_prompt_path.endswith(".pt"):
                lm_gen.load_voice_prompt_embeddings(chat.voice_prompt_path)
            else:
                lm_gen.load_voice_prompt(chat.voice_prompt_path)
        text = chat.text_prompt
        lm_gen.text_prompt_tokens = (
            self.bundle.tokenizer.encode(wrap_with_system_tags(text)) if text else None
        )

    async def _stream(self, live: _Live) -> None:
        """PersonaPlex's receive, model and send loops; returns when the client leaves."""
        bundle = self.bundle
        ws = live.ws

        async def send(data: bytes) -> None:
            if ws.closed:
                live.close = True
                return
            try:
                await ws.send_bytes(data)
            except ConnectionResetError:
                live.close = True

        async def recv_loop() -> None:
            try:
                async for message in ws:
                    if message.type in (aiohttp.WSMsgType.ERROR, aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.CLOSE):
                        break
                    if message.type != aiohttp.WSMsgType.BINARY or not message.data:
                        continue
                    if message.data[0] == KIND_AUDIO[0]:
                        live.reader.append_bytes(message.data[1:])
            finally:
                live.close = True

        async def model_loop() -> None:
            while not live.close:
                await asyncio.sleep(0.001)
                pcm = live.reader.read_pcm()
                if pcm.shape[-1] == 0:
                    continue
                pending = pcm if live.pending_pcm is None else np.concatenate((live.pending_pcm, pcm))
                live.pending_pcm = pending
                while live.pending_pcm.shape[-1] >= bundle.frame_size:
                    chunk = live.pending_pcm[: bundle.frame_size]
                    live.pending_pcm = live.pending_pcm[bundle.frame_size :]
                    text = self._step(live, chunk)
                    if text is not None:
                        await send(KIND_TEXT + text.encode("utf-8"))

        async def send_loop() -> None:
            while not live.close:
                await asyncio.sleep(0.001)
                data = live.writer.read_bytes()
                if len(data) > 0:
                    await send(KIND_AUDIO + data)

        tasks = [asyncio.create_task(t()) for t in (recv_loop, model_loop, send_loop)]
        _, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        live.close = True
        for task in pending:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        await ws.close()

    def _step(self, live: _Live, chunk: np.ndarray) -> str | None:
        """One 80 ms frame through the models. Synchronous, so a cancelled task can only
        stop between frames and the saved state is always at a frame boundary."""
        bundle = self.bundle
        start = time.perf_counter()
        frame = torch.from_numpy(chunk).to(device=bundle.device)[None, None]
        codes = bundle.mimi.encode(frame)
        bundle.other_mimi.encode(frame)
        text: str | None = None
        for c in range(codes.shape[-1]):
            tokens = bundle.lm_gen.step(codes[:, :, c : c + 1])
            if tokens is None:
                continue
            main_pcm = bundle.mimi.decode(tokens[:, 1:9])
            bundle.other_mimi.decode(tokens[:, 1:9])
            live.writer.append_pcm(main_pcm[0, 0].cpu().numpy())
            text_token = int(tokens[0, 0, 0].item())
            if text_token not in (0, 3):
                text = bundle.tokenizer.id_to_piece(text_token).replace("▁", " ")
        live.step_ms.append((time.perf_counter() - start) * 1000)
        return text

    def _save(self, chat: ChatRequest, fp: str, live: _Live) -> None:
        assert chat.session_id is not None
        leftover = live.reader.read_pcm()
        dropped = int(leftover.shape[-1]) + (0 if live.pending_pcm is None else int(live.pending_pcm.shape[-1]))
        if dropped:
            log.info("session %s: dropped %d samples of a partial frame", chat.session_id, dropped)
        frames_seen = self.bundle.frames_seen()
        saved_at = time.time()
        try:
            snap, save_ms = capture(
                self.bundle.modules(),
                chat.tier,
                fp,
                disk_dir=self.snapshot_dir,
                name=chat.session_id,
                fp8=chat.precision == "fp8",
                info={
                    "frames_seen": frames_seen,
                    "saved_at": saved_at,
                    "voice_fingerprint": voice_fingerprint(chat.voice_prompt, self.max_pinned_frames),
                },
            )
        except Exception as error:  # noqa: BLE001 - any failure: the old snapshot is no longer safe
            # A disk save rewrites the previous snapshot's files in place, so the earlier
            # entry cannot be trusted either: drop it (and its files).
            self.store.pop(chat.session_id)
            log.exception("session %s: save failed", chat.session_id)
            self._metric({"type": "save_failed", "session_id": chat.session_id, "error": repr(error)})
            return
        removed = self.store.put(chat.session_id, SessionEntry(snap, fp, frames_seen, saved_at=saved_at))
        self._metric(
            {
                "type": "saved",
                "session_id": chat.session_id,
                "save_ms": save_ms,
                "snapshot_bytes": snap.nbytes,
                "full_bytes": snap.full_nbytes,
                "tier": chat.tier,
                "fp8": snap.fp8,
                "frames_seen": frames_seen,
                "dropped_samples": dropped,
                "removed_sessions": removed,
            }
        )

    def _load_cold(self, session_id: str) -> SessionEntry | None:
        """A disk snapshot saved by an earlier server process (the in-memory store is empty
        after a restart). Same expiry as the store, measured in wall-clock time."""
        stem = self.snapshot_dir / session_id  # session_id is validated: no path parts
        try:
            snap = load_snapshot(stem)
        except FileNotFoundError:
            return None
        saved_at = float(snap.info.get("saved_at", 0.0))
        if time.time() - saved_at > self.store.ttl_s:
            return None
        return SessionEntry(snap, snap.fingerprint, int(snap.info.get("frames_seen", 0)), saved_at=saved_at)

    def _session_end(
        self, chat: ChatRequest, live: _Live, restored: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        steps = live.step_ms
        ordered = sorted(steps)
        extra = {}
        if chat.resume == "hybrid" and restored is not None:
            extra = {"hybrid": {k: restored[k] for k in HYBRID_FIELDS}}
        return {
            "type": "session_end",
            "session_id": chat.session_id,
            "resume": chat.resume,
            "steps": len(steps),
            "step_ms_p50": statistics.median(steps) if steps else None,
            "step_ms_p95": ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))] if steps else None,
            "step_ms_max": ordered[-1] if steps else None,
            "steps_over_80ms": sum(1 for s in steps if s > FRAME_BUDGET_MS),
            **extra,
        }

    async def _fail(self, ws: web.WebSocketResponse, code: str) -> None:
        log.info("rejecting connection: %s", code)
        await self._event(ws, {"type": "error", "code": code})
        await ws.close()

    @staticmethod
    async def _event(ws: web.WebSocketResponse, event: dict[str, Any]) -> None:
        await ws.send_bytes(KIND_EVENT + json.dumps(event).encode("utf-8"))

    def _metric(self, record: dict[str, Any]) -> None:
        if self.metrics_log is None:
            return
        self.metrics_log.parent.mkdir(parents=True, exist_ok=True)
        record = {"t": time.time(), **record}
        with open(self.metrics_log, "a", encoding="utf-8") as out:
            out.write(json.dumps(record) + "\n")
            out.flush()
            os.fsync(out.fileno())
