"""CPU stand-ins for PersonaPlex's Mimi codec, LMGen and text tokenizer.

They subclass PersonaPlex's own StreamingModule and copy the shape of its real streaming
states (read at commit 16419a2), so PersonaPlex's save and restore code takes the same
paths it takes on the GPU:

- dataclass states whose tensors are updated in place (KV cache, offsets);
- a KV cache object that is not a dataclass and exposes its tensors through asdict(),
  like RingKVCache;
- plain Python ints (LMGen.offset, offset_cpu), which PersonaPlex stores as metadata;
- an object whose asdict() is empty, like CUDAGraphed;
- an Optional tensor that is None after a reset and replaced every frame, like the conv
  padding state inside Mimi;
- state in a child module, so names nest (lm_model.attn), and a bfloat16 cache;
- optionally (pin_kv=True) moshi's own PinnedRingKVCache, pinned after the system prompt
  as LMGen does with pin_system_prompt=True, for the hybrid reconnect.

Each fake owns a parameter because set_streaming_state_inplace reads the device from
next(module.parameters()).
"""

from __future__ import annotations

import asyncio
import math
import zlib
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from moshi.modules.streaming import StreamingContainer, StreamingModule
from moshi.modules.transformer import PinnedRingKVCache
from moshi.utils.compile import no_compile

from duplexresume.bundle import ModelBundle
from duplexresume.script import Fact, Script, Turn
from duplexresume.wav import write_wav

AUDIO_CARD = 2048
TEXT_VOCAB = 64
FEATURES = 16
SILENCE_FRAMES = (5, 6)  # before and after the text prompt; 11 in all, as in the README formula


def _anchor() -> torch.nn.Parameter:
    return torch.nn.Parameter(torch.zeros(1), requires_grad=False)


@dataclass
class _MimiState:
    total: torch.Tensor  # running sum, updated in place
    previous: torch.Tensor | None = None  # tail of the last frame, replaced every frame

    def reset(self) -> None:
        self.total.zero_()
        self.previous = None


class FakeMimi(StreamingModule[_MimiState]):
    """Codec stand-in: one 80 ms frame of 24 kHz PCM <-> 8 codes."""

    sample_rate = 24000
    frame_rate = 12.5

    def __init__(self) -> None:
        super().__init__()
        self.anchor = _anchor()
        self.frame_size = int(self.sample_rate / self.frame_rate)

    def _init_streaming_state(self, batch_size: int) -> _MimiState:
        return _MimiState(total=torch.zeros(batch_size, dtype=torch.float64))

    def _state(self) -> _MimiState:
        if self._streaming_state is None:
            raise RuntimeError("FakeMimi is not streaming")
        return self._streaming_state

    def encode(self, pcm: torch.Tensor) -> torch.Tensor:
        """[1, 1, 1920] float PCM -> [1, 8, 1] long codes."""
        state = self._state()
        tail = 0.0 if state.previous is None else float(state.previous.abs().sum())
        state.total.add_(pcm.abs().mean().double() + 1.0)
        state.previous = pcm[..., -240:].clone()
        features = pcm.reshape(8, -1).double().mean(dim=1)
        codes = torch.floor(features * 1000 + state.total * 100 + tail * 10).long()
        return (codes % AUDIO_CARD).view(1, 8, 1)

    def decode(self, tokens: torch.Tensor) -> torch.Tensor:
        """[1, 8, 1] audio tokens -> [1, 1, 1920] float32 PCM in [-0.1, 0.1]."""
        state = self._state()
        state.total.add_(tokens.double().mean() / AUDIO_CARD)
        phase = float(state.total.remainder(2 * math.pi))
        freq = 0.01 + float(tokens.double().mean()) / AUDIO_CARD * 0.1
        t = torch.arange(self.frame_size, dtype=torch.float32)
        return (0.1 * torch.sin(t * freq + phase)).view(1, 1, -1)


class _FakeRingKVCache:
    """Like moshi's RingKVCache: not a dataclass; reset only rewinds end_offset."""

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self.cache = torch.zeros(1, capacity, FEATURES, dtype=torch.bfloat16)
        self.end_offset = torch.zeros(1, dtype=torch.long)

    def reset(self) -> None:
        self.end_offset.zero_()

    def asdict(self) -> dict[str, torch.Tensor]:
        return {"cache": self.cache, "end_offset": self.end_offset}


@dataclass
class _FakeAttnState:
    kv_cache: _FakeRingKVCache | PinnedRingKVCache
    offset: torch.Tensor
    offset_cpu: int = 0

    def reset(self) -> None:
        self.kv_cache.reset()
        self.offset.zero_()
        self.offset_cpu = 0


class _FakeAttention(StreamingModule[_FakeAttnState]):
    """Sliding-window memory: a ring of `capacity` frames, like the LM's KV cache. With
    `pin_max` > 0 the ring is moshi's PinnedRingKVCache (one head; key = value = the row)."""

    def __init__(self, capacity: int, pin_max: int = 0) -> None:
        super().__init__()
        self.capacity = capacity
        self.pin_max = pin_max

    def _init_streaming_state(self, batch_size: int) -> _FakeAttnState:
        kv: _FakeRingKVCache | PinnedRingKVCache
        if self.pin_max:
            kv = PinnedRingKVCache(
                1, 1, FEATURES, self.capacity, max_pinned=self.pin_max, max_period=10_000.0,
                device=torch.device("cpu"), dtype=torch.bfloat16,
            )
        else:
            kv = _FakeRingKVCache(self.capacity)
        return _FakeAttnState(kv, torch.zeros(1, dtype=torch.long))

    def _state(self) -> _FakeAttnState:
        if self._streaming_state is None:
            raise RuntimeError("FakeLMGen is not streaming")
        return self._streaming_state

    def write(self, row: torch.Tensor) -> None:
        state = self._state()
        if isinstance(state.kv_cache, PinnedRingKVCache):
            entry = row.view(1, 1, 1, FEATURES)
            with no_compile():
                state.kv_cache.complete(entry, entry)
        else:
            slot = int(state.kv_cache.end_offset.item()) % self.capacity
            state.kv_cache.cache[0, slot].copy_(row)
            state.kv_cache.end_offset.add_(1)
        state.offset.add_(1)
        state.offset_cpu += 1

    def mix(self) -> torch.Tensor:
        """[FEATURES] long summary of the valid slots, weighted by slot position."""
        kv = self._state().kv_cache
        rows = kv.cache[1, 0, 0] if isinstance(kv, PinnedRingKVCache) else kv.cache[0]
        slots = torch.arange(self.capacity)
        weights = (slots + 1) * (slots < kv.end_offset)
        return (rows.float() * weights[:, None]).sum(dim=0).long()


class _FakeLMModel(StreamingContainer):
    """Like moshi's LMModel: a StreamingContainer whose child holds the KV cache."""

    def __init__(self, capacity: int, pin_max: int = 0) -> None:
        super().__init__()
        self.dep_q = 8
        self.context = capacity
        self.anchor = _anchor()
        self.attn = _FakeAttention(capacity, pin_max)


class _FakeGraphed:
    """Like moshi's CUDAGraphed: lives in the state and flattens to nothing."""

    def asdict(self) -> dict[str, torch.Tensor]:
        return {}


@dataclass
class _FakeLMGenState:
    cache: torch.Tensor  # last generated tokens [1, 9, 1], updated in place
    graphed: _FakeGraphed
    offset: int = 0

    def reset(self) -> None:
        self.offset = 0
        self.cache.zero_()


class FakeLMGen(StreamingModule[_FakeLMGenState]):
    """LMGen stand-in whose output depends on its memory and on the global RNG."""

    def __init__(
        self,
        capacity: int = 64,
        voice_prompt_s: float = 2.0,
        max_pinned_frames: int | None = None,
        prefill_delay_s: float = 0.0,
        pin_kv: bool = False,
    ) -> None:
        super().__init__()
        if pin_kv and max_pinned_frames is None:
            raise ValueError("pin_kv needs max_pinned_frames")
        self.lm_model = _FakeLMModel(capacity, max_pinned_frames if pin_kv else 0)
        self.voice_prompt_s = voice_prompt_s
        self.max_pinned_frames = max_pinned_frames
        self.prefill_delay_s = prefill_delay_s  # lets tests drop the client mid-prefill
        self.voice_prompt: str | None = None
        self.text_prompt_tokens: list[int] | None = None
        self.system_prompt_frames = 0

    def _init_streaming_state(self, batch_size: int) -> _FakeLMGenState:
        cache = torch.zeros(batch_size, self.lm_model.dep_q + 1, 1, dtype=torch.long)
        return _FakeLMGenState(cache, _FakeGraphed())

    def _state(self) -> _FakeLMGenState:
        if self._streaming_state is None:
            raise RuntimeError("FakeLMGen is not streaming")
        return self._streaming_state

    def load_voice_prompt(self, path: str) -> None:
        self.voice_prompt = path

    def load_voice_prompt_embeddings(self, path: str) -> None:
        self.voice_prompt = path

    def prompt_frames(self) -> int:
        """round(12.5 x voice seconds) + text tokens + 11, as in the PersonaPlex README."""
        text = len(self.text_prompt_tokens or [])
        return round(12.5 * self.voice_prompt_s) + text + sum(SILENCE_FRAMES)

    def frames_seen(self) -> int:
        """Frames written to memory since the last reset (prompt included)."""
        return int(self.lm_model.attn._state().offset.item())

    def step(self, codes: torch.Tensor) -> torch.Tensor | None:
        """[1, 8, 1] user codes -> [1, 9, 1] (text token, 8 audio tokens); None on frame 1."""
        state = self._state()
        attn = self.lm_model.attn
        row = torch.cat([codes.reshape(-1) % 64, state.cache.reshape(-1)[1:] % 64])
        attn.write(row.to(torch.bfloat16))
        first = state.offset == 0
        state.offset += 1
        if first:
            return None
        out = (attn.mix()[: self.lm_model.dep_q + 1] + torch.randint(0, AUDIO_CARD, (9,)))
        out = out % AUDIO_CARD
        out[0] = 4 + out[0] % (TEXT_VOCAB - 4)
        state.cache.copy_(out.view(1, -1, 1))
        return out.view(1, -1, 1).clone()

    async def step_system_prompts_async(
        self,
        mimi: FakeMimi,
        is_alive: Callable[[], Awaitable[bool]] | None = None,
    ) -> None:
        """Like LMGen with prefill_system_prompt=True: one liveness check, then the whole
        prompt (voice, silence, text, silence) goes into memory without using the RNG.
        Like pin_system_prompt=True, a prompt over max_pinned_frames raises ValueError
        after it was written; with pin_kv the prompt is then pinned in the cache."""
        if is_alive is not None and not await is_alive():
            return
        if self.prefill_delay_s:
            await asyncio.sleep(self.prefill_delay_s)
        voice = zlib.crc32((self.voice_prompt or "").encode())
        rows = [(voice + i) % 64 for i in range(round(12.5 * self.voice_prompt_s))]
        rows += [0] * SILENCE_FRAMES[0]
        rows += [t % 64 for t in self.text_prompt_tokens or []]
        rows += [0] * SILENCE_FRAMES[1]
        for value in rows:
            self.lm_model.attn.write(torch.full((FEATURES,), value, dtype=torch.bfloat16))
        self._state().offset += len(rows)
        self.system_prompt_frames = len(rows)
        if self.max_pinned_frames is not None and len(rows) > self.max_pinned_frames:
            raise ValueError(  # same wording as PersonaPlex's PinnedRingKVCache.pin
                f"Cannot pin {len(rows)} frames: at most {self.max_pinned_frames} can be pinned "
                "(raise max_pinned / --max-pinned-frames)."
            )
        kv = self.lm_model.attn._state().kv_cache
        if isinstance(kv, PinnedRingKVCache):
            kv.pin(len(rows))


class FakeTokenizer:
    """Like sentencepiece: one id per whitespace-separated word; pieces start with U+2581."""

    def __init__(self) -> None:
        self._pieces: dict[int, str] = {}

    def encode(self, text: str) -> list[int]:
        ids = []
        for word in text.split():
            token = 4 + zlib.crc32(word.encode()) % 30000  # 0 and 3 are special ids
            self._pieces[token] = word
            ids.append(token)
        return ids

    def id_to_piece(self, token: int) -> str:
        return "▁" + self._pieces.get(token, f"<{token}>")


def make_fake_bundle(**lm_kwargs) -> ModelBundle:
    """Two FakeMimi codecs, a FakeLMGen (kwargs go to it) and a FakeTokenizer, streaming."""
    mimi, other, lm = FakeMimi(), FakeMimi(), FakeLMGen(**lm_kwargs)
    for module in (mimi, other, lm):
        module.streaming_forever(1)
    return ModelBundle(mimi, other, lm, FakeTokenizer(), torch.device("cpu"), mimi.frame_size)


def make_test_script(tmp_path: Path) -> Script:
    """Six turns: 1 s of tone then a 1 s reply window each, so boundaries at 2, 4, ... s.
    The audio is written to tmp_path/script.wav (24 kHz)."""
    sample_rate = 24000
    turns, audio = [], []
    for k in range(6):
        t = np.arange(sample_rate) / sample_rate
        audio += [0.3 * np.sin(2 * np.pi * (200 + 40 * k) * t), np.zeros(sample_rate)]
        turns.append(Turn(f"Line {k}?", 1.0, start_s=2.0 * k, end_s=2.0 * k + 1))
    path = tmp_path / "script.wav"
    write_wav(path, np.concatenate(audio), sample_rate)
    probe = tmp_path / "script.probe.wav"  # 1 s of a distinct tone, then a 1 s reply window
    t = np.arange(sample_rate) / sample_rate
    write_wav(probe, np.concatenate([0.3 * np.sin(2 * np.pi * 520 * t), np.zeros(sample_rate)]), sample_rate)
    return Script(
        role_prompt="You interview backend engineers.",
        voice_prompt="NATF2.pt",
        user_voice="test",
        turns=turns,
        facts=[Fact("name", ["Arjun"], 0), Fact("notice period", ["45 days"], 1)],
        probe_turns=[3],
        audio_path=path,
        probe_text="What do you know about me?",
        probe_reply_window_s=1.0,
        probe_audio_path=probe,
        probe_end_s=1.0,
    )
