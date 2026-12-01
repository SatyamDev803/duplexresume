"""Hybrid reconnect: restore the exact streaming state, then pin a new system prompt into it.

Exact restore keeps the dialogue state but loses facts once they leave the sliding window;
text replay keeps the facts but restarts the dialogue. The hybrid restores the saved state
and then replaces the pinned prefix of every `PinnedRingKVCache` (moshi/modules/
transformer.py) with the prefix of a new system prompt that carries a fact summary.

How a PinnedRingKVCache lays out its `capacity` slots once `n` frames are pinned, after
`E` frames (`end_offset`) have been written:

* slots [0, n): the pinned prefix. `complete()` re-encodes these keys from `pinned_keys`
  (keys at positions 0..n-1) at every step, at positions [E - capacity, E - capacity + n),
  just before the oldest ring entry;
* slots [n, capacity): the FIFO ring. The entry at absolute position p >= n lives in slot
  n + (p - n) mod (capacity - n) and keeps its key encoded at p. Once the ring has wrapped
  (E > capacity) it holds positions [E - capacity + n, E).

So the attention context is one run of `capacity` consecutive positions,
[E - capacity, E): the prefix, then the ring. Splicing a prefix of n' frames keeps E and
rebuilds that run as the new prefix followed by the most recent capacity - n' entries of
the old run, each moved to the slot the n' mapping expects:

* n' > n: the oldest n' - n ring entries are dropped (the window shrinks for the prompt);
* n' < n: the run's most recent capacity - n' entries reach back into the old prefix, so
  its last n - n' entries stay, as ordinary ring entries at the positions the model
  attended them at in its last step (their keys are already encoded there). They are the
  oldest entries, so the next n - n' frames overwrite them.

Every write is in place: CUDA graphs captured these tensors, so their storage must stay.
Values carry no position; keys in the ring are never re-encoded, only moved.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch
from moshi.modules.transformer import PinnedRingKVCache, rotate_rope_keys
from moshi.utils.compile import no_compile
from torch import nn


@dataclass(frozen=True)
class PinnedPrefix:
    """One layer's pinned system prompt, copied out of a cache right after `pin(n)`."""

    keys: torch.Tensor  # [B, H, n, D], RoPE-encoded at positions 0..n-1
    values: torch.Tensor  # [B, H, n, D]

    @property
    def frames(self) -> int:
        return int(self.keys.shape[2])


@dataclass(frozen=True)
class RingLayout:
    """What every pinned cache of a model holds: frames seen, slots, pinned frames."""

    end: int
    capacity: int
    pinned: int

    @property
    def wrapped(self) -> bool:
        """True once an entry has left the window (before that nothing has aged out)."""
        return self.end > self.capacity


def pinned_caches(module: nn.Module) -> list[PinnedRingKVCache]:
    """Every PinnedRingKVCache in the streaming states of `module`'s submodules, in module
    order (the same order before and after a reset or an in-place restore)."""
    caches: list[PinnedRingKVCache] = []
    for sub in module.modules():
        kv = getattr(getattr(sub, "_streaming_state", None), "kv_cache", None)
        if isinstance(kv, PinnedRingKVCache):
            caches.append(kv)
    return caches


def ring_layout(caches: list[PinnedRingKVCache]) -> RingLayout | None:
    """The layout all `caches` share, or None when there are none. Synchronizes with the
    device. Raises ValueError if the layers disagree (they are written in lockstep)."""
    layouts = {
        RingLayout(int(c.end_offset.item()), c.capacity, int(c.pinned_n.item())) for c in caches
    }
    if len(layouts) > 1:
        raise ValueError(f"pinned caches disagree: {sorted(layouts, key=repr)}")
    return next(iter(layouts), None)


@torch.no_grad()
def copy_prefix(cache: PinnedRingKVCache) -> PinnedPrefix:
    """Copy the pinned prefix out of `cache` (keys at positions 0..n-1, and values)."""
    n = int(cache.pinned_n.item())
    if n == 0:
        raise ValueError("the cache has no pinned prefix to copy")
    return PinnedPrefix(
        keys=cache.pinned_keys[:, :, :n].clone(),
        values=cache.cache[1, :, :, :n].clone(),
    )


@torch.no_grad()
def splice_prefix(cache: PinnedRingKVCache, prefix: PinnedPrefix) -> int:
    """Replace the pinned prefix of a wrapped `cache` with `prefix`, in place; frames seen
    stay the same. Returns the number of ring entries dropped. Synchronizes with the
    device, so it must not run during CUDA graph capture."""
    capacity = cache.capacity
    end = int(cache.end_offset.item())
    old_n = int(cache.pinned_n.item())
    new_n = prefix.frames
    if end <= capacity:
        raise ValueError(f"the ring has not wrapped (end_offset={end}, capacity={capacity})")
    if not 0 < new_n <= cache.max_pinned:
        raise ValueError(f"cannot pin {new_n} frames: at most {cache.max_pinned} can be pinned")
    _check_prefix(cache, prefix)

    # Re-lay out the most recent capacity - new_n entries of the context run.
    device = cache.cache.device
    ring = capacity - new_n
    positions = torch.arange(end - ring, end, device=device, dtype=torch.long)
    index = positions - (end - capacity)  # 0 = the oldest entry of the context run
    source = torch.where(
        index < old_n, index, old_n + torch.remainder(positions - old_n, capacity - old_n)
    )
    target = new_n + torch.remainder(positions - new_n, ring)
    kept = cache.cache.index_select(3, source)  # a copy: source and target slots overlap
    cache.cache.index_copy_(3, target, kept)

    # The new prefix, its keys encoded where complete() would put them at this end_offset.
    shift = cache.end_offset - capacity
    with no_compile():  # eager: compiling on the first reconnect would cost seconds
        keys = rotate_rope_keys(prefix.keys, shift, cache.max_period)
    cache.cache[0, :, :, :new_n].copy_(keys)
    cache.cache[1, :, :, :new_n].copy_(prefix.values)
    cache.pinned_keys[:, :, :new_n].copy_(prefix.keys)
    cache.pinned_n.fill_(new_n)
    return max(0, new_n - old_n)


def splice_all(caches: list[PinnedRingKVCache], prefixes: list[PinnedPrefix]) -> tuple[int, float]:
    """Splice `prefixes[i]` into `caches[i]` for every layer. Returns (ring entries dropped
    per layer, ms including the device sync)."""
    if len(caches) != len(prefixes):
        raise ValueError(f"{len(prefixes)} prefixes for {len(caches)} pinned caches")
    start = time.perf_counter()
    dropped = {splice_prefix(c, p) for c, p in zip(caches, prefixes)}
    sync(caches)
    return max(dropped, default=0), (time.perf_counter() - start) * 1000


def sync(caches: list[PinnedRingKVCache]) -> None:
    """Wait for queued GPU work on the caches' devices, so a clock measures the work."""
    for device in {c.cache.device for c in caches}:
        if device.type == "cuda":
            torch.cuda.synchronize(device)


def _check_prefix(cache: PinnedRingKVCache, prefix: PinnedPrefix) -> None:
    B, H, _, D = cache.pinned_keys.shape
    for name, tensor in (("keys", prefix.keys), ("values", prefix.values)):
        b, h, n, d = tensor.shape
        if (b, h, d) != (B, H, D) or n != prefix.frames or tensor.dtype != cache.cache.dtype:
            raise ValueError(f"prefix {name} {tuple(tensor.shape)} {tensor.dtype} do not fit the cache")
