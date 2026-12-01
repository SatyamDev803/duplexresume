"""The hybrid splice on moshi's own PinnedRingKVCache (CPU, tiny dimensions).

Every key is RoPE-encoded with moshi's apply_rope at its absolute position, so the
expected attention context after a splice is derived independently of the splice code:
the new prefix encoded right before the oldest ring entry, then the most recent
capacity - n' entries in chronological order with their values untouched.
"""

from __future__ import annotations

import pytest
import torch
from moshi.modules.rope import apply_rope
from moshi.modules.transformer import PinnedRingKVCache
from moshi.utils.compile import no_compile

from duplexresume.hybrid import PinnedPrefix, copy_prefix, pinned_caches, ring_layout, splice_prefix

B, H, D = 1, 2, 8
CAPACITY = 16
MAX_PINNED = 8
MAX_PERIOD = 10_000.0
OLD_N = 5
END = 43  # wraps the 11-slot ring several times


def _encode(raw: torch.Tensor, position: int) -> torch.Tensor:
    """raw [B, H, 1, D] -> the key apply_rope writes at `position` (eager, not compiled)."""
    with no_compile():
        _, key = apply_rope(raw, raw, torch.tensor(position), max_period=MAX_PERIOD)
    return key


def _cache() -> PinnedRingKVCache:
    return PinnedRingKVCache(
        B, H, D, CAPACITY, max_pinned=MAX_PINNED, max_period=MAX_PERIOD,
        device=torch.device("cpu"), dtype=torch.float32,
    )


class _Stream:
    """A cache plus the raw key, written key and value of every entry, by position."""

    def __init__(self, seed: int) -> None:
        self.cache = _cache()
        self.gen = torch.Generator().manual_seed(seed)
        self.raw: dict[int, torch.Tensor] = {}
        self.keys: dict[int, torch.Tensor] = {}
        self.values: dict[int, torch.Tensor] = {}

    def write(self, position: int):
        raw = torch.randn(B, H, 1, D, generator=self.gen)
        value = torch.randn(B, H, 1, D, generator=self.gen)
        key = _encode(raw, position)
        self.raw[position], self.keys[position], self.values[position] = raw, key, value
        with no_compile():
            return self.cache.complete(key, value)


def _session(seed: int, prompt: int, end: int) -> _Stream:
    stream = _Stream(seed)
    for p in range(prompt):
        stream.write(p)
    stream.cache.pin(prompt)
    for p in range(prompt, end):
        stream.write(p)
    return stream


def _context(result) -> list[tuple[int, torch.Tensor, torch.Tensor]]:
    """(position, key, value) of every attended slot, oldest first."""
    keys, values, positions = result
    slots = [s for s in range(CAPACITY) if positions[s] >= 0]
    entries = [(int(positions[s]), keys[:, :, s], values[:, :, s]) for s in slots]
    return sorted(entries, key=lambda e: e[0])


def _addresses(cache: PinnedRingKVCache) -> list[int]:
    return [t.data_ptr() for t in (cache.cache, cache.pinned_keys, cache.pinned_n, cache.end_offset)]


@pytest.mark.parametrize("new_n", [7, 3, OLD_N])
def test_splice_matches_hand_derived_context(new_n: int):
    old = _session(seed=1, prompt=OLD_N, end=END)
    new = _session(seed=2, prompt=new_n, end=new_n)  # only the new prompt, then pinned
    prefix = copy_prefix(new.cache)
    addresses = _addresses(old.cache)

    dropped = splice_prefix(old.cache, prefix)
    assert dropped == max(0, new_n - OLD_N)
    assert _addresses(old.cache) == addresses
    assert int(old.cache.end_offset) == END and int(old.cache.pinned_n) == new_n

    got = _context(old.write(END))  # the next step

    end = END + 1
    start = end - CAPACITY  # the pinned prefix sits right before the oldest ring entry
    expected = [
        (start + i, _encode(new.raw[i], start + i)[:, :, 0], new.values[i][:, :, 0])
        for i in range(new_n)
    ]
    for p in range(start + new_n, end):
        if p < END - CAPACITY + OLD_N:  # n' < n: the old prefix's tail, where it last was
            j = p - (END - CAPACITY)
            expected.append((p, _encode(old.raw[j], p)[:, :, 0], old.values[j][:, :, 0]))
        else:
            expected.append((p, old.keys[p][:, :, 0], old.values[p][:, :, 0]))

    assert [e[0] for e in got] == [e[0] for e in expected]
    for (pos, key, value), (_, want_key, want_value) in zip(got, expected):
        torch.testing.assert_close(key, want_key, atol=1e-5, rtol=1e-5, msg=f"key at {pos}")
        assert torch.equal(value, want_value), f"value at {pos}"
    ring = [e for e in got if e[0] >= start + new_n and e[0] >= END - CAPACITY + OLD_N]
    for pos, key, _ in ring:  # conversation keys are moved, never re-encoded
        assert torch.equal(key, old.keys[pos][:, :, 0]), f"key at {pos}"


def test_splice_same_prefix_changes_nothing():
    """Splicing a session's own prompt back in must leave the next step's output as is."""
    spliced = _session(seed=1, prompt=OLD_N, end=END)
    twin = _session(seed=1, prompt=OLD_N, end=END)
    prompt_only = _session(seed=1, prompt=OLD_N, end=OLD_N)
    splice_prefix(spliced.cache, copy_prefix(prompt_only.cache))

    got, want = spliced.write(END), twin.write(END)
    torch.testing.assert_close(got.keys, want.keys, atol=1e-5, rtol=1e-5)
    assert torch.equal(got.values, want.values)
    assert torch.equal(got.positions, want.positions)


def test_splice_then_keep_streaming():
    """Positions stay one consecutive run of `capacity` while the new ring wraps again."""
    old = _session(seed=1, prompt=OLD_N, end=END)
    new = _session(seed=2, prompt=7, end=7)
    splice_prefix(old.cache, copy_prefix(new.cache))
    for p in range(END, END + 2 * CAPACITY):
        positions = [e[0] for e in _context(old.write(p))]
        assert positions == list(range(p + 1 - CAPACITY, p + 1))


def test_splice_rejects_unwrapped_ring():
    old = _session(seed=1, prompt=OLD_N, end=CAPACITY)  # full, nothing aged out yet
    prefix = copy_prefix(_session(seed=2, prompt=3, end=3).cache)
    with pytest.raises(ValueError, match="not wrapped"):
        splice_prefix(old.cache, prefix)


def test_splice_rejects_prefix_over_max_pinned():
    old = _session(seed=1, prompt=OLD_N, end=END)
    big = PinnedPrefix(torch.zeros(B, H, MAX_PINNED + 1, D), torch.zeros(B, H, MAX_PINNED + 1, D))
    with pytest.raises(ValueError, match="at most"):
        splice_prefix(old.cache, big)


def test_ring_layout_and_discovery():
    module = torch.nn.Module()
    assert ring_layout(pinned_caches(module)) is None
    old = _session(seed=1, prompt=OLD_N, end=END)
    layout = ring_layout([old.cache, old.cache])
    assert layout is not None and layout.wrapped
    assert (layout.end, layout.capacity, layout.pinned) == (END, CAPACITY, OLD_N)
    other = _session(seed=1, prompt=OLD_N, end=END + 1)
    with pytest.raises(ValueError, match="disagree"):
        ring_layout([old.cache, other.cache])
