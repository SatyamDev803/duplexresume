"""Snapshot capture and restore on the CPU fakes (the "gpu" tier is a same-device clone here)."""

from pathlib import Path

import pytest
import torch

from fakes import FakeLMGen, FakeMimi
from plexrestore.snapshot import SnapshotMismatch, capture, restore, snapshot_files

TIERS = ["gpu", "cpu", "disk"]


def _modules(capacity: int = 64) -> dict:
    modules = {"mimi": FakeMimi(), "other_mimi": FakeMimi(), "lm_gen": FakeLMGen(capacity)}
    for module in modules.values():
        module.streaming_forever(1)
    return modules


def _pcm(i: int) -> torch.Tensor:
    return (0.5 * torch.sin(torch.arange(1920) * 0.01 * (i + 1))).view(1, 1, 1920)


def _step(modules: dict, i: int) -> torch.Tensor | None:
    """One 80 ms frame through the same calls PersonaPlex's server makes."""
    pcm = _pcm(i)
    codes = modules["mimi"].encode(pcm)
    modules["other_mimi"].encode(pcm)
    tokens = modules["lm_gen"].step(codes)
    if tokens is not None:
        modules["mimi"].decode(tokens[:, 1:9])
        modules["other_mimi"].decode(tokens[:, 1:9])
    return tokens


def _run(modules: dict, start: int, n: int) -> list[torch.Tensor | None]:
    return [_step(modules, start + i) for i in range(n)]


def _same(a: list, b: list) -> bool:
    return all(
        x is not None and y is not None and torch.equal(x, y)
        for x, y in zip(a, b, strict=True)
    )


def _capture(modules: dict, tier: str, tmp_path: Path, name: str = "s1"):
    return capture(modules, tier, fingerprint="fp", disk_dir=tmp_path, name=name)


def _state_tensors(module) -> dict[str, torch.Tensor]:
    from moshi.modules.streaming import _flatten_streaming_state

    tensors: dict[str, torch.Tensor] = {}
    _flatten_streaming_state(tensors, {}, module.get_streaming_state(), prefix="")
    return tensors


@pytest.mark.parametrize("tier", TIERS)
def test_roundtrip_each_tier(tier: str, tmp_path: Path):
    torch.manual_seed(0)
    modules = _modules()
    _run(modules, 0, 10)
    snap, save_ms = _capture(modules, tier, tmp_path)
    a = _run(modules, 10, 20)

    restore_ms = restore(modules, snap)
    b = _run(modules, 10, 20)

    assert _same(a, b)
    assert save_ms >= 0 and restore_ms >= 0
    assert snap.tier == tier


def test_restore_keeps_tensor_identity(tmp_path: Path):
    torch.manual_seed(0)
    modules = _modules()
    _run(modules, 0, 10)
    snap, _ = _capture(modules, "cpu", tmp_path)
    _run(modules, 10, 5)
    lm_before = {k: t.data_ptr() for k, t in _state_tensors(modules["lm_gen"]).items()}
    mimi_total_before = modules["mimi"]._streaming_state.total.data_ptr()

    restore(modules, snap)

    lm_after = {k: t.data_ptr() for k, t in _state_tensors(modules["lm_gen"]).items()}
    assert lm_after == lm_before
    assert modules["mimi"]._streaming_state.total.data_ptr() == mimi_total_before


def test_restore_snapshot_taken_with_empty_field(tmp_path: Path):
    """Mimi's padding is None right after a reset and a tensor once audio flows.
    PersonaPlex's in-place restore alone crashes on that; restore() must not."""
    torch.manual_seed(0)
    modules = _modules()
    for module in modules.values():
        module.reset_streaming()
    snap, _ = _capture(modules, "gpu", tmp_path)
    rng = torch.get_rng_state()
    a = _run(modules, 0, 10)

    restore(modules, snap)
    torch.set_rng_state(rng)
    b = _run(modules, 0, 10)

    assert modules["mimi"]._streaming_state.previous is not None
    assert [x is None for x in a] == [y is None for y in b]
    assert _same([x for x in a if x is not None], [y for y in b if y is not None])


@pytest.mark.parametrize("tier", TIERS)
def test_nbytes_matches_tensors(tier: str, tmp_path: Path):
    modules = _modules()
    _run(modules, 0, 5)
    snap, _ = _capture(modules, tier, tmp_path)
    expected = sum(
        t.numel() * t.element_size()
        for module in modules.values()
        for t in _state_tensors(module).values()
    )
    assert snap.nbytes == expected


def test_disk_tier_writes_files(tmp_path: Path):
    modules = _modules()
    _run(modules, 0, 5)
    snap, _ = _capture(modules, "disk", tmp_path, name="sess-1")

    written = sorted(p.name for p in tmp_path.iterdir())
    expected = sorted(
        f"sess-1.{key}.{ext}" for key in modules for ext in ("safetensors", "json")
    )
    assert written == expected
    assert sorted(p.name for p in snapshot_files(snap)) == expected
    assert snap.parts is None


@pytest.mark.parametrize("name", ["../x", "a/b", "", "x" * 65, "abc\n"])
def test_disk_tier_rejects_unsafe_name(name: str, tmp_path: Path):
    modules = _modules()
    with pytest.raises(ValueError):
        _capture(modules, "disk", tmp_path / "snaps", name=name)
    assert not any(tmp_path.rglob("*"))


@pytest.mark.parametrize("tier", TIERS)
def test_restore_wrong_shape_raises(tier: str, tmp_path: Path):
    small = {"lm_gen": FakeLMGen(capacity=32)}
    big = {"lm_gen": FakeLMGen(capacity=64)}
    for module in [*small.values(), *big.values()]:
        module.streaming_forever(1)
    small["lm_gen"].step(torch.zeros(1, 8, 1, dtype=torch.long))
    snap, _ = _capture(small, tier, tmp_path)
    for i in range(3):
        big["lm_gen"].step(torch.full((1, 8, 1), i, dtype=torch.long))

    with pytest.raises(SnapshotMismatch):
        restore(big, snap)
    assert big["lm_gen"].frames_seen() == 3


def test_restore_other_module_set_raises(tmp_path: Path):
    modules = _modules()
    snap, _ = _capture(modules, "gpu", tmp_path)
    with pytest.raises(SnapshotMismatch):
        restore({"lm_gen": modules["lm_gen"]}, snap)
