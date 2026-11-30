"""Session store: expiry, eviction and cleanup of disk-tier snapshot files."""

from pathlib import Path

import pytest
import torch

from fakes import FakeLMGen
from duplexresume.session_store import SessionEntry, SessionStore, valid_session_id
from duplexresume.snapshot import capture, snapshot_files


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def _entry(tier: str = "gpu", disk_dir: Path | None = None, name: str = "s") -> SessionEntry:
    lm = FakeLMGen(capacity=8)
    lm.streaming_forever(1)
    lm.step(torch.zeros(1, 8, 1, dtype=torch.long))
    snap, _ = capture({"lm_gen": lm}, tier, fingerprint="fp", disk_dir=disk_dir, name=name)
    return SessionEntry(snapshot=snap, fingerprint="fp", frames_seen=1, saved_at=0.0)


def test_get_missing_returns_none():
    assert SessionStore().get("nope") is None


def test_expired_entry_returns_none():
    clock = FakeClock()
    store = SessionStore(ttl_s=900.0, clock=clock)
    store.put("a", _entry())
    clock.now += 899.0
    assert store.get("a") is not None
    clock.now += 2.0
    assert store.get("a") is None


def test_put_evicts_oldest_when_full():
    store = SessionStore(max_sessions=2)
    assert store.put("a", _entry()) == []
    assert store.put("b", _entry()) == []
    assert store.put("c", _entry()) == ["a"]
    assert store.get("a") is None
    assert store.get("b") is not None
    assert store.get("c") is not None


def test_put_same_id_replaces_without_evicting():
    store = SessionStore(max_sessions=2)
    store.put("a", _entry())
    store.put("b", _entry())
    newer = _entry()
    assert store.put("a", newer) == []
    assert store.get("a") is newer
    assert store.put("c", _entry()) == ["b"]  # "a" was refreshed, so "b" is now oldest


def test_evicted_disk_files_deleted(tmp_path: Path):
    store = SessionStore(max_sessions=1)
    old = _entry("disk", tmp_path, name="a")
    store.put("a", old)
    assert all(p.exists() for p in snapshot_files(old.snapshot))

    store.put("b", _entry("disk", tmp_path, name="b"))

    assert not any(p.exists() for p in snapshot_files(old.snapshot))
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "b.extra.safetensors", "b.lm_gen.json", "b.lm_gen.safetensors", "b.manifest.json"]


def test_expired_disk_files_deleted(tmp_path: Path):
    clock = FakeClock()
    store = SessionStore(ttl_s=10.0, clock=clock)
    entry = _entry("disk", tmp_path, name="a")
    store.put("a", entry)
    clock.now += 11.0
    assert store.get("a") is None
    assert not any(tmp_path.iterdir())


def test_replaced_disk_files_deleted_unless_reused(tmp_path: Path):
    store = SessionStore()
    first = _entry("disk", tmp_path, name="a1")
    store.put("a", first)
    store.put("a", _entry("gpu"))
    assert not any(tmp_path.iterdir())

    same_name = _entry("disk", tmp_path, name="a2")
    store.put("a", same_name)
    store.put("a", _entry("disk", tmp_path, name="a2"))  # same files rewritten
    assert all(p.exists() for p in snapshot_files(same_name.snapshot))


def test_pop_removes_and_returns_entry():
    store = SessionStore()
    entry = _entry()
    store.put("a", entry)
    assert store.pop("a") is entry
    assert store.get("a") is None
    assert store.pop("a") is None


@pytest.mark.parametrize("session_id", ["abc-123_X", "a", "x" * 64])
def test_valid_session_id_accepts(session_id: str):
    assert valid_session_id(session_id)


@pytest.mark.parametrize("session_id", ["../x", "a/b", "", "x" * 65, "abc\n", "a b", "é"])
def test_valid_session_id_rejects(session_id: str):
    assert not valid_session_id(session_id)
