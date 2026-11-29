"""Capture and restore PersonaPlex streaming state in three tiers: GPU, CPU and disk.

The state is flattened with PersonaPlex's own `_flatten_streaming_state` (private, but
stable at the pinned commit 16419a2) and written back with
`StreamingModule.set_streaming_state_inplace`, which copies INTO the existing state
tensors. That matters on the GPU: CUDA graphs captured those exact tensors, so replacing
them would leave the graphs reading stale memory.
"""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch
from moshi.modules.streaming import (
    StreamingModule,
    _flatten_streaming_state,
    load_streaming_state,
)
from safetensors.torch import save_file

Tier = Literal["gpu", "cpu", "disk"]
TIERS: tuple[Tier, ...] = ("gpu", "cpu", "disk")
_SAFE_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")


class SnapshotMismatch(Exception):
    """The snapshot does not fit the modules it is being restored into."""


@dataclass
class Snapshot:
    tier: Tier
    parts: dict[str, dict[str, torch.Tensor]] | None  # module -> flattened tensors; None on disk
    meta: dict[str, dict[str, Any]]  # module -> non-tensor fields (ints, None, ...)
    path: Path | None  # disk tier: file stem; files are <stem>.<module>.safetensors/.json
    nbytes: int
    rng_cpu: torch.Tensor
    rng_cuda: torch.Tensor | None
    fingerprint: str


def snapshot_files(snap: Snapshot) -> list[Path]:
    """Files a disk-tier snapshot wrote (empty for the other tiers)."""
    if snap.path is None:
        return []
    return [f for key in snap.meta for f in _disk_paths(snap.path, key)]


def capture(
    modules: Mapping[str, StreamingModule],
    tier: Tier,
    fingerprint: str,
    disk_dir: Path | None = None,
    name: str | None = None,
) -> tuple[Snapshot, float]:
    """Copy the streaming state of `modules` and the RNG state. Returns (snapshot, ms)."""
    if tier not in TIERS:
        raise ValueError(f"unknown tier: {tier!r}")
    name = uuid.uuid4().hex if name is None else name
    if not _SAFE_NAME.fullmatch(name):  # match() with $ would accept a trailing newline
        raise ValueError(f"unsafe snapshot name: {name!r}")
    if tier == "disk" and disk_dir is None:
        raise ValueError("the disk tier needs disk_dir")

    devices = _devices(modules.values())
    rng_cpu = torch.get_rng_state()
    rng_cuda = torch.cuda.get_rng_state() if torch.cuda.is_available() else None
    stem = Path(disk_dir) / name if tier == "disk" and disk_dir is not None else None
    if stem is not None:
        stem.parent.mkdir(parents=True, exist_ok=True)

    start = time.perf_counter()
    parts: dict[str, dict[str, torch.Tensor]] = {}
    meta: dict[str, dict[str, Any]] = {}
    nbytes = 0
    for key, module in modules.items():
        tensors, meta[key] = _flatten(module)
        nbytes += sum(t.numel() * t.element_size() for t in tensors.values())
        if tier == "gpu":
            parts[key] = {k: t.detach().clone() for k, t in tensors.items()}
        elif tier == "cpu":
            parts[key] = {k: t.detach().to("cpu", copy=True) for k, t in tensors.items()}
        else:
            assert stem is not None
            tensor_file, meta_file = _disk_paths(stem, key)
            save_file({k: t.detach().to("cpu") for k, t in tensors.items()}, str(tensor_file))
            meta_file.write_text(json.dumps(meta[key]), encoding="utf-8")
            _fsync(tensor_file)
            _fsync(meta_file)
    _sync(devices)
    elapsed_ms = (time.perf_counter() - start) * 1000

    snap = Snapshot(
        tier=tier,
        parts=None if tier == "disk" else parts,
        meta=meta,
        path=stem,
        nbytes=nbytes,
        rng_cpu=rng_cpu,
        rng_cuda=rng_cuda,
        fingerprint=fingerprint,
    )
    return snap, elapsed_ms


def restore(modules: Mapping[str, StreamingModule], snap: Snapshot) -> float:
    """Write `snap` back into `modules` in place, then restore the RNG. Returns ms.

    Everything is checked before any module is touched, so a SnapshotMismatch leaves the
    modules as they were. Each module is reset first: fields that were None at capture
    (Mimi's padding right after a reset) must be None again, because PersonaPlex's
    in-place restore cannot copy None into an existing tensor.
    """
    if set(modules) != set(snap.meta):
        raise SnapshotMismatch(f"modules {sorted(modules)} vs snapshot {sorted(snap.meta)}")
    devices = _devices(modules.values())

    start = time.perf_counter()
    flat: dict[str, dict[str, Any]] = {}
    for key, module in modules.items():
        if snap.tier == "disk":
            assert snap.path is not None
            tensor_file, meta_file = _disk_paths(snap.path, key)
            device = str(_device(module))
            flat[key] = load_streaming_state(str(tensor_file), str(meta_file), device=device)
        else:
            assert snap.parts is not None
            # A fresh dict per restore: PersonaPlex pops keys as it consumes them.
            flat[key] = {**snap.parts[key], **snap.meta[key]}
        _check(key, module, flat[key])

    for key, module in modules.items():
        module.reset_streaming()
        module.set_streaming_state_inplace(flat[key])
    torch.set_rng_state(snap.rng_cpu)
    if snap.rng_cuda is not None:
        torch.cuda.set_rng_state(snap.rng_cuda)
    _sync(devices)
    return (time.perf_counter() - start) * 1000


def _flatten(module: StreamingModule) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    tensors: dict[str, torch.Tensor] = {}
    meta: dict[str, Any] = {}
    _flatten_streaming_state(tensors, meta, module.get_streaming_state(), prefix="")
    return tensors, meta


def _check(key: str, module: StreamingModule, saved: Mapping[str, Any]) -> None:
    """Same fields, and same shape and dtype for every tensor present on both sides.
    A field may be a tensor on one side and None on the other (Optional padding)."""
    tensors, meta = _flatten(module)
    current = {**tensors, **meta}
    if set(current) != set(saved):
        missing = sorted(set(current) - set(saved))
        extra = sorted(set(saved) - set(current))
        raise SnapshotMismatch(f"{key}: missing {missing}, unexpected {extra}")
    for name, value in saved.items():
        now = current[name]
        if isinstance(value, torch.Tensor) and isinstance(now, torch.Tensor):
            if value.shape != now.shape or value.dtype != now.dtype:
                raise SnapshotMismatch(
                    f"{key}.{name}: snapshot {tuple(value.shape)} {value.dtype}, "
                    f"module {tuple(now.shape)} {now.dtype}"
                )
        elif isinstance(value, torch.Tensor) or isinstance(now, torch.Tensor):
            if value is not None and now is not None:
                raise SnapshotMismatch(f"{key}.{name}: tensor vs {type(value).__name__}")


def _disk_paths(stem: Path, key: str) -> tuple[Path, Path]:
    return (
        stem.with_name(f"{stem.name}.{key}.safetensors"),
        stem.with_name(f"{stem.name}.{key}.json"),
    )


def _device(module: StreamingModule) -> torch.device:
    return next(module.parameters()).device


def _devices(modules: Iterable[StreamingModule]) -> set[torch.device]:
    return {_device(m) for m in modules}


def _sync(devices: set[torch.device]) -> None:
    """Wait for queued GPU copies, so the clock measures the copy and not its launch."""
    for device in devices:
        if device.type == "cuda":
            torch.cuda.synchronize(device)


def _fsync(path: Path) -> None:
    """Make the disk-tier save time include getting the bytes to disk."""
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
