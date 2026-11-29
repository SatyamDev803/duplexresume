"""Capture and restore PersonaPlex streaming state in three tiers: GPU, CPU and disk.

The state is flattened with PersonaPlex's own `_flatten_streaming_state` (private, but
stable at the pinned commit 16419a2) and written back with
`StreamingModule.set_streaming_state_inplace`, which copies INTO the existing state
tensors. That matters on the GPU: CUDA graphs captured those exact tensors, so replacing
them would leave the graphs reading stale memory.

Three things keep the copies small and fast:
- Ring KV caches (RingKVCache and PinnedRingKVCache) treat slots [0, end_offset) as valid
  until the ring wraps, and mask the rest. Before the wrap only those slots are saved;
  on restore they go back into the same slots and the stale remainder stays masked.
- The CPU tier copies into pinned (page-locked) host memory, and restores stage every
  tensor onto the GPU with non-blocking copies before writing them in place.
- Optionally (fp8=True) the KV caches are stored as float8 e4m3 with one scale per head:
  half the bytes, lossy. Every other tensor is always saved exactly.
"""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Literal

import torch
from moshi.modules.streaming import (
    StreamingModule,
    _flatten_streaming_state,
    load_streaming_state,
)
from safetensors.torch import load_file, save_file

Tier = Literal["gpu", "cpu", "disk"]
TIERS: tuple[Tier, ...] = ("gpu", "cpu", "disk")
_SAFE_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")
_FP8 = torch.float8_e4m3fn
_FP8_MAX = 448.0  # largest finite float8 e4m3 value


class SnapshotMismatch(Exception):
    """The snapshot does not fit the modules it is being restored into."""


@dataclass
class Snapshot:
    tier: Tier
    parts: dict[str, dict[str, torch.Tensor]] | None  # module -> flattened tensors; None on disk
    meta: dict[str, dict[str, Any]]  # module -> non-tensor fields (ints, None, ...)
    path: Path | None  # disk tier: file stem; files are <stem>.<module>.safetensors/.json
    nbytes: int  # bytes stored (scales included)
    rng_cpu: torch.Tensor
    rng_cuda: torch.Tensor | None
    fingerprint: str
    full_nbytes: int = 0  # bytes of the live state tensors, for comparison
    fp8: bool = False
    trimmed: dict[str, dict[str, int]] = field(default_factory=dict)  # module -> key -> dim
    full_shapes: dict[str, dict[str, tuple[int, ...]]] = field(default_factory=dict)  # trimmed keys
    scales: dict[str, dict[str, torch.Tensor]] = field(default_factory=dict)  # fp8 scales
    info: dict[str, Any] = field(default_factory=dict)  # caller's JSON fields (frames_seen, ...)


@dataclass(frozen=True)
class _Ring:
    dim: int  # the slot dimension of the cache tensor
    filled: int  # valid slots: min(end_offset, capacity)
    capacity: int


def snapshot_files(snap: Snapshot) -> list[Path]:
    """Files a disk-tier snapshot wrote (empty for the other tiers)."""
    if snap.path is None:
        return []
    # Manifest first: deleting in this order never leaves a findable, half-deleted snapshot.
    files = [f for key in snap.meta for f in _disk_paths(snap.path, key)]
    return [_manifest_path(snap.path), *files, _extra_path(snap.path)]


def capture(
    modules: Mapping[str, StreamingModule],
    tier: Tier,
    fingerprint: str,
    disk_dir: Path | None = None,
    name: str | None = None,
    fp8: bool = False,
    info: dict[str, Any] | None = None,
) -> tuple[Snapshot, float]:
    """Copy the streaming state of `modules` and the RNG state. Returns (snapshot, ms).

    The disk tier is self-describing: besides one tensor file and one JSON file per module
    it writes `<stem>.extra.safetensors` (RNG state, fp8 scales) and, last,
    `<stem>.manifest.json`, so another process can rebuild the snapshot (load_snapshot).
    """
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
        # Saving again under the same name rewrites the files in place: drop the manifest
        # first, so a save that fails halfway leaves nothing that loads as a snapshot.
        _manifest_path(stem).unlink(missing_ok=True)

    start = time.perf_counter()
    parts: dict[str, dict[str, torch.Tensor]] = {}
    meta: dict[str, dict[str, Any]] = {}
    trimmed: dict[str, dict[str, int]] = {}
    full_shapes: dict[str, dict[str, tuple[int, ...]]] = {}
    scales: dict[str, dict[str, torch.Tensor]] = {}
    nbytes = full_nbytes = 0
    for key, module in modules.items():
        tensors, meta[key] = _flatten(module)
        rings = _rings(module)
        trimmed[key], full_shapes[key], scales[key] = {}, {}, {}
        selected: dict[str, torch.Tensor] = {}
        for name_, tensor in tensors.items():
            full_nbytes += _bytes(tensor)
            tensor = tensor.detach()
            ring = rings.get(name_)
            if ring is not None and ring.filled < ring.capacity:
                full_shapes[key][name_] = tuple(tensor.shape)
                tensor = tensor.narrow(ring.dim, 0, ring.filled)
                trimmed[key][name_] = ring.dim
            if fp8 and ring is not None and tensor.is_floating_point() and tensor.numel() > 0:
                tensor, scale = _to_fp8(tensor, ring.dim)
                scales[key][name_] = scale if tier == "gpu" else scale.cpu()
                nbytes += _bytes(scale)
            selected[name_] = tensor
            nbytes += _bytes(tensor)

        if tier == "gpu":
            parts[key] = {k: t.clone(memory_format=torch.contiguous_format) for k, t in selected.items()}
        elif tier == "cpu":
            parts[key] = {k: _to_host(t) for k, t in selected.items()}
        else:
            assert stem is not None
            tensor_file, meta_file = _disk_paths(stem, key)
            save_file({k: t.contiguous().cpu() for k, t in selected.items()}, str(tensor_file))
            meta_file.write_text(json.dumps(meta[key]), encoding="utf-8")
            _fsync(tensor_file)
            _fsync(meta_file)
    if stem is not None:
        _write_extra_and_manifest(
            stem, rng_cpu, rng_cuda, scales,
            {
                "version": 1,
                "fingerprint": fingerprint,
                "modules": list(meta),
                "nbytes": nbytes,
                "full_nbytes": full_nbytes,
                "fp8": fp8,
                "trimmed": trimmed,
                "full_shapes": {k: {n: list(v) for n, v in d.items()} for k, d in full_shapes.items()},
                "info": info or {},
            },
        )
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
        full_nbytes=full_nbytes,
        fp8=fp8,
        trimmed=trimmed,
        full_shapes=full_shapes,
        scales=scales,
        info=dict(info or {}),
    )
    return snap, elapsed_ms


def load_snapshot(stem: Path) -> Snapshot:
    """Rebuild a disk-tier snapshot from its files (e.g. in a new process). The manifest
    is written last, so a snapshot whose save did not finish is not found."""
    stem = Path(stem)
    manifest = json.loads(_manifest_path(stem).read_text(encoding="utf-8"))
    if manifest.get("version") != 1:
        raise ValueError(f"{stem}: unknown snapshot manifest version {manifest.get('version')!r}")
    extra = load_file(str(_extra_path(stem)))
    meta = {key: json.loads(_disk_paths(stem, key)[1].read_text(encoding="utf-8")) for key in manifest["modules"]}
    scales: dict[str, dict[str, torch.Tensor]] = {key: {} for key in manifest["modules"]}
    for name_, tensor in extra.items():
        if name_.startswith("scale/"):
            _, key, tensor_key = name_.split("/", 2)
            scales[key][tensor_key] = tensor
    return Snapshot(
        tier="disk",
        parts=None,
        meta=meta,
        path=stem,
        nbytes=int(manifest["nbytes"]),
        rng_cpu=extra["rng_cpu"],
        rng_cuda=extra.get("rng_cuda"),
        fingerprint=str(manifest["fingerprint"]),
        full_nbytes=int(manifest["full_nbytes"]),
        fp8=bool(manifest["fp8"]),
        trimmed={k: {n: int(d) for n, d in v.items()} for k, v in manifest["trimmed"].items()},
        full_shapes={k: {n: tuple(v) for n, v in d.items()} for k, d in manifest["full_shapes"].items()},
        scales=scales,
        info=dict(manifest["info"]),
    )


def _write_extra_and_manifest(
    stem: Path,
    rng_cpu: torch.Tensor,
    rng_cuda: torch.Tensor | None,
    scales: dict[str, dict[str, torch.Tensor]],
    manifest: dict[str, Any],
) -> None:
    extra = {"rng_cpu": rng_cpu}
    if rng_cuda is not None:
        extra["rng_cuda"] = rng_cuda
    for key, by_name in scales.items():
        for name_, scale in by_name.items():
            extra[f"scale/{key}/{name_}"] = scale.detach().contiguous().cpu()
    save_file(extra, str(_extra_path(stem)))
    _fsync(_extra_path(stem))
    tmp = _manifest_path(stem).with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest), encoding="utf-8")
    _fsync(tmp)
    os.replace(tmp, _manifest_path(stem))


def _manifest_path(stem: Path) -> Path:
    return stem.with_name(f"{stem.name}.manifest.json")


def _extra_path(stem: Path) -> Path:
    return stem.with_name(f"{stem.name}.extra.safetensors")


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
        device = _device(module)
        if snap.tier == "disk":
            assert snap.path is not None
            tensor_file, meta_file = _disk_paths(snap.path, key)
            flat[key] = load_streaming_state(str(tensor_file), str(meta_file), device=str(device))
        else:
            assert snap.parts is not None
            # A fresh dict per restore (PersonaPlex pops keys); host tensors are staged onto
            # the module's device with non-blocking copies (from pinned memory on the GPU).
            staged = {k: t.to(device, non_blocking=True) for k, t in snap.parts[key].items()}
            flat[key] = {**staged, **snap.meta[key]}
        _check(key, module, flat[key], snap.full_shapes.get(key, {}), snap.scales.get(key, {}))

    for key, module in modules.items():
        module.reset_streaming()
        _write_partial(module, flat[key], snap.trimmed.get(key, {}), snap.scales.get(key, {}))
        module.set_streaming_state_inplace(flat[key])
    torch.set_rng_state(snap.rng_cpu)
    if snap.rng_cuda is not None:
        torch.cuda.set_rng_state(snap.rng_cuda)
    _sync(devices)
    return (time.perf_counter() - start) * 1000


def _write_partial(
    module: StreamingModule,
    flat: dict[str, Any],
    trimmed: Mapping[str, int],
    scales: Mapping[str, torch.Tensor],
) -> None:
    """Write trimmed or fp8 entries into the live tensors ourselves, then hand PersonaPlex
    the live tensor itself for those keys (its copy is then a no-op onto itself)."""
    special = set(trimmed) | set(scales)
    if not special:
        return
    live, _ = _flatten(module)
    for key in special:
        target = live[key]
        saved = flat[key].to(target.device, non_blocking=True)
        if key in scales:
            scale = scales[key].to(target.device, non_blocking=True)
            saved = (saved.float() * scale / _FP8_MAX).to(target.dtype)
        if key in trimmed:
            target = target.narrow(trimmed[key], 0, saved.shape[trimmed[key]])
        target.copy_(saved)
        flat[key] = live[key]


def _flatten(module: StreamingModule) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    tensors: dict[str, torch.Tensor] = {}
    meta: dict[str, Any] = {}
    _flatten_streaming_state(tensors, meta, module.get_streaming_state(), prefix="")
    return tensors, meta


def _rings(module: StreamingModule) -> dict[str, _Ring]:
    """Flattened keys of ring KV cache tensors: objects in a state with `capacity`, a
    `cache` tensor and an `end_offset` tensor (RingKVCache, PinnedRingKVCache)."""
    found: dict[str, _Ring] = {}
    for name, state in module.get_streaming_state().items():
        if state is None or not is_dataclass(state):
            continue
        for f in fields(state):
            obj = getattr(state, f.name)
            cache = getattr(obj, "cache", None)
            end = getattr(obj, "end_offset", None)
            capacity = getattr(obj, "capacity", None)
            if not (isinstance(cache, torch.Tensor) and isinstance(end, torch.Tensor) and isinstance(capacity, int)):
                continue
            dims = [i for i, n in enumerate(cache.shape) if n == capacity]
            if len(dims) == 1:  # otherwise ambiguous: save the whole tensor
                filled = min(int(end.max().item()), capacity)
                found[f"{name}.{f.name}.cache"] = _Ring(dims[0], filled, capacity)
    return found


def _to_fp8(tensor: torch.Tensor, slot_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    """float8 e4m3 with one scale per leading index (per head for a [2, B, H, T, D] cache)."""
    reduce = tuple(range(slot_dim, tensor.dim()))
    amax = tensor.float().abs().amax(dim=reduce, keepdim=True).clamp(min=1e-12)
    return (tensor.float() / amax * _FP8_MAX).to(_FP8), amax


def _check(
    key: str,
    module: StreamingModule,
    saved: Mapping[str, Any],
    full_shapes: Mapping[str, tuple[int, ...]],
    scales: Mapping[str, torch.Tensor],
) -> None:
    """Same fields, and same shape and dtype for every tensor present on both sides (a
    trimmed cache is compared by the full shape it had at capture, so a ring of another
    capacity is rejected; an fp8 cache has its own dtype). A field may be a tensor on one side and None on the other (Optional padding)."""
    tensors, meta = _flatten(module)
    current = {**tensors, **meta}
    if set(current) != set(saved):
        missing = sorted(set(current) - set(saved))
        extra = sorted(set(saved) - set(current))
        raise SnapshotMismatch(f"{key}: missing {missing}, unexpected {extra}")
    for name, value in saved.items():
        now = current[name]
        if isinstance(value, torch.Tensor) and isinstance(now, torch.Tensor):
            expected = full_shapes.get(name, tuple(value.shape))
            shape_ok = expected == tuple(now.shape)
            dtype_ok = value.dtype == now.dtype or (name in scales and value.dtype == _FP8)
            if not (shape_ok and dtype_ok):
                raise SnapshotMismatch(
                    f"{key}.{name}: snapshot {tuple(value.shape)} {value.dtype}, "
                    f"module {tuple(now.shape)} {now.dtype}"
                )
        elif isinstance(value, torch.Tensor) or isinstance(now, torch.Tensor):
            if value is not None and now is not None:
                raise SnapshotMismatch(f"{key}.{name}: tensor vs {type(value).__name__}")


def _to_host(tensor: torch.Tensor) -> torch.Tensor:
    """Copy to CPU; from the GPU into pinned memory with a non-blocking copy."""
    if tensor.is_cuda:
        host = torch.empty(tensor.shape, dtype=tensor.dtype, device="cpu", pin_memory=True)
        host.copy_(tensor, non_blocking=True)
        return host
    return tensor.to("cpu", copy=True, memory_format=torch.contiguous_format)


def _bytes(tensor: torch.Tensor) -> int:
    return tensor.numel() * tensor.element_size()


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
