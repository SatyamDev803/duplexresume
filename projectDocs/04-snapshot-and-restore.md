# 04. Snapshot and restore internals

A snapshot is a copy of every tensor and scalar that PersonaPlex keeps between model steps: the
main transformer's KV caches and offsets, LMGen's token delay buffer, and the state of both Mimi
codecs, plus the PyTorch random number generator state. duplexresume captures it through
PersonaPlex's own streaming-state API, saves only the KV slots that hold data until the ring
cache wraps, and keeps the result in one of three tiers: GPU memory, pinned CPU memory or local
disk, optionally with the KV caches stored as float8. Restore checks everything first, then
copies the saved values *into* the live tensors, because CUDA graphs replay against those exact
buffers. This document walks through all of it in
[`../src/duplexresume/snapshot.py`](../src/duplexresume/snapshot.py) and
[`../src/duplexresume/session_store.py`](../src/duplexresume/session_store.py), explains the
exactness check in [`../scripts/smoke.py`](../scripts/smoke.py), and lists the measured sizes and
timings.

**Contents**

1. [The Snapshot object and the capture flow](#1-the-snapshot-object-and-the-capture-flow)
2. [What is captured, and through which API](#2-what-is-captured-and-through-which-api)
3. [Saving only the filled slots](#3-saving-only-the-filled-slots)
4. [Restore, in place](#4-restore-in-place)
5. [Storage tiers and the disk format](#5-storage-tiers-and-the-disk-format)
6. [The fp8 variant and why it is lossy](#6-the-fp8-variant-and-why-it-is-lossy)
7. [RNG state](#7-rng-state)
8. [The session store: limits and eviction](#8-the-session-store-limits-and-eviction)
9. [The exactness check: scripts/smoke.py](#9-the-exactness-check-scriptssmokepy)
10. [Measured sizes and timings](#10-measured-sizes-and-timings)
11. [Where the size comes from](#11-where-the-size-comes-from)
12. [Open points and disagreements](#12-open-points-and-disagreements)

Prerequisites: [01-concepts.md](01-concepts.md) (KV cache, ring, pinned prompt, CUDA graphs).
Where snapshots fit in the server: [02-architecture.md](02-architecture.md).

---

## 1. The Snapshot object and the capture flow

```python
capture(modules, tier, fingerprint, disk_dir=None, name=None, fp8=False, info=None)
    -> (Snapshot, elapsed_ms)
restore(modules, snap) -> elapsed_ms
load_snapshot(stem) -> Snapshot          # disk tier, from another process
```

`modules` is always `ModelBundle.modules()`: `{"mimi": ..., "other_mimi": ..., "lm_gen": ...}`
([`../src/duplexresume/bundle.py`](../src/duplexresume/bundle.py)). Each key is captured
separately and becomes one "part" of the snapshot.

The `Snapshot` dataclass:

| Field | Content |
|---|---|
| `tier` | `"gpu"`, `"cpu"` or `"disk"` |
| `parts` | module key to `{flattened name: tensor}`; `None` for the disk tier (the tensors are in files) |
| `meta` | module key to `{flattened name: int, float, str, bool or None}`: the non-tensor fields |
| `path` | disk tier: the file stem; otherwise `None` |
| `nbytes` | bytes stored: (trimmed) tensors plus fp8 scales; RNG state not counted |
| `full_nbytes` | bytes of the live state tensors, untrimmed, for comparison |
| `rng_cpu`, `rng_cuda` | `torch.get_rng_state()`, `torch.cuda.get_rng_state()` |
| `fingerprint` | the session's prompt fingerprint ([03-protocol.md](03-protocol.md#2-query-parameters)) |
| `fp8` | whether ring KV caches were stored as float8 |
| `trimmed` | module key to `{name: slot dimension}` for tensors saved only up to their filled slots |
| `full_shapes` | module key to `{name: full shape}` for trimmed tensors, used by the restore check |
| `scales` | module key to `{name: fp8 scale tensor}` |
| `info` | caller's JSON fields; the server passes `frames_seen` and `saved_at` |

Capture, step by step:

1. Validate the tier, and the name against `[A-Za-z0-9_-]{1,64}` (the server passes the session
   ID; otherwise a random hex UUID). The disk tier needs `disk_dir`.
2. Record the RNG states.
3. Disk tier: create the directory and **delete the old manifest first**, so a save that fails
   halfway leaves nothing that loads as a snapshot.
4. Start the clock. For each module:
   - flatten its streaming state (Section 2);
   - find its ring KV caches and how many slots each holds (Section 3);
   - for each tensor: count its full size, trim it if it is a ring cache that has not wrapped,
     convert it to fp8 if requested and it is a floating-point ring cache (Section 6), count its
     stored size;
   - copy the selected tensors to the tier: `clone()` on the GPU, a non-blocking copy into
     freshly allocated pinned host memory for `cpu`, or `safetensors.save_file` plus a JSON file
     for `disk`, each fsynced.
5. Disk tier: write `extra.safetensors` (RNG, scales) and then, last, the manifest.
6. `torch.cuda.synchronize()` on every CUDA device used, so the time covers the copies and not
   just their launch. Stop the clock.

In the server, capture runs in a worker thread right after the client's stream ends, while the
session lock is held ([02-architecture.md](02-architecture.md#5-process-and-threading-model)).

## 2. What is captured, and through which API

PersonaPlex's base class `StreamingModule` (`moshi/modules/streaming.py`) keeps a
`_streaming_state` object on every streaming submodule. duplexresume uses three pieces of that
API:

| API | Public? | Used for |
|---|---|---|
| `module.get_streaming_state()` | yes | A dict from submodule name to its state object, for the module and every streaming descendant that propagates. |
| `_flatten_streaming_state(tensors, meta, state, prefix="")` | **private** | Turns that nested structure into two flat dicts: tensors by dotted name, and non-tensor scalars by dotted name. Dataclasses are expanded with `safe_asdict`; objects with an `asdict()` method (the ring caches, `CUDAGraphed`) through that method. |
| `module.set_streaming_state_inplace(flat)` | yes | Walks the live state and, for each tensor field, does `existing.copy_(flat[name])`; for scalar fields, `setattr`. Raises if a key is missing or left over. |
| `load_streaming_state(tensor_file, json_file, device)` | yes | Loads a safetensors file and its JSON metadata into one flat dict, directly onto `device`. Used for the disk tier. |

The snapshot module's docstring notes that `_flatten_streaming_state` is private "but stable at
the pinned commit 16419a2". Using PersonaPlex's own flattening means the saved names are exactly
the names `set_streaming_state_inplace` expects back.

What the three modules hold, from reading the PersonaPlex source:

**`lm_gen` (LMGen and the main transformer)**

| State | Kind | Notes |
|---|---|---|
| LMGen `cache` | tensor `[1, 17, max_delay + 3]`, long | Token delay buffer for the 17 streams |
| LMGen `provided` | tensor, bool, same shape | Which buffered tokens were given (forced) rather than sampled |
| LMGen `initial` | tensor | Initial tokens |
| LMGen `offset` | int (meta) | Frames taken since reset, prompt included. This is `frames_seen`. |
| LMGen `graphed_main`, `graphed_embeddings`, `graphed_depth` | `CUDAGraphed` | `asdict()` returns `{}`: **nothing saved**. The graphs and their buffers stay in the live module. |
| Per attention layer, `kv_cache.cache` | tensor `[2, 1, 32, 2048, 128]`, bf16 | The KV ring. Trimmed before the wrap. |
| Per attention layer, `kv_cache.end_offset` | tensor `[1]`, long | Frames written to this ring |
| Per attention layer, `kv_cache.pinned_n` | tensor `[1]`, long | Pinned prefix length |
| Per attention layer, `kv_cache.pinned_keys` | tensor `[1, 32, max_pinned, 128]`, bf16 | Saved copy of the pinned keys at their original positions. Always saved whole. |
| Per attention layer, `offset` / `offset_cpu` | tensor / int | Position counters |
| Transformer and layer offsets | tensor / int | |

**The depth transformer is not in the snapshot.** It is excluded from the streaming tree
(`set_streaming_propagate(False)`) and only enters streaming mode inside each frame's
`depformer_step`, so it has no state between frames
([01-concepts.md](01-concepts.md#5-the-main-transformer-and-the-depth-transformer)).

**`mimi` and `other_mimi` (Mimi codecs)**

| State | Kind | Notes |
|---|---|---|
| Streaming convolution `previous` / transposed convolution `partial` | tensor or `None` | Leftover samples between calls. `None` right after a reset. |
| Encoder and decoder transformer KV caches | `RingKVCache`, capacity 250, float32 | Trimmed before their own wrap |
| Offsets | tensor / int | |
| `graphed_tr_enc`, `graphed_tr_dec` | `CUDAGraphed` | Nothing saved |

The exact dotted names depend on PersonaPlex's module tree; the restore check (Section 4) compares
them against the live modules, so a snapshot taken from a different model layout is refused rather
than half-applied.

## 3. Saving only the filled slots

A ring KV cache writes frame *i* into slot *i mod capacity* and counts frames in `end_offset`.
Until the ring wraps, slots `[0, end_offset)` hold data and every slot at or above `end_offset`
is **masked** during attention: both `RingKVCache.complete` and `PinnedRingKVCache.complete` give
such slots position `-1`, and attention ignores position `-1`
([01-concepts.md](01-concepts.md#7-the-2048-position-ring-the-pinned-prompt-and-the-wrap)).
Their contents never affect the output.

`_rings(module)` finds ring caches without hard-coding class names: any object inside a state
that has a `cache` tensor, an `end_offset` tensor and an integer `capacity` (this matches
`RingKVCache` and `PinnedRingKVCache`). For each, it finds the tensor dimension whose size equals
`capacity`. If exactly one dimension matches, it records
`_Ring(dim, filled=min(end_offset.max(), capacity), capacity)` under the flattened name
`<state>.<field>.cache`. If more than one dimension matches, the case is ambiguous and the
tensor is saved whole.

At capture, a ring with `filled < capacity` is saved as `tensor.narrow(dim, 0, filled)`, its full
shape goes into `full_shapes`, and its slot dimension into `trimmed`. A ring with
`filled == capacity` (wrapped) is saved whole.

At restore, the saved slots go back into slots `[0, filled)` of the live tensor. Slots from
`filled` on keep whatever the previous session left there. That is safe because the restored
`end_offset` masks them exactly as before the save.

The effect on size: a snapshot grows with the conversation and stops growing at the wrap. The
paper reports 218 MiB after 50 frames, 630 MiB after 942 frames and 1183 MiB once the ring is
full ([paper](../paper/duplexresume.pdf), Section 3.1). Section 11 shows where those numbers
come from.

Only the cache tensor is trimmed. `pinned_keys` is sized by `--max-pinned-frames`, not by the
conversation, and is always saved in full.

## 4. Restore, in place

`restore(modules, snap)` does its work in two passes, so that **nothing is touched until
everything has been checked**. A `SnapshotMismatch` leaves the modules as they were.

**Pass 1: gather and check, for every module.**

1. The set of module keys must equal the snapshot's.
2. Build the flat dict to restore:
   - disk tier: `load_streaming_state(tensor_file, json_file, device=module's device)`;
   - gpu and cpu tiers: a **fresh** dict per restore (PersonaPlex pops keys as it consumes them),
     with every tensor staged onto the module's device by `t.to(device, non_blocking=True)`. For
     the cpu tier this is a host-to-device copy from pinned memory, which can run asynchronously.
3. `_check`: the live module's flattened names must equal the saved names exactly. For every name
   that is a tensor on both sides, the shape must match (a trimmed tensor is compared by its
   recorded **full** shape, so a ring of another capacity is rejected), and the dtype must match
   (or be float8 for an fp8-stored cache). A field may be a tensor on one side and `None` on the
   other, which happens with Mimi's optional conv padding.

**Pass 2: write, for every module.**

1. `module.reset_streaming()`. The reason is in the docstring: fields that were `None` at capture
   must be `None` again, because PersonaPlex's in-place restore "cannot copy None into an existing
   tensor". After a reset, PersonaPlex's own `reset()` methods have set those fields back to
   `None` (and zeroed offsets).
2. `_write_partial` for trimmed or fp8 tensors: duplexresume writes these itself. It dequantizes
   fp8 data if needed (`saved.float() * scale / 448`, cast to the live dtype), narrows the live
   tensor to the saved slot count if trimmed, and does `target.copy_(saved)`. It then puts the
   **live tensor itself** into the flat dict under that name, so PersonaPlex's later copy is a
   copy onto itself.
3. `module.set_streaming_state_inplace(flat)`: PersonaPlex copies every other tensor into its live
   counterpart with `copy_`, sets scalar fields, and raises if anything is left unconsumed.

**Then:** restore the CPU and CUDA RNG states (Section 7), synchronize the CUDA devices, return
the elapsed milliseconds. The server reports that value as `restore_ms`.

### Why in place

CUDA graphs record fixed memory addresses. LMGen's `CUDAGraphed` step functions and Mimi's graphed
transformers read and write the existing KV caches, offsets and token buffers at those addresses
on every replay. PersonaPlex also offers `set_streaming_state`, which replaces the state objects;
after that, the graphs would keep reading the old tensors. With in-place copies the graphs see the
restored values on the next replay, and nothing needs to be re-captured. The smoke test checks
this with graphs on and off (Section 9). See also
[01-concepts.md](01-concepts.md#8-cuda-graphs-and-why-restore-must-be-in-place).

## 5. Storage tiers and the disk format

| | `gpu` | `cpu` | `disk` |
|---|---|---|---|
| Capture copy | `t.clone(memory_format=contiguous)` on the same device | `_to_host`: allocate `torch.empty(..., pin_memory=True)` and `copy_(t, non_blocking=True)` | `save_file({k: t.contiguous().cpu()})` per module, plus a JSON file of scalars; each file fsynced |
| Held during the gap in | GPU memory | Pinned (page-locked) host RAM | Files in `--snapshot-dir`; the `Snapshot` in memory holds only `meta`, RNG and scales |
| Restore copy | Device to device | Non-blocking host to device from pinned memory | `load_streaming_state` onto the device |
| Survives a server restart | No | No | Yes (cold load, Section 8) |
| Exact | Yes | Yes | Yes |

**Why pinned memory.** A copy between GPU and ordinary (pageable) host memory goes through a
staging buffer. Page-locked memory can be read and written by the GPU's copy engine directly, and
`non_blocking=True` copies from it can overlap with other work. The snapshot module uses pinned
memory for the cpu tier at capture, and non-blocking staging at restore (module docstring).

**The disk format.** For a session ID `S` in snapshot directory `D`, a disk-tier save writes:

```
D/S.mimi.safetensors          tensors of mimi            (trimmed / fp8 as applicable)
D/S.mimi.json                 non-tensor fields of mimi
D/S.other_mimi.safetensors
D/S.other_mimi.json
D/S.lm_gen.safetensors
D/S.lm_gen.json
D/S.extra.safetensors         rng_cpu, rng_cuda, and scale/<module>/<name> for fp8 scales
D/S.manifest.json             written last
```

The per-module pair is exactly what PersonaPlex's own `save_streaming_state` writes, so
`load_streaming_state` can read it. The manifest (`version: 1`) records:

```json
{
  "version": 1,
  "fingerprint": "<sha256 hex>",
  "modules": ["mimi", "other_mimi", "lm_gen"],
  "nbytes": "<int>",
  "full_nbytes": "<int>",
  "fp8": false,
  "trimmed": {"lm_gen": {"<name>.kv_cache.cache": 3, "...": 3}, "...": {}},
  "full_shapes": {"lm_gen": {"<name>.kv_cache.cache": [2, 1, 32, 2048, 128]}, "...": {}},
  "info": {"frames_seen": "<int>", "saved_at": "<unix time>"}
}
```

(Values in `<...>` are placeholders. The slot dimension of a `[2, B, H, T, D]` cache is 3.)

Crash safety, from the code:

- Before saving under a name that already exists, the old manifest is deleted. The other files are
  then rewritten in place.
- Every data file is fsynced. The manifest is written to `S.manifest.tmp`, fsynced, then moved
  into place with `os.replace` (atomic on POSIX).
- `load_snapshot` starts by reading the manifest. No manifest means `FileNotFoundError`, which the
  server treats as "no session". A half-finished save is therefore never found.
- When deleting a disk snapshot, `snapshot_files` lists the manifest **first**, "so deleting in
  this order never leaves a findable, half-deleted snapshot".
- If a save fails, the server drops the session's previous entry and its files too, since the
  in-place rewrite may have damaged them (`_save`).

Timing of the disk tier includes the fsyncs (`_fsync`: "Make the disk-tier save time include
getting the bytes to disk"). The README warns that a disk restore right after a save may be
served from the operating system's page cache, so it can look faster than a cold read.

**Cold load.** After a server restart the store is empty. On `resume=restore` for an unknown ID,
the server calls `load_snapshot(snapshot_dir / session_id)` (`_load_cold`). It rejects the
snapshot if `time.time() - info.saved_at` exceeds the store's TTL. A cold-loaded entry is used for
this one restore and is not inserted into the store; the session's next save puts a fresh entry
there. The event reports `source: "disk-cold"`.

## 6. The fp8 variant and why it is lossy

With `precision=fp8` (snapshot `fp8=True`), floating-point **ring KV cache** tensors are stored as
`torch.float8_e4m3fn`. Everything else, including `pinned_keys`, offsets, token buffers and Mimi's
conv leftovers, is always saved exactly.

Quantization (`_to_fp8`):

```
amax  = max(|x|) over the slot dimension and everything after it, at least 1e-12
q     = (x / amax * 448).to(float8_e4m3fn)          # 448 = largest finite e4m3 value
store q and amax
```

For a `[2, B, H, T, D]` cache with the slot dimension at index 3, `amax` has shape
`[2, B, H, 1, 1]`: one scale per key/value, per batch item, **per head**. Dequantization on
restore is `q.float() * amax / 448`, cast back to the live dtype.

Bytes: a bf16 cache halves (2 bytes to 1); Mimi's float32 caches shrink to a quarter (Section 11).
The scales are counted in `nbytes`.

**Why it is lossy.** e4m3 has 3 mantissa bits, so each value is rounded to one of a few steps
between powers of two. The restored keys and values are close to, but not equal to, the originals.
The next steps then compute slightly different attention outputs and slightly different logits.
Because tokens are **sampled**, even a tiny change in a probability can flip a sampled token, and
from that point the two runs diverge. The smoke test shows the result: with fp8, 1 of 20 next steps
matched after 50 frames, and 0 of 20 after the ring had wrapped (Section 10). The README and paper
call this tier "lossy"; the paper's recall numbers for it are in [06-results.md](06-results.md).

The `precision` parameter applies to any tier in the code. Only the `cpu` tier with fp8
(`restore-cpu-fp8`) was measured.

## 7. RNG state

**What the code does:** `capture` records `torch.get_rng_state()` and, when CUDA is available,
`torch.cuda.get_rng_state()` (the current CUDA device). `restore` sets both back after the tensors
are written. For the disk tier they are stored in `S.extra.safetensors` as `rng_cpu` and
`rng_cuda`. So **the RNG state is part of the snapshot and is restored**.

Why it matters: PersonaPlex samples every text and audio token (temperature and top-k, see
[01-concepts.md](01-concepts.md#5-the-main-transformer-and-the-depth-transformer)). Two runs from
the same model state produce the same tokens only if they also draw the same random numbers. The
repo's fake-model test `test_fake_lmgen_output_needs_both_state_and_rng`
(`../tests/test_fakes.py`) asserts exactly that: restoring the state without the RNG, or the RNG
without the state, changes the output. The smoke test's token-for-token equality (Section 9)
depends on it as well, since steps are sampled before and after the restore.

Two related facts from PersonaPlex's `LMGen` docstring: with `prefill_system_prompt=True` (which
`models.py` sets) the system prompt "no longer consumes random numbers"; and in the server, a
fresh session reseeds all RNGs when the client sends a `seed`.

**Note.** Both RNG states are captured and restored (the paper, Section 3.2, says the same). A restored session's output can still differ from an uninterrupted session's, because the input around the drop differs: the last few audio frames before the disconnect are not delivered, and the user's audio resumes after the gap.

## 8. The session store: limits and eviction

`SessionStore(max_sessions=4, ttl_s=900.0, clock=time.monotonic)`; the CLI sets both from
`--max-sessions` and `--session-ttl-s`. Internally an `OrderedDict` of
`session_id -> (SessionEntry, time stored)`, oldest first.

| Operation | Behaviour |
|---|---|
| `put(id, entry)` | First drops all expired entries. If `id` already has an entry, removes it and deletes its files, **except** files the new snapshot also uses (a disk re-save under the same name reuses the file names). Then, while the store is full, evicts the **oldest stored** entry and deletes its files. Inserts the new entry as newest. Returns the IDs removed for room or expiry (logged as `removed_sessions`). |
| `get(id)` | Drops expired entries, returns the entry or `None`. Does **not** refresh its age or move it in the order. |
| `pop(id)` | Drops expired entries, removes the entry and deletes its files. Used after a failed save. |
| Expiry | An entry expires when `clock() - stored > ttl_s`, using a monotonic clock. Checked lazily on every operation. |

Notes:

- Eviction is by **save time**, not by last use. A session that keeps reconnecting is re-saved each
  time it ends, which moves it to the newest position.
- The limit counts **sessions, not bytes**. At full ring, each exact snapshot is about 1183 MiB
  (Section 10); four `gpu`-tier snapshots would hold that much GPU memory each. No memory check is
  done before saving.
- The store deletes a disk snapshot's files whenever its entry leaves ("the snapshot directory
  never holds sessions the store has forgotten"). Files left by a **previous** process are not in
  the store; they are only found by the cold-load path and are subject to the TTL measured from
  their `saved_at` wall-clock time. Nothing in the code deletes expired files left by an earlier
  process.

## 9. The exactness check: scripts/smoke.py

The smoke test answers one question: after a restore, does the model produce **exactly** the
tokens it would have produced without the save? It runs on the real model, without the server.

For each case `(tier, fp8, frames_before)`:

1. `seed_all(1)`; load the voice prompt (`NATF2.pt` by default) and a fixed Northwind Robotics
   interviewer role; reset all modules; prefill the system prompt; reset `mimi`.
2. Step `frames_before` frames of audio (the rendered interview if given with `--audio`, otherwise
   a synthetic tone).
3. `capture(...)` to the tier.
4. Step the next 20 frames, collecting the token tensors: **run A**.
5. `restore(...)`.
6. Step the **same** 20 frames again: **run B**.
7. Compare A and B step by step with `torch.equal` on the full token output (text plus all audio
   codebooks). Record `equal`, `matching_steps`, sizes and timings.

Cases: `gpu`, `cpu`, `disk` and `cpu`+fp8 after 50 frames; then `cpu` and `cpu`+fp8 after 2100
frames (`--wrap-steps`), which is past the 2048-slot ring's wrap, so the full wrapped ring is saved
and restored. Exact tiers must give `equal: true`. If any exact case fails, the script also runs
two fresh, identically seeded runs without any restore (`determinism_without_restore`) to tell a
restore bug from nondeterministic GPU kernels. In the recorded results every exact case passed, so
that field is absent.

The Modal `smoke` function runs the script twice: with CUDA graphs (`graphs.json`) and with
`NO_CUDA_GRAPH=1` (`no-graphs.json`). The second run checks that restore is exact both when the
model replays graphs and when it runs eagerly. The same function then runs one scripted
`restore-gpu` session at pace 1 and at a faster pace to see whether the experiments could run
faster than real time (`pace_check.txt`); see [05-experiments.md](05-experiments.md) and
[07-reproduce.md](07-reproduce.md).

## 10. Measured sizes and timings

All values below are copied from `../results-summary/smoke/graphs.json`,
`../results-summary/smoke/no-graphs.json` and the [paper](../paper/duplexresume.pdf). Hardware:
NVIDIA A100-SXM4-40GB on Modal, PyTorch 2.4.1+cu121, CUDA 12.1, PersonaPlex commit
`16419a2ef7b98611f58c9df07477d00e5ad61d5f` (`env` in the JSON files).

### Exactness, size and time per tier (smoke test)

| Tier | fp8 | Frames before save | Matching steps | Snapshot MiB | Full state MiB | Save ms (graphs) | Restore ms (graphs) | Save ms (no graphs) | Restore ms (no graphs) |
|---|---|---|---|---|---|---|---|---|---|
| gpu | no | 50 | 20/20 | 218.19 | 1183.44 | 36.8 | 24.2 | 72.6 | 23.3 |
| cpu | no | 50 | 20/20 | 218.19 | 1183.44 | 442.0 | 31.3 | 726.7 | 29.7 |
| disk | no | 50 | 20/20 | 218.19 | 1183.44 | 615.2 | 147.5 | 594.8 | 146.3 |
| cpu | yes | 50 | 1/20 | 170.07 | 1183.44 | 45.6 | 34.1 | 327.7 | 32.2 |
| cpu | no | 2100 (wrapped) | 20/20 | 1183.44 | 1183.44 | 447.7 | 211.1 | 671.5 | 125.8 |
| cpu | yes | 2100 (wrapped) | 0/20 | 648.01 | 1183.44 | 95.9 | 92.9 | 137.0 | 80.5 |

Matching steps were the same with and without CUDA graphs. Other values in the same files: peak
GPU memory 18.70 GiB (graphs) and 18.69 GiB (no graphs); model step p50/p95 57.6/62.2 ms with
graphs and 318.0/373.0 ms without.

### From the experiments (paper)

| Quantity | Value | Source in the paper |
|---|---|---|
| Snapshot after 942 frames (disconnect at 65.75 s) | 630 MiB exact, 371 MiB fp8 | Section 3.1; Appendix A, Table A1 |
| Snapshot at the 206.5 s disconnect (ring full) | 1183 MiB exact, 648 MiB fp8 | Appendix A, Table A1; Section 5.2 |
| GPU restore, median | 15.7 ms | Section 5.2 |
| Reconnect (client reconnect to handshake), median | restore GPU 31, CPU 59, CPU fp8 62, disk 168; fresh 326; text replay 677 ms | Figure 1 |
| Reconnect maxima | 47, 68, 64, 197, 486 and 825 ms (same order) | Figure 1 caption |
| GPU cost per thousand reconnects | about $0.02 with GPU restore, $0.39 with text replay | Section 5.2 |

The single scripted smoke session (`../results-summary/smoke/pace_check.txt`) reports, for
`restore-gpu` at 60 s: restore 22.6 ms, reconnect 40.4 ms, snapshot 629.9 MiB.

### Reading the numbers

- **Exact tiers are exact,** including a wrapped ring and with CUDA graphs on.
- **GPU is fastest both ways.** Saving to pinned CPU memory took 442 ms at 50 frames; restoring from
  it took 31 ms. The asymmetry is not explained by the code. One visible difference is that capture
  allocates fresh pinned host buffers on every save (`_to_host`), while restore only copies into
  existing GPU tensors; the fp8 cpu save, which allocates smaller buffers after an on-GPU
  quantization, was much faster (46 ms). This was not investigated further, so treat the cause as
  open.
- **Disk restore at 147 ms** may be helped by the page cache (README "Limits").
- **fp8 is not exact** (1/20 and 0/20) and saves less than half: 170 vs 218 MiB at 50 frames, 648 vs
  1183 MiB at full ring. Section 11 explains why it is not exactly half.
- **The full state is 1183.44 MiB regardless of conversation length;** trimming makes early
  snapshots much smaller (218 MiB at 50 frames).

## 11. Where the size comes from

This section is a **derivation from the configuration** in `moshi/models/loaders.py` and the cache
shapes in `moshi/modules/transformer.py`, not a measurement. It is included because it reproduces
every measured size above to within about 1 MiB, which is a useful check on the understanding.

| Component | Shape and dtype | Size |
|---|---|---|
| LM ring KV, per frame | 32 layers × `[2, 1, 32, 1, 128]` × 2 B (bf16) | 0.5 MiB per frame |
| LM ring KV, full | × 2048 frames | 1024 MiB |
| LM `pinned_keys` | 32 layers × `[1, 32, 512, 128]` × 2 B, with `--max-pinned-frames 512` | 128 MiB, always saved whole |
| Mimi transformer KV, full | 2 codecs × (encoder + decoder) × 8 layers × `[2, 1, 8, 250, 64]` × 4 B (float32) | about 31.25 MiB |
| Everything else (offsets, token buffers, conv leftovers) | | small |

So, approximately:

```
exact snapshot  ≈ 128 + 0.5 × (LM frames filled) + Mimi
fp8 snapshot    ≈ 128 + 0.25 × (LM frames filled) + Mimi / 4      (pinned_keys stay bf16)
```

Checks against the measurements:

| Case | Derived | Measured |
|---|---|---|
| Full ring, exact | 128 + 1024 + 31.25 ≈ 1183.3 | 1183.44 MiB |
| Full ring, fp8 | 128 + 512 + 7.8 ≈ 647.8 | 648.01 MiB |
| 942 frames, exact (Mimi rings already wrapped) | 128 + 471 + 31.25 ≈ 630.3 | 630 MiB (paper) |
| 942 frames, fp8 | 128 + 235.5 + 7.8 ≈ 371.3 | 371 MiB (paper) |

Two consequences follow from the derivation:

- `pinned_keys` is a fixed cost set by `--max-pinned-frames`, not by the prompt's actual length. A
  larger cap (the cap sweep uses 768 and 1024, see [05-experiments.md](05-experiments.md)) makes
  every snapshot larger by a proportional amount. This was not measured in the smoke results.
- fp8 cannot halve the snapshot because the 128 MiB pinned-key copy is never quantized (it is not a
  ring `cache` tensor), while Mimi's float32 caches shrink by four.

## 12. Open points and disagreements

| Topic | Code | Paper / README | Note |
|---|---|---|---|
| `restore-disk-newproc` | Implemented: disk snapshot, server restart, cold load | README lists it as experiment 3; paper Section 7 lists restarting the server during the gap as "not measured" | No results for it in `results-summary/`. |
| CPU save vs restore time | | | 442 ms save vs 31 ms restore at 50 frames; cause not established (Section 10). |
| Unhandled restore errors | `SnapshotMismatch` and bad manifests are not caught in the server | | See [02-architecture.md](02-architecture.md#9-known-gaps-in-the-code). |
