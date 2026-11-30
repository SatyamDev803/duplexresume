# 08. Code tour

This is a guided walk through every file in duplexresume. The project saves the full streaming state of NVIDIA PersonaPlex 7B (a full-duplex speech model built on Kyutai Moshi) when a client's connection drops, and writes it back into the running model when the same session reconnects. A scripted, fictional job interview drives the model, and an experiment runner compares that restore against re-sending a text summary and against a fresh session. The tour goes module by module through `src/duplexresume/`, then the scripts, the Modal app, the experiment configs, `pyproject.toml` and the test suite. For each file it gives the purpose, the key types and functions with their signatures, how the file connects to the others, and the decisions that are not obvious from the code alone. It ends with a dependency map and a "where to change X" table. Read [01-concepts.md](01-concepts.md) first if terms like *ring KV cache* or *pinned prompt* are new; the [glossary in 09](09-faq-and-glossary.md#glossary) defines every term used here.

**Contents**

1. [Repository layout](#1-repository-layout)
2. [The package: `src/duplexresume/`](#2-the-package-srcduplexresume)
   - [`__init__.py`](#21-__init__py) · [`bundle.py`](#22-bundlepy) · [`models.py`](#23-modelspy) · [`cli.py`](#24-clipy) · [`server.py`](#25-serverpy) · [`snapshot.py`](#26-snapshotpy) · [`session_store.py`](#27-session_storepy) · [`prompt.py`](#28-promptpy) · [`script.py`](#29-scriptpy) · [`wav.py`](#210-wavpy) · [`tts.py`](#211-ttspy) · [`client.py`](#212-clientpy) · [`score.py`](#213-scorepy) · [`experiment.py`](#214-experimentpy)
3. [Scripts: `scripts/`](#3-scripts)
4. [The Modal app: `modal_app.py`](#4-the-modal-app-modal_apppy)
5. [Experiment configs: `experiments/*.yaml`](#5-experiment-configs)
6. [`pyproject.toml`](#6-pyprojecttoml)
7. [The test suite](#7-the-test-suite)
8. [Dependency map](#8-dependency-map)
9. [Where to change X](#9-where-to-change-x)

---

## 1. Repository layout

| Path | What it is | Tracked in git |
|---|---|---|
| [`src/duplexresume/`](../src/duplexresume/) | The Python package: server, snapshot, client, experiment runner | yes |
| [`scripts/`](../scripts/) | GPU smoke test, TTS rendering, the interview script | yes |
| [`modal_app.py`](../modal_app.py) | Runs server and client in one Modal GPU container | yes |
| [`experiments/`](../experiments/) | Experiment matrix configs (YAML) | yes |
| [`tests/`](../tests/) | CPU test suite on fake PersonaPlex modules | yes |
| [`results-summary/`](../results-summary/) | Summary tables, configs and smoke-test JSON from the real runs | yes |
| [`paper/`](../paper/) | The preprint: [`duplexresume.pdf`](../paper/duplexresume.pdf) and its LaTeX source `duplexresume.tex` | yes |
| `results/`, `snapshots/`, `logs/`, `*.wav` | Run outputs, rendered audio, snapshot files | no (`.gitignore`) |

The rendered interview (`results/audio/interview_v1.wav`, `interview_v1.probe.wav`, `interview_v1.timed.yaml`) is git-ignored. You create it with `scripts/render_tts.py` (see [07-reproduce.md](07-reproduce.md)).

---

## 2. The package: `src/duplexresume/`

The package has three layers:

- **Model side (GPU):** `bundle.py`, `models.py`, `cli.py`, `server.py`, `snapshot.py`, `session_store.py`. This is the session-restore server.
- **Shared helpers:** `prompt.py` (system prompt rules and the resume prompt), `script.py` (the interview), `wav.py` (wav I/O).
- **Experiment side (no GPU needed):** `tts.py` (render the candidate's voice, offline), `client.py` (play the interview and disconnect), `score.py` (text heuristics), `experiment.py` (run the matrix, resume after preemption, summarise).

### 2.1 `__init__.py`

[`../src/duplexresume/__init__.py`](../src/duplexresume/__init__.py). One docstring and `__version__ = "0.1.0"`. The version is written into every `env.json` by `experiment.env_info()`.

### 2.2 `bundle.py`

[`../src/duplexresume/bundle.py`](../src/duplexresume/bundle.py). The set of model objects one server holds.

```python
@dataclass
class ModelBundle:
    mimi: Any          # MimiModel: encodes the user's audio, decodes the model's
    other_mimi: Any    # MimiModel kept in step with mimi, as in PersonaPlex's server
    lm_gen: Any        # LMGen
    tokenizer: Any     # sentencepiece: encode(text) -> ids, id_to_piece(id) -> str
    device: torch.device
    frame_size: int    # samples per 80 ms frame (1920 at 24 kHz)

    sample_rate -> int                              # property: mimi.sample_rate
    modules() -> dict[str, StreamingModule]         # {"mimi", "other_mimi", "lm_gen"}
    frames_seen() -> int                            # lm_gen._streaming_state.offset
```

Why it matters:

- `modules()` defines **what a session is**. Snapshot capture and restore iterate over exactly these three keys. If you add a stateful module to the server, add it here or it will not be saved.
- The fields are typed `Any` so the same dataclass holds the real PersonaPlex objects and the CPU fakes in [`tests/fakes.py`](../tests/fakes.py).
- `frames_seen()` reads LMGen's frame counter. It counts every frame since the last reset, **system prompt included**. The server reports it in `saved` and `restored` events, and the tests use it to check that a restore did not reset the model.
- `other_mimi` encodes and decodes every frame but its output is unused. The server mirrors PersonaPlex's own handler, which keeps a second codec in step. Because it holds streaming state, it is saved and restored too.

### 2.3 `models.py`

[`../src/duplexresume/models.py`](../src/duplexresume/models.py). Loads the real model. GPU only; the module docstring says never to run it on the Mac.

| Function | Signature | What it does |
|---|---|---|
| `voice_prompt_dir` | `(hf_repo: str = DEFAULT_REPO) -> Path` | Downloads `voices.tgz` from the Hugging Face repo once, extracts it next to itself with `filter="data"` (no paths outside the target), returns the `voices/` directory |
| `load_bundle` | `(hf_repo=DEFAULT_REPO, device="cuda", max_pinned_frames=512) -> ModelBundle` | Downloads weights and tokenizer, builds two Mimi codecs and `LMGen`, starts streaming on all three, runs `warmup` |
| `warmup` | `(bundle, frames: int = 4) -> None` | A few silent frames through the full step, as PersonaPlex's `ServerState.warmup` does. This also captures the CUDA graphs |

`DEFAULT_REPO = "nvidia/personaplex-7b-v1"`. The repo is gated (NVIDIA Open Model License); `HF_TOKEN` must be set.

Non-obvious decisions:

- **It mirrors PersonaPlex's `moshi/server.py` without importing it.** That module calls `main()` at import time (it parses `sys.argv` and starts a server). Every place that needs something from it copies it instead (see also `prompt.wrap_with_system_tags`).
- `LMGen` is built with `prefill_system_prompt=True`, `pin_system_prompt=True` and `max_pinned_frames`. Prefill computes the system prompt's KV entries in one pass; pinning keeps them in the ring cache for the whole conversation. A prompt longer than `max_pinned_frames` makes PersonaPlex raise `ValueError` (the server turns that into a `prompt_too_long` event).
- `streaming_forever(1)`: batch size 1. One model serves one session at a time (see [09, "Why one session at a time?"](09-faq-and-glossary.md#why-does-the-server-run-one-session-at-a-time)).
- `audio_silence_frame_cnt=int(0.5 * mimi.frame_rate)`: half a second of silence frames, as PersonaPlex sets it.

### 2.4 `cli.py`

[`../src/duplexresume/cli.py`](../src/duplexresume/cli.py). The `duplexresume-server` entry point.

```
duplexresume-server --port 8998 --max-pinned-frames 512 \
    --snapshot-dir /tmp/snapshots --metrics-log logs/server.jsonl
```

| Flag | Default | Meaning |
|---|---|---|
| `--host` | `localhost` | Server and client share one container on Modal |
| `--port` | `8998` | |
| `--max-pinned-frames` | `512` | The pinned system-prompt cap; also part of the session fingerprint |
| `--snapshot-dir` | `snapshots` | Where disk-tier snapshots go |
| `--metrics-log` | `logs/server.jsonl` | JSONL metrics (`saved`, `save_failed`, `session_end`) |
| `--voice-prompt-dir` | NVIDIA's voices from the HF repo | Directory the `voice_prompt` query parameter is resolved in |
| `--hf-repo` | `nvidia/personaplex-7b-v1` | |
| `--device` | `cuda` | |
| `--max-sessions` | `4` | Session store size limit |
| `--session-ttl-s` | `900.0` | Session store time limit (15 minutes) |

`main` seeds everything with `seed_all(42424242)` (as PersonaPlex's server does at startup), loads the bundle under `torch.no_grad()`, builds a `SessionServer` with a `SessionStore`, disables autograd globally, and calls `aiohttp.web.run_app`.

### 2.5 `server.py`

[`../src/duplexresume/server.py`](../src/duplexresume/server.py). The chat server that keeps a session across a disconnect. It is based on `handle_chat` in PersonaPlex's `moshi/server.py` at commit `16419a2`: same query parameters, same wire protocol, same one-session lock and the same three loops. The full protocol is in [03-protocol.md](03-protocol.md).

**Constants**

| Name | Value | Meaning |
|---|---|---|
| `KIND_HANDSHAKE` | `b"\x00"` | Server is ready |
| `KIND_AUDIO` | `b"\x01"` | Opus audio, both directions |
| `KIND_TEXT` | `b"\x02"` | One text piece from the model |
| `KIND_EVENT` | `b"\x03"` | UTF-8 JSON event (added by this project) |
| `FRAME_BUDGET_MS` | `80.0` | Real-time budget per step, for `steps_over_80ms` |

**Types**

```python
class RequestError(Exception): code: str          # becomes an {"type": "error", "code": ...} event

@dataclass
class ChatRequest:
    text_prompt: str
    voice_prompt: str        # name as sent by the client; used in the fingerprint
    voice_prompt_path: str   # what LMGen loads
    seed: int | None
    session_id: str | None
    resume: str              # "fresh" | "restore"
    tier: Tier               # "gpu" | "cpu" | "disk"
    precision: str = "bf16"  # "bf16" (exact) | "fp8" (KV caches stored as float8, lossy)

@dataclass
class _Live:                 # per-connection state shared by the three loops
    ws, reader: sphn.OpusStreamReader, writer: sphn.OpusStreamWriter
    close: bool; pending_pcm: np.ndarray | None; step_ms: list[float]

def seed_all(seed: int) -> None   # copy of PersonaPlex's seed_all (torch, CUDA, random, numpy)
```

**`SessionServer`**

```python
SessionServer(bundle, store, snapshot_dir, max_pinned_frames, metrics_log=None, voice_prompt_dir=None)
  make_app() -> web.Application                     # one route: GET /api/chat
  async handle_chat(request) -> WebSocketResponse
  parse_request(query) -> ChatRequest               # raises RequestError
```

The life of one connection:

1. **`handle_chat`** accepts the websocket and parses the query. A bad request gets an `error` event (`invalid_session_id` or `invalid_request`) and a close.
2. It starts **`_serve_locked`** as its own `asyncio` task and awaits it through `asyncio.shield`. *Why:* aiohttp cancels the handler when the client's connection drops, and that is exactly when the session must be saved. The shielded task survives the cancellation, and `self._sessions` keeps a reference until it ends.
3. **`_serve_locked`** takes `self.lock` (one session at a time, as in PersonaPlex). The time spent waiting is passed on as `lock_wait_ms`. The same lock also makes a reconnect wait until the previous session's save has finished.
4. **`_serve`** computes the fingerprint (`prompt.fingerprint(voice_prompt, text_prompt, max_pinned_frames)`), then either:
   - **restore:** looks up the session in the store (`source="memory"`), or else on disk through `_load_cold` (`source="disk-cold"`). Unknown session: `session_not_found`. Fingerprint differs: `prompt_mismatch`. Otherwise `snapshot.restore(...)` and a `restored` event is prepared with `restore_ms`, `snapshot_bytes`, `tier`, `fp8`, `frames_seen`, `source` and `lock_wait_ms`;
   - **fresh:** seeds (unless `seed` is absent or `-1`), loads the voice and text prompts (`_load_prompts`), resets all three modules, runs `lm_gen.step_system_prompts_async(mimi, is_alive=...)`, and resets `mimi` again. A `ValueError` mentioning `--max-pinned-frames` becomes `prompt_too_long`.
5. If the client already left (`is_alive()` is false), nothing is sent or saved. Otherwise it sends the handshake byte and then the `restored` event, if any.
6. **`_stream`** runs PersonaPlex's three loops until the first one ends: `recv_loop` (Opus bytes into the reader), `model_loop` (cut PCM into 1920-sample frames, call `_step`, send text), `send_loop` (Opus bytes out).
7. **`_save`** runs in a worker thread (`asyncio.to_thread`), still under the lock, if the request had a `session_id`. *Why a thread:* a disk save can take seconds, and the event loop must keep accepting connections meanwhile; a reconnect then waits on the lock and that wait is measured.
8. A `session_end` metric is written: step count, step time p50, p95, max and `steps_over_80ms`.

Key private methods:

| Method | Notes |
|---|---|
| `_voice_prompt_path(name)` | With a `voice_prompt_dir`, accepts only a bare file name matching `[A-Za-z0-9_.-]{1,128}` that exists in that directory. Never a path the client chooses |
| `_load_prompts(chat)` | Loads the voice prompt only if it changed (`.pt` files are precomputed embeddings: `load_voice_prompt_embeddings`). Sets `lm_gen.text_prompt_tokens` to the tokenised, `<system>`-wrapped text prompt |
| `_step(live, chunk) -> str \| None` | One 80 ms frame: encode with both codecs, `lm_gen.step`, decode with both codecs, queue PCM for Opus, return the text piece. Text ids 0 and 3 are skipped; `▁` becomes a space. **It is synchronous on purpose:** a cancelled task can only stop between frames, so a saved state is always at a frame boundary |
| `_save(chat, fp, live)` | Counts and logs the samples of a partial frame that are dropped, calls `snapshot.capture` with `info={"frames_seen", "saved_at"}`, stores a `SessionEntry`, writes a `saved` metric. **Any exception** pops the session (deleting its files) and writes `save_failed`: a disk save rewrites the previous snapshot's files in place, so the old entry cannot be trusted either |
| `_load_cold(session_id)` | `snapshot.load_snapshot(snapshot_dir / session_id)`. Applies the store's TTL using the wall-clock `saved_at` from the manifest. Used after a server restart, when the in-memory store is empty |
| `_fail(ws, code)` | Sends an `error` event and closes |
| `_metric(record)` | Appends one JSON line with a `t` timestamp, flushed and fsynced. `experiment.saved_since` reads these lines during a server restart |

Notes:

- **Restore skips `_load_prompts` and the seed.** The prompt is already inside the restored KV cache, and the RNG is restored from the snapshot.
- **A session with a `session_id` is saved every time it ends**, including the session after a reconnect. The new save replaces the old entry.
- **The tier and precision of the next save come from the current request**, not from the snapshot that was restored.

### 2.6 `snapshot.py`

[`../src/duplexresume/snapshot.py`](../src/duplexresume/snapshot.py). Captures and restores PersonaPlex streaming state in three tiers. This is the core of the project; [04-snapshot-and-restore.md](04-snapshot-and-restore.md) explains the design at length.

**Public API**

```python
Tier = Literal["gpu", "cpu", "disk"]
TIERS: tuple[Tier, ...] = ("gpu", "cpu", "disk")

class SnapshotMismatch(Exception)   # snapshot does not fit the modules

@dataclass
class Snapshot:
    tier: Tier
    parts: dict[str, dict[str, Tensor]] | None   # module -> flattened tensors; None on disk
    meta: dict[str, dict[str, Any]]              # module -> non-tensor fields (ints, None, ...)
    path: Path | None                            # disk tier: file stem
    nbytes: int                                  # bytes stored (fp8 scales included)
    rng_cpu: Tensor
    rng_cuda: Tensor | None
    fingerprint: str
    full_nbytes: int = 0                         # bytes of the live state, for comparison
    fp8: bool = False
    trimmed: dict[str, dict[str, int]]           # module -> key -> slot dim, for trimmed caches
    full_shapes: dict[str, dict[str, tuple]]     # full shape of each trimmed key
    scales: dict[str, dict[str, Tensor]]         # fp8 scales
    info: dict[str, Any]                         # caller's JSON fields (frames_seen, saved_at)

capture(modules, tier, fingerprint, disk_dir=None, name=None, fp8=False, info=None) -> tuple[Snapshot, float]
restore(modules, snap) -> float                  # ms
load_snapshot(stem: Path) -> Snapshot            # rebuild a disk snapshot in another process
snapshot_files(snap) -> list[Path]               # files a disk snapshot owns (manifest first)
```

**How `capture` works**

1. Validates the tier, the name (`[A-Za-z0-9_-]{1,64}`, checked with `fullmatch` because `match` with `$` accepts a trailing newline) and that the disk tier has a `disk_dir`.
2. Reads the CPU and CUDA RNG states.
3. Disk tier: **deletes the old manifest first**, so a save that fails halfway leaves nothing that loads as a snapshot.
4. For each module: flattens its state with PersonaPlex's own `_flatten_streaming_state` into tensors and metadata, and finds its ring KV caches with `_rings`.
5. For each tensor: if it is a ring cache that has **not wrapped** (`filled < capacity`), keeps only slots `[0, filled)` with `narrow` and records the full shape. If `fp8=True` and it is a ring cache, quantises it with `_to_fp8` (one scale per leading index, i.e. per head).
6. Stores the selected tensors by tier:
   - **gpu:** `clone()` on the same device;
   - **cpu:** `_to_host`: a pinned (page-locked) host buffer filled with a non-blocking copy;
   - **disk:** one `<stem>.<module>.safetensors` and one `<stem>.<module>.json` per module, each fsynced.
7. Disk tier: writes `<stem>.extra.safetensors` (RNG states and fp8 scales), then `<stem>.manifest.json` **last**, through a temp file and `os.replace`.
8. Synchronises the GPU (`_sync`) so the clock measures the copy, not its launch. Returns `(snapshot, elapsed_ms)`.

**How `restore` works**

1. Checks that the module names match the snapshot (`SnapshotMismatch` otherwise).
2. Builds a flat dict per module: from disk with PersonaPlex's `load_streaming_state`, or from `parts` staged onto the module's device with non-blocking copies. A **fresh dict per restore**, because PersonaPlex pops keys while it consumes them.
3. **Checks everything before touching anything** (`_check`): same field names, same shape and dtype for every tensor (a trimmed cache is compared by its full shape at capture, so a ring of another capacity is rejected; an fp8 cache is allowed its own dtype). A failed check leaves the modules unchanged.
4. For each module: `reset_streaming()` first, then `_write_partial` for trimmed or fp8 entries, then PersonaPlex's `set_streaming_state_inplace`.
5. Restores the CPU and CUDA RNG states, synchronises, returns milliseconds.

**Non-obvious decisions**

| Decision | Why |
|---|---|
| **Restore copies into the existing tensors** (`set_streaming_state_inplace`), never replaces them | CUDA graphs captured those exact device buffers. Replacing a tensor would leave the graph reading stale memory |
| **Only the filled slots of a ring cache are saved, until the ring wraps** | `RingKVCache` and `PinnedRingKVCache` treat slots `[0, end_offset)` as valid before the wrap and mask the rest. Restoring the filled slots into the same positions and leaving the stale remainder masked is exact. The snapshot then grows with the conversation instead of always being full size (218 MiB after 50 frames, 1183 MiB once the ring is full; [results-summary/smoke/graphs.json](../results-summary/smoke/graphs.json)) |
| **`_rings` detects caches by duck typing** | Any object in a dataclass state field with a `cache` tensor, an `end_offset` tensor and an int `capacity` is a ring. If more than one dimension equals `capacity`, the slot dimension is ambiguous and the whole tensor is saved |
| **`_write_partial` writes trimmed and fp8 entries itself** | PersonaPlex's in-place setter expects full-shape tensors of the live dtype. The code copies the partial or dequantised data into a `narrow` view of the live tensor, then hands PersonaPlex the live tensor itself, so its copy is a no-op onto itself |
| **Every module is reset before restore** | Some fields are `None` right after a reset (Mimi's padding state). PersonaPlex's in-place restore cannot copy `None` into an existing tensor, so a `None` captured field must be `None` again |
| **RNG state is part of the snapshot** | LMGen samples tokens. With state and RNG restored, the next steps reproduce exactly (the fakes test that both are needed) |
| **fp8 applies to ring caches only** | Every other tensor is always saved exactly. fp8 is e4m3 with a max of 448 and one scale per (key/value, batch, head) |
| **Disk snapshots are self-describing** | The manifest (`version: 1`, fingerprint, module list, byte counts, fp8 flag, trimmed keys, full shapes, `info`) lets a new process rebuild the `Snapshot` (`load_snapshot`). Manifest last means a half-written snapshot is never found |
| **`snapshot_files` lists the manifest first** | Deleting in that order never leaves a findable, half-deleted snapshot |
| **`_fsync` on every disk file** | The disk save time includes getting the bytes to disk |

### 2.7 `session_store.py`

[`../src/duplexresume/session_store.py`](../src/duplexresume/session_store.py). An in-memory store of saved sessions with a time limit and a size limit.

```python
valid_session_id(session_id: str) -> bool     # 1 to 64 of [A-Za-z0-9_-]: safe as a file name

@dataclass
class SessionEntry:
    snapshot: Snapshot; fingerprint: str; frames_seen: int; saved_at: float

class SessionStore:
    __init__(max_sessions=4, ttl_s=900.0, clock=time.monotonic)
    put(session_id, entry) -> list[str]        # IDs removed (expired or evicted)
    get(session_id) -> SessionEntry | None      # None if missing or expired
    pop(session_id) -> SessionEntry | None      # removes and deletes its files
    __len__()
```

- An `OrderedDict`, oldest first. `put` drops expired entries, replaces an entry with the same ID, then evicts the oldest until there is room.
- **The store owns disk files.** Whenever an entry leaves (expired, evicted, replaced or popped), its snapshot files are deleted, so the snapshot directory never holds sessions the store has forgotten. When an entry is replaced, files that the new snapshot also uses (same session ID, same paths) are kept.
- **No lock.** The server runs one session at a time and only touches the store from the event loop (the save thread runs under the session lock).
- The clock is injectable, so tests use a fake clock. Expiry is measured from the time of `put` on that clock; `_load_cold` in the server uses the wall-clock `saved_at` instead, because a new process has no monotonic reference.

### 2.8 `prompt.py`

[`../src/duplexresume/prompt.py`](../src/duplexresume/prompt.py). System-prompt rules and the resume prompt used by the `text` mode.

| Name | Signature | Notes |
|---|---|---|
| `FRAME_RATE_HZ` | `12.5` | |
| `PROMPT_SILENCE_FRAMES` | `11` | Silence frames around the text prompt (PersonaPlex README formula) |
| `wrap_with_system_tags` | `(text: str) -> str` | Copy of `moshi.server.wrap_with_system_tags` at `16419a2`: `"<system> {text} <system>"`, unchanged if already wrapped. Copied because importing `moshi.server` starts a server |
| `prompt_frames` | `(voice_prompt_s: float, text_tokens: int) -> int` | `round(12.5 × voice seconds) + text tokens + 11` |
| `extract_questions` | `(model_text: str) -> list[str]` | Sentences ending in `?`, whitespace-normalised, first occurrence kept (case-insensitive) |
| `build_resume_prompt` | `(role_prompt, questions_asked, facts_summary) -> str` | Role prompt, then `Questions already asked: ...`, then `What the candidate told you: ...`, then `Continue the interview; do not greet again.` |
| `check_budget` | `(prompt, tokenizer, voice_prompt_s, max_pinned_frames) -> int` | Frames the wrapped prompt takes; raises `PromptTooLong` above the cap |
| `fingerprint` | `(voice_prompt, text_prompt, max_pinned_frames) -> str` | sha256 of a JSON list of the three, so fields cannot run together (`"ab","c"` differs from `"a","bc"`) |

Note: `check_budget`, `prompt_frames` and `PromptTooLong` are only used by the tests. At run time the **server** decides whether a prompt fits: PersonaPlex raises when pinning, and the server sends `prompt_too_long` (the client docstring says so).

### 2.9 `script.py`

[`../src/duplexresume/script.py`](../src/duplexresume/script.py). The fixed interview the client plays.

```python
@dataclass
class Turn:   text: str; reply_window_s: float; start_s: float | None = None; end_s: float | None = None
@dataclass
class Fact:   key: str; accept: list[str]; stated_in_turn: int
@dataclass
class Script:
    role_prompt: str; voice_prompt: str; user_voice: str
    turns: list[Turn]; facts: list[Fact]; probe_turns: list[int]
    audio_path: Path | None
    probe_text: str | None; probe_reply_window_s: float = 12.0
    probe_audio_path: Path | None; probe_end_s: float | None

load_script(path) -> Script               # paths in the YAML are relative to the YAML file
save_script(script, path) -> None         # writes turn times; paths stored relative again
turn_at(script, target_s) -> int          # k: disconnect after turn k (boundary = turns[k+1].start_s)
facts_summary(script, upto_turn) -> str   # "key: first accepted phrasing." for facts stated so far
```

- A turn's **reply window** is the silence after it, when the interviewer (the model) talks.
- `turn_at` picks the turn boundary **nearest** the target time (absolute distance), not the first one after it. With the rendered script, a 120 s target lands on the 114.725 s boundary and 240 s on 238.5 s (see [results-summary/age_sweep/runs.jsonl](../results-summary/age_sweep/runs.jsonl)).
- `facts_summary` reads the facts **from the script**, so the `text` mode gets a perfect summary. That is a best case for the baseline, and the docstring says so.

### 2.10 `wav.py`

[`../src/duplexresume/wav.py`](../src/duplexresume/wav.py). Mono 16-bit PCM wav files through the standard library `wave` module, as float32 in [-1, 1].

```python
write_wav(path, pcm, sample_rate) -> None          # clips, scales by 32767, creates parent dirs
read_wav(path) -> tuple[np.ndarray, int]           # ValueError unless mono 16-bit
```

### 2.11 `tts.py`

[`../src/duplexresume/tts.py`](../src/duplexresume/tts.py). Renders the scripted candidate's voice into one 24 kHz wav and fills in the turn times.

```python
SAMPLE_RATE = 24000
Synth = Callable[[str], np.ndarray]                 # text -> float32 mono at 24 kHz
class KokoroSynth: __init__(voice, lang_code="a"); __call__(text) -> np.ndarray
render_script(script, out_wav, synth) -> Script     # a copy with times, audio_path and probe clip
```

- Each turn is its speech followed by `reply_window_s` of silence. `start_s` and `end_s` are computed from sample counts. The input script is not changed (`dataclasses.replace`).
- If the script has `probe_text`, the probe is rendered into its own `<stem>.probe.wav` (speech, then `probe_reply_window_s` of silence) and `probe_end_s` is set to the speech length.
- **Kokoro is imported lazily inside `KokoroSynth`.** Kokoro needs newer `huggingface-hub` and `safetensors` than PersonaPlex pins, so it never goes into the project environment. The module itself imports only numpy, PyYAML and the standard library (through `script.py` and `wav.py`), so it runs in a throwaway `uv run --isolated` environment. Tests pass a stub synthesiser instead.

### 2.12 `client.py`

[`../src/duplexresume/client.py`](../src/duplexresume/client.py). The scripted client. It plays the interview in real time, drops the connection at a turn boundary, waits, and reconnects in one recovery mode.

**Modes and constants**

```python
Mode = Literal["none", "fresh", "text", "restore-gpu", "restore-cpu", "restore-disk",
               "restore-cpu-fp8", "restore-disk-newproc"]
MODES: tuple[Mode, ...]          # same eight, in this order (also the summary's row order)
NEWPROC = "restore-disk-newproc"
INFRA_ERRORS = ("connect_failed", "handshake_timeout", "closed", "server_closed")
Restart = Callable[[str], Awaitable[None]]   # restart(session_id): returns once the old process
                                             # saved the session and a new one accepts connections
SAMPLE_RATE = 24000; FRAME = 1920; FRAME_S = 0.08
DRAIN_IDLE_S = 0.25; DRAIN_MAX_S = 5.0; HANDSHAKE_TIMEOUT_S = 300.0
```

**Types and helpers**

```python
@dataclass
class DisconnectPlan: at_s: float; gap_s: float; mode: Mode; probe: bool = False

@dataclass
class RunRecord:
    run_id, seed, mode, at_s, boundary_s, reconnect_ms, first_audio_ms, restore_ms,
    snapshot_bytes, text_before, text_after, errors, model_wav, probe=False,
    restart_ms=None, restore_source=None, lock_wait_ms=None
    to_json() -> dict

is_infra_error(error: str) -> bool        # prefix before ":" is in INFRA_ERRORS
snapshot_params(mode) -> dict[str, str]   # "restore-cpu-fp8" -> {"tier": "cpu", "precision": "fp8"}
                                          # "restore-disk-newproc" -> {"tier": "disk", "precision": "bf16"}
run_id(mode, at_s, seed) -> str           # "restore-gpu-060-s1"; also used as the session ID
async run_session(base_url, script, plan, seed, out_dir, pace=1.0, restart=None) -> RunRecord
```

**What `run_session` does**

1. Reads the rendered script audio (must be 24 kHz) and computes the boundary: `k = turn_at(script, plan.at_s)`, `boundary_s = turns[k+1].start_s`, rounded to a whole frame. The boundary is computed for **every** mode, including `none`, so `none` is scored in the same window.
2. `head` is the audio up to the boundary. `tail` is the rest of the script, or, in a probe run, the probe clip instead.
3. **First connection:** `text_prompt` is the role prompt, `voice_prompt` and `seed` from the script and run. Restore modes also send `session_id=<run_id>`, `tier` and `precision` so the server saves into the right tier on disconnect.
4. Streams `head` frame by frame at `pace`. For a disconnecting mode it then **drains**: waits until the server has been quiet for 0.25 s (at most 5 s), so the server answers the last frames before the hang-up.
5. `none`: streams `tail` on the same connection and stops.
6. Other modes: hang up, then the **gap**. For `restore-disk-newproc` the `restart` hook runs first (its time is `restart_ms`). The gap is at least `gap_s × pace`; a longer restart makes it longer.
7. **Reconnect** with `_reconnect_params`:
   - `fresh`: the original query (no session ID, so nothing is saved);
   - `text`: the original query with `text_prompt = build_resume_prompt(role, questions the model asked before, facts_summary(script, k))`;
   - `restore-*`: `session_id`, `resume=restore`, `tier`, `precision`.
8. Records `reconnect_ms` (connect start to handshake byte), and from the `restored` event `restore_ms`, `snapshot_bytes`, `restore_source` and `lock_wait_ms`. Streams `tail`, records `first_audio_ms` (handshake to the first audio message), hangs up.
9. Writes `model.wav` (model audio from all connections) and `record.json` into `out_dir`.

Non-obvious points:

- **All record times are script time:** seconds of user audio sent so far (`sent × 0.08`). The model takes no steps during the gap because no audio arrives, so its clock is paused too. Text timestamps therefore line up across modes.
- **`pace`**: 1 means real time, 0 means as fast as possible (tests). Pacing sleeps until `t0 + (j + 1) × 0.08 × pace`.
- **Errors are strings.** A server `error` event code (for example `prompt_too_long`) is a *result*. `connect_failed`, `handshake_timeout`, `closed` and `server_closed` are *infrastructure* errors, and the runner refuses to record a run that has one.
- The handshake wait is long (300 s) because it covers waiting on the server lock and the prompt prefill.

### 2.13 `score.py`

[`../src/duplexresume/score.py`](../src/duplexresume/score.py). String heuristics on the model's text stream. The docstring is explicit: these are heuristics, not judgements, and transcripts are spot-checked by hand.

```python
recall(text_after: str, facts: list[Fact]) -> dict[str, bool]
repeated_questions(before: list[str], after: list[str], threshold: float = 0.8) -> list[str]
regreeted(text_first_10s: str) -> bool
```

- `_normalize`: lowercase, every run of non-alphanumerics to one space, padded with spaces. `recall` checks `" phrase "` inside `" text "`, so matches are **whole words** ("Arjun" does not match "Arjunx").
- `repeated_questions`: a question after the reconnect counts as repeated if `difflib.SequenceMatcher` ratio is at least 0.8 against any question before it.
- `regreeted`: regex `\b(hello|hi|hey|welcome|nice to meet)\b`, case-insensitive.

### 2.14 `experiment.py`

[`../src/duplexresume/experiment.py`](../src/duplexresume/experiment.py). The experiment matrix runner and the `duplexresume-exp` CLI.

```
duplexresume-exp run experiments/main.yaml --url ws://localhost:8998/api/chat [--results-dir D] [--max-pinned-frames N] [--pace P]
duplexresume-exp summarize results/<dir>
```

**Config**

```python
@dataclass
class MatrixConfig:
    name: str; script: Path; max_pinned_frames: int; seeds: list[int]
    disconnect_at_s: list[float]; gap_s: float; modes: list[str]
    probe: bool = False                  # age sweep: probe after the boundary, then end the run
    gpu_usd_per_s: float | None = None   # for the "$ per 1k reconnects" column
    pace: float = 1.0
    mode_seeds: dict[str, int] = {}      # run a mode on only the first N seeds

load_config(path) -> MatrixConfig        # script path resolved relative to the YAML
validate(cfg)                            # known modes, pace >= 0, mode_seeds within 1..len(seeds)
expand(cfg) -> list[PlannedRun]          # order: disconnect point, then seed, then mode
```

`expand` interleaves the modes inside each (point, seed) so slow drift on the GPU (heat, other tenants) hits every mode alike.

**Runner**

```python
async run_matrix(cfg, base_url, results_dir, pace=None, on_run_done=None, restart=None) -> Path
score_run(record, script) -> dict        # recall, recall_rate, repeated, repeat_count, regreeted
summarize(results_dir) -> str            # Markdown table, one row per (mode, point)
same_outputs(a, b) -> list[str]          # run IDs whose text or scores differ between two dirs
saved_since(metrics_log, session_id, since) -> bool
env_info() -> dict                       # python, platform, torch, cuda, gpu, personaplex_commit, ...
```

The runner is **resumable**, because Modal can preempt a function at any moment:

- `_claim` writes `config.yaml` into the results directory the first time. On a later start it compares; a different config (including a different pace) raises `ConfigMismatch` instead of mixing results.
- `env.json` is written once, atomically.
- `_finished_runs` reads `runs.jsonl`, drops a torn last line (and rewrites the file without it), and returns the finished run IDs. Those runs are skipped. A run folder without a line is deleted and redone.
- After each run, one line is appended and fsynced (`_append_line`), then `on_run_done` is called (Modal passes `volume.commit`).
- A run with an infrastructure error raises `ServerUnavailable` **without writing a line**, so a retry redoes it.
- The line is the `RunRecord` without `text_before` and `text_after` (those stay in the run's `record.json`) plus `scores`.

**Scoring windows (`score_run`)**

| What | Window |
|---|---|
| `recall` (normal run) | From the boundary to the start of the turn after the boundary turn (`_window_end`). With `interview_v1`, the boundary turn is the recap request (probe turn 5 or 14), so this is that request and its reply window |
| `recall` (probe run) | From the boundary to `boundary + probe_end_s + probe_reply_window_s` |
| `repeated` | Questions in all text after the boundary compared with questions before it |
| `regreeted` | Text in the first 10 s after the boundary (`REGREET_WINDOW_S`) |

A `none` run, or a run whose reconnect failed, has only `text_before`; it is split at the boundary.

**Summary and cost.** `summarize` reports per cell: `n`, recall mean ± sd (a single number for one seed), mean repeats, re-greet share, and medians of `restore_ms`, `reconnect_ms`, `first_audio_ms` and snapshot MiB, plus the error count. If the config has `gpu_usd_per_s`, `_cost` adds the median of `(reconnect_ms − lock_wait_ms + restart_ms) / 1000 × price × 1000` as "$ per 1k reconnects". The lock wait is excluded because it is the previous session's save, not this reconnect.

**`saved_since`** reads the server's metrics log for a `saved` line for a session written at or after a time; it ignores torn lines and lines from older processes. The Modal app uses it to know when it is safe to kill the server during a `restore-disk-newproc` restart.

**CLI caveats.** `duplexresume-exp run` passes no `restart` hook, so a config with `restore-disk-newproc` fails early with `ValueError`; only the Modal app can run [`experiments/newproc.yaml`](../experiments/newproc.yaml). `--max-pinned-frames` only changes the recorded config and the results name; the client never sends the cap, so the server you point at must be started with the same `--max-pinned-frames`.

---

## 3. Scripts

### `scripts/smoke.py`

[`../scripts/smoke.py`](../scripts/smoke.py). The GPU smoke test on the real model. Run on Modal, never on the Mac.

For each case: `seed_all(1)`, load the voice and a fixed interviewer role prompt, step `N` frames of audio, `capture`, step `M` more frames (tokens **A**), `restore`, step the same `M` frames again (tokens **B**). Exact tiers must give A == B; the fp8 case reports how many steps still match.

| Case list | Cases | Frames before capture |
|---|---|---|
| `CASES` | gpu, cpu, disk (bf16) and cpu with fp8 | `--steps-before` (50) |
| `WRAP_CASES` | cpu bf16 and cpu fp8 | `--wrap-steps` (2100, past the 2048-slot ring wrap; 0 skips them) |

Arguments: `--steps-after` (20), `--voice` (`NATF2.pt`), `--audio` (the rendered script wav; otherwise a synthetic tone), `--max-pinned-frames` (512), `--snapshot-dir` (`/tmp/smoke-snapshots`), `--hf-repo`, `--out`.

Output: one JSON object with `env`, `cuda_graphs` (false when `NO_CUDA_GRAPH` is set), peak GPU memory, step time p50/p95, `steps_over_80ms`, and per case `equal`, `matching_steps`, `snapshot_mib`, `full_state_mib`, `save_ms`, `restore_ms`. If an exact case fails, `_determinism` runs two fresh, seeded sessions without any restore: if those differ too, the GPU kernels are nondeterministic and restore is not to blame. The committed results are [`results-summary/smoke/graphs.json`](../results-summary/smoke/graphs.json) and [`no-graphs.json`](../results-summary/smoke/no-graphs.json).

### `scripts/render_tts.py`

[`../scripts/render_tts.py`](../scripts/render_tts.py). Renders a script's candidate voice with Kokoro and writes `<wav stem>.timed.yaml` next to the wav. Runs in a throwaway environment:

```
PYTHONPATH=src uv run --isolated --no-project --python 3.12 --with kokoro --with "torch>=2.6" --with pyyaml \
    python scripts/render_tts.py scripts/interview_v1.yaml
```

After rendering it checks two things and exits with code 1 if either fails:

- each probe turn comes right after the boundary nearest 60 s and 200 s (`DISCONNECT_POINTS_S`);
- every age-sweep point has a turn boundary within 10 s (`AGE_SWEEP_POINTS_S = (60, 120, 150, 180, 200, 240)`; note that 180 is not in [`experiments/age_sweep.yaml`](../experiments/age_sweep.yaml)).

### `scripts/interview_v1.yaml`

[`../scripts/interview_v1.yaml`](../scripts/interview_v1.yaml). The fictional interview. The candidate (Arjun Mehta) and the company (Northwind Robotics) are invented.

| Field | Value |
|---|---|
| `role_prompt` | Priya, a friendly technical interviewer at Northwind Robotics, interviewing for a backend engineer role; one question at a time, short replies, build on what the candidate said |
| `voice_prompt` | `NATF2.pt` (PersonaPlex voice for the interviewer) |
| `user_voice` | `am_michael` (Kokoro voice for the candidate) |
| `turns` | 18 candidate turns, reply windows 7 to 12 s |
| `facts` | 5, all stated in turns 0 to 3: `name` (Arjun Mehta / Arjun), `experience` (three years / 3 years), `main language` (Rust), `last project` (reconciliation), `notice period` (forty-five days / 45 days) |
| `probe_turns` | `[5, 14]`: "could you quickly sum up what you know about me so far?" and "could you remind me what you already know about my background?" |
| `probe_text` | The age-sweep recall question, rendered as its own clip, reply window 12 s |
| `audio_path` | `../results/audio/interview_v1.wav` |

In the rendered timing used for the results, turn 5 starts at 65.75 s and turn 14 at 206.5 s, the two main-experiment boundaries ([results-summary/main/runs.jsonl](../results-summary/main/runs.jsonl)).

---

## 4. The Modal app: `modal_app.py`

[`../modal_app.py`](../modal_app.py). Runs the PersonaPlex server and the experiment client in **one** container, talking over `localhost`. Details of running it are in [07-reproduce.md](07-reproduce.md).

**Image and resources**

- `debian_slim` Python 3.12, `git` (the PersonaPlex dependency is a git URL), `uv_sync(frozen=True)` (exact versions from `uv.lock`).
- `HF_HOME=/data/hf` (weights cached in the Volume), `PYTHONPATH=/root/duplexresume/src`.
- `src/`, `scripts/`, `experiments/` and, if it exists locally, `results/audio/` (the rendered interview) are copied in.
- GPU `A100-40GB`, Volume `duplexresume-data` mounted at `/data`, secret `huggingface-secret` (holds `HF_TOKEN`).
- The module docstring records the project's Modal rules: Functions only (no Sandboxes), no region pinning, long timeouts, a Volume for weights and results.

**Helpers**

| Helper | What it does |
|---|---|
| `_start_server(max_pinned_frames, metrics_log)` | Starts `python -m duplexresume.cli` on localhost:8998 with `--snapshot-dir /tmp/snapshots` (container-local disk, **not** the network Volume) and waits for the port |
| `_wait_for_port(proc, limit_s=45 min)` | Polls the port; fails if the process exits; kills it on timeout. The first call downloads about 17 GB of weights |
| `_run_matrix(cfg, results_dir)` | Starts the server, runs `experiment.run_matrix` with `on_run_done=volume.commit` and a `restart` hook, stops the server, commits the Volume, returns `summarize` |
| `restart(session_id)` (inside `_run_matrix`) | For `restore-disk-newproc`: waits (up to 120 s) until the metrics log has a `saved` line for the session written since this process started (`saved_since`), then terminates the server and starts a new one. Killing it earlier would lose or tear the save |

**Functions**

| Function | Timeout, retries | What it does |
|---|---|---|
| `smoke(fast_pace=0.5)` | 3 h | Runs `scripts/smoke.py` twice (CUDA graphs on, then `NO_CUDA_GRAPH=1`), then one `restore-gpu` session at 60 s at pace 1 and the same session at `fast_pace`, and compares them with `same_outputs`. Writes `pace_check.txt`: `same`, or `DIFFERENT [...]: keep pace 1` |
| `experiment(config="experiments/main.yaml", pace=None)` | 10 h, 3 retries | Loads a config, optionally overrides pace, runs it in `/data/results/<name>`. A retried (preempted) call resumes in the same directory |
| `cap_sweep(cap, pace=None)` | 3 h, 3 retries | Loads `cap_sweep.yaml`, sets `max_pinned_frames=cap` and the name `cap_sweep-<cap>`, so the server also starts with that cap |
| `talk(minutes=20)` | 45 min | Runs NVIDIA's own `moshi.server` (as a **separate process**, so the "never import" rule does not apply) behind a temporary HTTPS link from `modal.forward`, for a live browser conversation. Stops itself after at most 30 minutes |
| `sweep(caps="512,768,1024", pace=1.0)` | local entrypoint | Calls `cap_sweep.map` over the caps and prints each table |

The committed smoke result says `pace_check (0.5 vs 1.0): DIFFERENT ['restore-gpu-060-s1']: keep pace 1` ([results-summary/smoke/pace_check.txt](../results-summary/smoke/pace_check.txt)), so all reported runs use pace 1.

---

## 5. Experiment configs

All four are loaded by `experiment.load_config`. `script` points at the rendered, timed interview. The full design and the reason for each choice is in [05-experiments.md](05-experiments.md).

| File | Modes | Points (s) | Seeds | Runs | Notes |
|---|---|---|---|---|---|
| [`main.yaml`](../experiments/main.yaml) | none, fresh, text, restore-gpu, restore-cpu, restore-disk, restore-cpu-fp8 | 60, 200 | 1 to 5; `mode_seeds`: fresh 3, restore-cpu 1, restore-disk 1 | 50 | cpu and disk restore the same bit-identical state as gpu, so one seed gives their timings |
| [`age_sweep.yaml`](../experiments/age_sweep.yaml) | none, fresh, text, restore-gpu | 60, 120, 150, 200, 240 | 1 to 5; fresh 3 | 90 | `probe: true`: the probe clip is played right after the boundary, then the run ends |
| [`newproc.yaml`](../experiments/newproc.yaml) | restore-disk, restore-disk-newproc | 60, 200 | 1 to 5 | 20 | Needs the Modal restart hook. No results are committed in `results-summary/` |
| [`cap_sweep.yaml`](../experiments/cap_sweep.yaml) | none, text | 200 | 1 to 3 | 6 per cap | Run per cap by `modal_app.py::sweep`. No results are committed in `results-summary/` |

Shared values: `max_pinned_frames: 512`, `gap_s: 5`, and (except `cap_sweep`) `gpu_usd_per_s: 0.000583` (about $2.10 per hour for a Modal A100 40GB, per the config comment). `pace` is not set, so it defaults to 1.

---

## 6. `pyproject.toml`

[`../pyproject.toml`](../pyproject.toml).

| Section | Content |
|---|---|
| Python | `>=3.12,<3.13` |
| Dependencies | `moshi-personaplex` from `git+https://github.com/NVIDIA/personaplex@16419a2#subdirectory=moshi`, `torch>=2.2,<2.5`, `aiohttp>=3.10.5,<3.11`, `sphn>=0.1.4,<0.2`, `safetensors>=0.4.0,<0.5`, `pyyaml>=6.0` |
| Extras | `dev`: `pytest>=8.3`, `pytest-asyncio>=0.24`. `modal`: `modal>=1.0` |
| Entry points | `duplexresume-exp = duplexresume.experiment:main`, `duplexresume-server = duplexresume.cli:main` |
| Build | hatchling; `allow-direct-references = true` (needed for the git dependency); wheel package `src/duplexresume` |
| pytest | `testpaths = ["tests"]`, `asyncio_mode = "auto"` (async tests need no marker) |

The PersonaPlex commit is pinned because `snapshot.py` uses the private `_flatten_streaming_state` and the exact shape of the streaming states, which the module docstring calls "stable at the pinned commit 16419a2". Kokoro is deliberately not a dependency (see `tts.py`).

---

## 7. The test suite

Everything except the real model runs on a laptop CPU. The tests never download weights and never need a GPU.

### How the fakes work: `tests/fakes.py`

[`../tests/fakes.py`](../tests/fakes.py) provides CPU stand-ins for Mimi, LMGen and the tokenizer. The key idea: **they subclass PersonaPlex's own `StreamingModule`** (from the installed `moshi` package) and copy the *shape* of its real streaming states at commit `16419a2`. So `snapshot.capture` and `snapshot.restore` call the real `_flatten_streaming_state`, `get_streaming_state`, `reset_streaming`, `set_streaming_state_inplace` and `load_streaming_state`, and take the same code paths they take on the GPU.

Each state shape a real save/restore has to handle has a counterpart:

| Real PersonaPlex state | Fake counterpart |
|---|---|
| Dataclass states whose tensors are updated in place (KV cache, offsets) | `_MimiState.total`, `_FakeAttnState.offset`, `_FakeLMGenState.cache` |
| `RingKVCache`: not a dataclass, exposes tensors through `asdict()`, reset only rewinds `end_offset` | `_FakeRingKVCache` with `capacity`, a bfloat16 `cache` `[1, capacity, 16]` and `end_offset`, so `snapshot._rings` detects it and trims it |
| Plain Python ints (`LMGen.offset`, `offset_cpu`), stored as metadata | `_FakeLMGenState.offset`, `_FakeAttnState.offset_cpu` |
| `CUDAGraphed`: lives in the state, flattens to nothing | `_FakeGraphed.asdict() -> {}` |
| Mimi's conv padding: `None` after a reset, replaced every frame | `_MimiState.previous` |
| State in a child module, so names nest | `FakeLMGen.lm_model` (a `StreamingContainer`) → `attn`, giving keys like `lm_model.attn.kv_cache.cache` |
| `set_streaming_state_inplace` reads the device from `next(module.parameters())` | Every fake owns a frozen `anchor` parameter |

Behaviour that makes the fakes useful as a test oracle:

- `FakeLMGen.step` output depends on the **whole valid memory** (`attn.mix()` sums the valid slots, weighted by position) **and on the global RNG** (`torch.randint`). A broken restore of either changes the output. `test_fakes.py` checks this explicitly.
- `FakeLMGen.step` returns `None` on the first frame, like LMGen's delay.
- `step_system_prompts_async` behaves like LMGen with `prefill_system_prompt=True`: one liveness check, then voice rows (`round(12.5 × voice_prompt_s)`), 5 silence rows, one row per text token, 6 silence rows, written without using the RNG. With `max_pinned_frames` set, a longer prompt raises a `ValueError` with **the same wording as PersonaPlex's `PinnedRingKVCache.pin`** (`... --max-pinned-frames ...`), which is what the server matches on. `prefill_delay_s` lets a test drop the client mid-prefill.
- `FakeMimi` maps one 1920-sample frame to 8 codes and back, with state that changes the codes.
- `FakeTokenizer` gives one id per whitespace word (never 0 or 3) and pieces that start with `▁`, like sentencepiece.

Factories: `make_fake_bundle(**lm_kwargs) -> ModelBundle` (two `FakeMimi`, one `FakeLMGen`, streaming at batch 1) and `make_test_script(tmp_path) -> Script` (six turns of 1 s tone plus 1 s reply window, so boundaries at 2, 4, ... s; two facts; a 1 s probe clip plus 1 s reply window; audio written to `tmp_path`).

### What each test file covers

| File | Covers |
|---|---|
| [`test_fakes.py`](../tests/test_fakes.py) | The fakes themselves: a state round trip through PersonaPlex's API reproduces output; output needs **both** state and RNG; the system prompt frame count and liveness check; `step` delay and shapes; Mimi round trip; tokenizer ids |
| [`test_snapshot.py`](../tests/test_snapshot.py) | Every tier round-trips exactly; restore keeps tensor identity (`data_ptr` unchanged, the CUDA graph property); a snapshot taken with a `None` field restores; `nbytes` counts only filled slots; a wrapped ring is saved whole; fp8 saves one byte per value and restores close; disk files and names; unsafe names rejected with nothing written; wrong shape or other module set raises `SnapshotMismatch` and leaves the modules untouched; `load_snapshot` in a "new process" (other RNG) restores like the original, fp8 included; a failed re-save leaves nothing restorable; fp8 with an empty ring |
| [`test_session_store.py`](../tests/test_session_store.py) | Expiry with a fake clock, eviction of the oldest, replacement without eviction, disk files deleted on eviction, expiry and replacement (but kept if reused), `pop`, `valid_session_id` accepted and rejected IDs |
| [`test_server.py`](../tests/test_server.py) | The server over a real websocket with real Opus (`sphn`) on the fakes: handshake, audio and `session_end` metrics; disconnect then restore continues without a reset; fresh resets; `session_not_found`; `prompt_mismatch` restores nothing; invalid IDs and bad requests; a drop during prefill saves nothing; a partial frame is dropped (never half a frame); a second client waits on the lock; disk-tier files; `prompt_too_long`; the fp8 option; restore in a "new process" from disk (`disk-cold`), with prompt mismatch and expiry; `source` reporting; `lock_wait_ms` reporting; a failed save drops the session |
| [`test_client.py`](../tests/test_client.py) | `run_session` against the real server on the fakes at pace 0: restore, fresh, text (the resume prompt reaches the model), text too long (`prompt_too_long`), none, disk, cpu-fp8, probe runs end after the probe window, `snapshot_params` for newproc, a newproc run with a stand-in restart (empty store, reset modules → `disk-cold`), and newproc without a hook raising |
| [`test_experiment.py`](../tests/test_experiment.py) | Config loading and validation, matrix sizes of the committed configs (`main` 50, `cap_sweep` 6, `age_sweep` 90, `newproc` 20), an end-to-end matrix on the fakes, resumability (each run written when done, finished runs skipped, torn line redone, config mismatch), scoring windows (normal and probe), summary rows and cost column, `restart` passed only to newproc, `saved_since`, infrastructure errors stop the matrix without recording, server error events are results, cost excludes lock wait, `mode_seeds`, pace validation and override, `same_outputs`, single-seed cells |
| [`test_prompt.py`](../tests/test_prompt.py) | The frame formula, question extraction and de-duplication, the resume prompt parts, `<system>` wrapping matches PersonaPlex, `check_budget`, fingerprint sensitivity and field separation |
| [`test_score.py`](../tests/test_score.py) | Recall variants and whole-word matching, the repeat threshold, re-greet detection |
| [`test_script.py`](../tests/test_script.py) | Loading and `turn_at`, missing turn times, `facts_summary`, the committed `interview_v1.yaml` is consistent (5 facts stated early, each fact's phrasing appears in its turn, probe turns valid, no real company names in the role prompt), wav round trip |
| [`test_tts.py`](../tests/test_tts.py) | `render_script` with a stub synthesiser: cumulative times, 24 kHz length, input unchanged, `save_script` round trip, the probe clip |

Two test helpers worth knowing: `test_server.py` builds a `Rig` (server, bundle, aiohttp `TestClient`, temp dir) and a `Conn` that speaks the wire protocol; `test_experiment.py` has a `stub_runs` fixture that replaces `run_session` with a fast stub to test the runner alone.

### Running tests

Install once (from the README): `uv venv --python 3.12 && uv pip install -e ".[dev]"`. The `moshi` package comes from the pinned PersonaPlex git dependency; the fakes import its `StreamingModule`.

Run one file, or one test:

```
uv run pytest tests/test_snapshot.py
uv run pytest tests/test_snapshot.py::test_roundtrip_each_tier
```

`tests/` has no `__init__.py` and no `conftest.py`; `from fakes import ...` works because pytest puts the test directory on `sys.path` in its default import mode. Async tests need no marker (`asyncio_mode = "auto"`). Prefer running the one file you changed over the whole suite.

---

## 8. Dependency map

Solid arrows are Python imports. Dashed arrows are subprocess calls or network connections.

```mermaid
flowchart LR
  subgraph pkg["src/duplexresume"]
    cli[cli.py]
    models[models.py]
    bundle[bundle.py]
    server[server.py]
    snapshot[snapshot.py]
    store[session_store.py]
    prompt[prompt.py]
    script[script.py]
    wav[wav.py]
    tts[tts.py]
    client[client.py]
    score[score.py]
    experiment[experiment.py]
  end
  subgraph ext["external"]
    moshi["moshi (PersonaPlex @16419a2)"]
    st[safetensors]
    sphn["sphn (Opus)"]
    aio[aiohttp]
    kokoro["kokoro (throwaway env only)"]
    modal[modal]
  end

  cli --> models & server & store
  models --> bundle
  models --> moshi
  bundle --> moshi
  server --> bundle & prompt & store & snapshot
  server --> sphn & aio
  store --> snapshot
  snapshot --> moshi & st
  client --> prompt & script & wav
  client --> sphn & aio
  experiment --> client & prompt & score & script
  score --> script
  tts --> script & wav
  tts -.lazy import.-> kokoro

  smoke[scripts/smoke.py] --> experiment & models & prompt & server & snapshot & wav
  render[scripts/render_tts.py] --> script & tts
  fakes[tests/fakes.py] --> bundle & script & wav
  fakes --> moshi

  app[modal_app.py] --> experiment
  app --> modal
  app -.subprocess.-> cli
  app -.subprocess.-> smoke
  app -.subprocess python -m moshi.server.-> moshi
  client -.websocket /api/chat.-> server
```

Two boundaries to keep in mind:

- `client.py`, `experiment.py`, `score.py`, `script.py`, `prompt.py`, `wav.py` and `tts.py` never import torch at module level. (`experiment.env_info` imports torch inside the function.)
- Nothing imports `moshi.server`. Only `modal_app.py::talk` runs it, as a separate process.

---

## 9. Where to change X

| I want to... | Change | Also update |
|---|---|---|
| **Add a reconnect mode** | `client.Mode` and `client.MODES` (also sets the summary's row order); `client._reconnect_params` for what the reconnect sends; `client.run_session` if the mode needs a hook like `restart` | A test in `test_client.py`; a config in `experiments/`; the mode table in the README and [05-experiments.md](05-experiments.md). `experiment.validate` picks up `MODES` automatically |
| **Add a restore variant of an existing tier** (e.g. `restore-gpu-fp8`) | Nothing in the client: `snapshot_params` parses `restore-<tier>[-<precision>]`. Add it to `Mode`/`MODES` | Server `parse_request` accepts only `bf16` and `fp8` |
| **Add a new precision** (e.g. int8) | `server.parse_request` (the allowed tuple), `ChatRequest.precision`; `snapshot.capture` (today a `fp8: bool`; it would need a format parameter), `_write_partial` and `_check` for dequantising and the dtype rule, the manifest `fp8` field | `test_snapshot.py`, `test_server.py::test_bad_request_rejected` |
| **Add a storage tier** | `snapshot.Tier`, `TIERS`; a branch in `capture` (store) and in `restore` (stage back); `snapshot_files` if the tier owns files the store must delete; `load_snapshot` if a new process must find it | `tests/test_snapshot.py` has its **own** `TIERS` list: add the tier there so the parametrised tests cover it. `server.parse_request` uses `snapshot.TIERS` automatically |
| **Add a text-stream metric** | A function in `score.py`; add it to the dict in `experiment.score_run` | A column in `experiment.summarize` (header, `columns` count, row values); `test_score.py`; `test_experiment.py::test_run_matrix_end_to_end_on_fakes` checks the exact score keys |
| **Add a timing field to the run record** | A field on `client.RunRecord` (with a default) and `record_fields` in `run_session`; if it comes from the server, add it to the `restored` event in `server._serve` | `summarize` if it should be in the table; `test_experiment.py` stub records |
| **Add a server-side metric** | `server._metric` call sites: `_save` (`saved`), `_session_end` (`session_end`) | `saved_since` only reads `saved` lines; keep `type`, `session_id` and `t` |
| **Change the scoring windows** | `experiment.REGREET_WINDOW_S`, `experiment._window_end`, the probe branch in `score_run` | `test_experiment.py::test_score_run_*` |
| **Add a new interview script** | A YAML like [`scripts/interview_v1.yaml`](../scripts/interview_v1.yaml) (role, voices, turns, facts with `stated_in_turn`, probe turns, `probe_text`, `audio_path`); render it with `scripts/render_tts.py` | `render_tts.py` hard-codes `DISCONNECT_POINTS_S` and `AGE_SWEEP_POINTS_S` for its checks; `modal_app.smoke` hard-codes `interview_v1.wav` and `interview_v1.timed.yaml`; point the experiment configs' `script:` at the new `.timed.yaml`; `test_script.py::test_interview_v1_is_consistent` is specific to v1 |
| **Add a new experiment** | A YAML in `experiments/`; run it with `modal run modal_app.py::experiment --config experiments/<file>.yaml` | A config test in `test_experiment.py` (matrix size); [05-experiments.md](05-experiments.md) |
| **Add a new helper script** | A file in `scripts/` that imports from `duplexresume` (the Modal image puts `src/` on `PYTHONPATH` and copies `scripts/`) | If it runs on Modal, a function in `modal_app.py` that runs it with `subprocess` from `ROOT` and calls `volume.commit()` |
| **Change the pinned-prompt cap** | Server `--max-pinned-frames` (also `models.load_bundle`) | The config's `max_pinned_frames` (only recorded; the server's value is what counts). The cap is in the fingerprint, so old snapshots stop matching |
| **Change session limits** | `--max-sessions`, `--session-ttl-s` | `SessionStore` defaults |
| **Change the wire protocol or events** | `server.KIND_*`, `_event`, `_fail`; `client._Conn.receive` | `test_server.py::Conn.read`; [03-protocol.md](03-protocol.md) |
| **Change the GPU or its price** | `modal_app.GPU`; `gpu_usd_per_s` in each config | `_claim` treats a changed config as a different run: use a new results directory |
| **Change pacing or the drain** | `client.DRAIN_IDLE_S`, `DRAIN_MAX_S`, `pace` in the config or `--pace` | Re-run `modal run modal_app.py::smoke` and check `pace_check.txt` before using a pace under 1 |
| **Support a new PersonaPlex commit** | The git pin in `pyproject.toml` and `uv.lock` | Re-check `snapshot._rings` (cache attribute names), the `ValueError` text the server matches for `prompt_too_long`, `bundle.frames_seen` (`_streaming_state.offset`), and the state shapes copied in `tests/fakes.py`; then run the smoke test on a GPU |
