# 02. Architecture

duplexresume is a small Python package around one idea: a WebSocket server that runs
PersonaPlex exactly the way NVIDIA's own server does, but that saves the model's streaming
state when a client leaves and writes it back when the same session reconnects. Around that
server sit a snapshot module (capture and restore in three storage tiers), an in-memory
session store with time and count limits, a model loader, a CLI, a scripted client that plays
a recorded interview and drops the connection on purpose, an experiment runner, and a Modal
app that runs server and client together in one GPU container. This document shows how those
pieces fit, how a disconnect and reconnect flow through them, how the process and its threads
are organised, and where a session's state lives while the client is away.

**Contents**

1. [Components at a glance](#1-components-at-a-glance)
2. [Component diagram](#2-component-diagram)
3. [Each component in more detail](#3-each-component-in-more-detail)
4. [Sequence: connect, talk, drop, gap, reconnect, restore](#4-sequence-connect-talk-drop-gap-reconnect-restore)
5. [Process and threading model](#5-process-and-threading-model)
6. [One session at a time](#6-one-session-at-a-time)
7. [Where state lives during a gap](#7-where-state-lives-during-a-gap)
8. [Metrics log](#8-metrics-log)
9. [Known gaps in the code](#9-known-gaps-in-the-code)

Background terms (frame, KV cache, pinned prompt, CUDA graph) are explained in
[01-concepts.md](01-concepts.md). A file-by-file walk is in [08-code-tour.md](08-code-tour.md).

---

## 1. Components at a glance

| Component | File | Role |
|---|---|---|
| Session server | [`../src/duplexresume/server.py`](../src/duplexresume/server.py) | aiohttp WebSocket endpoint `/api/chat`. PersonaPlex's chat loop plus session IDs, a JSON event channel, save on disconnect and restore on reconnect. |
| Snapshot | [`../src/duplexresume/snapshot.py`](../src/duplexresume/snapshot.py) | `capture()` and `restore()` of the streaming state of all model modules, in tiers `gpu`, `cpu`, `disk`, optionally with fp8 KV caches. `load_snapshot()` rebuilds a disk snapshot in a new process. |
| Session store | [`../src/duplexresume/session_store.py`](../src/duplexresume/session_store.py) | In-memory map from session ID to saved entry. Time limit (TTL), count limit, deletes disk files when an entry leaves. |
| Model bundle | [`../src/duplexresume/bundle.py`](../src/duplexresume/bundle.py) | Dataclass holding the two Mimi codecs, `LMGen` and the tokenizer. `modules()` names the three modules whose state makes up a session. |
| Model loader | [`../src/duplexresume/models.py`](../src/duplexresume/models.py) | Downloads weights from `nvidia/personaplex-7b-v1`, builds the bundle with the system prompt prefilled and pinned, warms up (which captures CUDA graphs). Fetches NVIDIA's voice prompts. |
| Prompt helpers | [`../src/duplexresume/prompt.py`](../src/duplexresume/prompt.py) | `<system>` tag wrapping, the prompt-frame budget, the resume prompt for `text` mode, and the session **fingerprint**. |
| CLI | [`../src/duplexresume/cli.py`](../src/duplexresume/cli.py) | `duplexresume-server`: loads the bundle, builds the store and server, runs aiohttp. |
| Scripted client | [`../src/duplexresume/client.py`](../src/duplexresume/client.py) | Plays the rendered interview in real time, disconnects at a turn boundary, waits, reconnects in one of 8 modes, records timings and transcripts. |
| Experiment runner | [`../src/duplexresume/experiment.py`](../src/duplexresume/experiment.py) | `duplexresume-exp`: expands a YAML config into runs, calls the client for each, scores, appends to `runs.jsonl`, resumes after preemption. See [05-experiments.md](05-experiments.md). |
| Modal app | [`../modal_app.py`](../modal_app.py) | Functions `smoke`, `experiment`, `cap_sweep`, `talk` and the local entrypoint `sweep`. Starts the server as a subprocess on `localhost:8998` and runs the client in the same container. |
| Smoke test | [`../scripts/smoke.py`](../scripts/smoke.py) | Direct capture/restore exactness check on the real model, no server. See [04-snapshot-and-restore.md](04-snapshot-and-restore.md#9-the-exactness-check-scriptssmokepy). |

PersonaPlex itself (`moshi` at commit `16419a2`) is a dependency. The server re-implements
PersonaPlex's `handle_chat` instead of importing `moshi.server`, because that module calls
`main()` at import time (docstrings of `server.py`, `models.py` and `prompt.py`).

## 2. Component diagram

```mermaid
flowchart LR
    subgraph Modal["Modal container: A100 40GB"]
        direction LR
        subgraph ClientSide["Function process"]
            Runner["experiment.py<br/>run_matrix"]
            Client["client.py<br/>run_session"]
            Runner --> Client
        end

        subgraph ServerProc["Server subprocess: duplexresume.cli"]
            direction TB
            CLI["cli.py<br/>main"]
            Server["server.py<br/>SessionServer"]
            Store["session_store.py<br/>SessionStore"]
            Snap["snapshot.py<br/>capture / restore / load_snapshot"]
            Bundle["bundle.py<br/>ModelBundle"]
            Loader["models.py<br/>load_bundle, warmup"]
            Prompt["prompt.py<br/>fingerprint, system tags"]
            PP["PersonaPlex moshi 16419a2<br/>LMGen, MimiModel, StreamingModule"]

            CLI --> Loader --> Bundle
            CLI --> Server
            Server --> Store
            Server --> Snap
            Server --> Prompt
            Server --> Bundle
            Store --> Snap
            Bundle --> PP
            Snap --> PP
        end

        Client -- "WebSocket ws://localhost:8998/api/chat" --> Server
        Snap -- "disk tier" --> Tmp[("/tmp/snapshots<br/>container-local disk")]
        Server -- "JSONL metrics" --> Vol[("Volume duplexresume-data<br/>/data: HF cache, results")]
        Runner -- "runs.jsonl, record.json, model.wav" --> Vol
    end
    HF[("Hugging Face<br/>nvidia/personaplex-7b-v1")] -- "weights, voices.tgz" --> Loader
```

Notes on the diagram:

- The server and the client run in **one container** and talk over `localhost`
  (`modal_app.py`, module docstring and `_start_server`). The server is a child process
  started with `python -m duplexresume.cli`.
- Disk-tier snapshots go to `/tmp/snapshots`, "container-local disk, not the network Volume"
  (`_start_server`). Results and the Hugging Face cache (`HF_HOME=/data/hf`) go to the Modal
  Volume.
- The `talk` function is not shown. It runs NVIDIA's own `moshi.server` for a live browser
  chat, not duplexresume.

## 3. Each component in more detail

### Session server (`server.py`)

`SessionServer` holds the bundle, the store, the snapshot directory, the pinned-frame cap, the
metrics log path, the voice prompt directory, one `asyncio.Lock` and a set of running session
tasks. Its only route is `GET /api/chat`.

For each WebSocket connection:

1. `handle_chat` accepts the WebSocket, then parses the query string (`parse_request`). A bad
   request gets an error event and a close ([03-protocol.md](03-protocol.md)).
2. It starts `_serve_locked` as **its own asyncio task** and awaits it through
   `asyncio.shield`. The comment explains why: aiohttp cancels the handler when the client's
   connection drops, "which is exactly when the session must be saved". The shield keeps the
   session task alive past that cancellation, and the server holds a reference to the task in
   `_sessions` until it ends.
3. `_serve_locked` takes the lock (one session at a time) and records how long it waited
   (`lock_wait_ms`).
4. `_serve` either **restores** (`resume=restore`) or **starts fresh**: seeds the RNG if asked,
   loads the voice and text prompt, resets all modules and prefills the system prompt with
   `lm_gen.step_system_prompts_async`, then resets `mimi`.
5. It sends the handshake byte `0x00`, and for a restore the `restored` event.
6. `_stream` runs PersonaPlex's three loops (receive, model, send) until any of them ends.
7. If the request had a `session_id`, `_save` captures the state in a worker thread
   (`asyncio.to_thread`), still under the lock, and stores it.
8. It appends a `session_end` metrics line.

### Snapshot (`snapshot.py`)

Flattens each module's streaming state with PersonaPlex's `_flatten_streaming_state`, saves
only filled KV slots before the ring wraps, copies to the chosen tier, and on restore checks
shapes and dtypes before writing anything back in place. Full detail in
[04-snapshot-and-restore.md](04-snapshot-and-restore.md).

### Session store (`session_store.py`)

An `OrderedDict` from session ID to `(SessionEntry, time stored)`. A `SessionEntry` is the
`Snapshot`, its prompt fingerprint, `frames_seen` and the wall-clock `saved_at`. Defaults: at
most 4 sessions, 900 s TTL (CLI flags `--max-sessions`, `--session-ttl-s`). The docstring notes
the store needs no lock because the server runs one session at a time; see Section 9 for a
caveat. Eviction rules are in
[04-snapshot-and-restore.md](04-snapshot-and-restore.md#8-the-session-store-limits-and-eviction).

### Model bundle and loader (`bundle.py`, `models.py`)

`load_bundle` mirrors PersonaPlex's server startup: it downloads `config.json`, the Mimi
weights (loaded twice, as `mimi` and `other_mimi`), the SentencePiece tokenizer and the 7B
weights; builds `LMGen` with `prefill_system_prompt=True`, `pin_system_prompt=True` and
`max_pinned_frames`; puts all three modules into streaming mode for batch size 1
(`streaming_forever(1)`); and runs `warmup`, four silent frames that also capture the CUDA
graphs. The Hugging Face repo is gated; `HF_TOKEN` must be set.

`ModelBundle.modules()` returns `{"mimi", "other_mimi", "lm_gen"}`: these three keys are the
unit of a snapshot. `frames_seen()` reads `lm_gen._streaming_state.offset`, the number of
frames LMGen has taken since its last reset, system prompt included.

### Prompt helpers (`prompt.py`)

- `fingerprint(voice_prompt, text_prompt, max_pinned_frames)`: SHA-256 of those three values.
  A restore is refused if the reconnecting client's fingerprint differs from the saved one
  (`prompt_mismatch`), because the saved KV cache already contains a specific prompt.
- `wrap_with_system_tags`: a copy of PersonaPlex's helper.
- `prompt_frames`, `check_budget`, `build_resume_prompt`, `extract_questions`: used by the
  `text` mode and the cap sweep ([05-experiments.md](05-experiments.md)).

### CLI (`cli.py`)

```
duplexresume-server --port 8998 --max-pinned-frames 512 \
    --snapshot-dir /tmp/snapshots --metrics-log logs/server.jsonl
```

| Flag | Default | Meaning |
|---|---|---|
| `--host` | `localhost` | Bind address. The help text: "server and client share one container". |
| `--port` | `8998` | |
| `--max-pinned-frames` | `512` | Pinned system prompt cap. Part of the fingerprint. |
| `--snapshot-dir` | `snapshots` | Where disk-tier snapshots go. |
| `--metrics-log` | `logs/server.jsonl` | JSONL metrics (Section 8). |
| `--voice-prompt-dir` | NVIDIA's `voices/` from the HF repo | Voice prompts are looked up here by bare file name. |
| `--hf-repo` | `nvidia/personaplex-7b-v1` | |
| `--device` | `cuda` | |
| `--max-sessions` | `4` | Store count limit. |
| `--session-ttl-s` | `900.0` | Store time limit. |

At startup it seeds all RNGs with `42424242` "as PersonaPlex's server does", and disables
autograd globally.

### Scripted client (`client.py`)

Plays a rendered interview (24 kHz WAV) as 80 ms Opus frames, either in real time (`pace=1`)
or faster, and follows a `DisconnectPlan(at_s, gap_s, mode)`:

1. connect with the role and voice prompt (and, for `restore-*` modes, a `session_id` and the
   tier);
2. stream up to the turn boundary nearest `at_s`, then **drain**: wait until the
   server has been quiet for 0.25 s (at most 5 s);
3. close the WebSocket (the "drop");
4. sleep `gap_s` (for `restore-disk-newproc`, restart the server process first);
5. reconnect with mode-specific parameters (`_reconnect_params`) and stream the rest.

It records `reconnect_ms` (connect to handshake), `first_audio_ms` (handshake to first model
audio), the `restored` event's fields, and the text received before and after the boundary.
The session ID is the run ID, `"{mode}-{at:03d}-s{seed}"` (for example `restore-gpu-060-s1`),
which is a valid session ID. Modes and scoring are covered in
[05-experiments.md](05-experiments.md).

### Experiment runner and Modal app (`experiment.py`, `modal_app.py`)

The runner expands a YAML config into (disconnect point, seed, mode) runs, executes each with
`run_session`, scores it and appends a line to `runs.jsonl` with an fsync, so a preempted
Modal call resumes where it stopped. The Modal app wires the runner to a server subprocess and
provides the `restart` hook for `restore-disk-newproc`: it waits until the server's metrics log
shows a `saved` line for that session (`saved_since`), then terminates the server and starts a
new one. Reproduction steps are in [07-reproduce.md](07-reproduce.md).

## 4. Sequence: connect, talk, drop, gap, reconnect, restore

The diagram follows one `restore-gpu` run. Function names are from `server.py` and
`snapshot.py`.

```mermaid
sequenceDiagram
    autonumber
    participant C as Client (client.py)
    participant H as handle_chat
    participant S as Session task (_serve)
    participant M as Models (mimi, other_mimi, lm_gen)
    participant T as Worker thread (_save)
    participant St as SessionStore

    Note over C,St: Connect
    C->>H: WS /api/chat?text_prompt=...&voice_prompt=NATF2.pt&seed=1&session_id=restore-gpu-060-s1&tier=gpu
    H->>H: parse_request
    H->>S: create_task(_serve_locked), await shield(task)
    S->>S: acquire lock (lock_wait_ms)
    S->>M: seed_all(1), load prompts, reset_streaming()
    S->>M: step_system_prompts_async (prefill and pin prompt)
    S->>M: mimi.reset_streaming()
    S-->>C: 0x00 handshake

    Note over C,St: Talk (one model step per 80 ms frame)
    loop every frame
        C->>S: 0x01 Opus audio
        S->>M: _step: mimi.encode, lm_gen.step, mimi.decode
        S-->>C: 0x01 Opus audio
        S-->>C: 0x02 text piece (when not padding)
    end

    Note over C,St: Drop
    C->>C: drain (server quiet for 0.25 s)
    C--xH: WebSocket closes
    H--xH: aiohttp cancels handler (shield keeps session task alive)
    S->>S: recv_loop ends, live.close = True, other loops stop
    S->>T: asyncio.to_thread(_save), lock still held
    T->>M: capture(modules, tier=gpu): flatten, trim filled slots, clone, sync
    T->>St: put(session_id, SessionEntry)
    T->>T: metrics: saved
    S->>S: metrics: session_end, release lock

    Note over C,St: Gap (5 s): no audio, model takes no steps
    Note over St: snapshot held in GPU memory by the store entry

    Note over C,St: Reconnect
    C->>H: WS /api/chat?...same prompts...&session_id=restore-gpu-060-s1&resume=restore&tier=gpu
    H->>S: new session task
    S->>S: acquire lock (waits if the save is still running)
    S->>St: get(session_id)
    St-->>S: SessionEntry (or None: try disk-cold, else session_not_found)
    S->>S: compare fingerprint (else prompt_mismatch)
    S->>M: restore: check, reset, copy in place, set RNG, sync
    S-->>C: 0x00 handshake
    S-->>C: 0x03 {"type":"restored", restore_ms, snapshot_bytes, ...}
    loop every frame
        C->>S: 0x01 Opus audio
        S-->>C: 0x01 audio, 0x02 text
    end
```

Points the diagram makes explicit:

- **The save happens after the stream ends, for any end.** `_serve` calls `_save` whenever the
  request carried a `session_id`, whether the client closed cleanly or the network failed. A
  restored session that ends is saved again, replacing its entry.
- **Partial frames are dropped.** Audio received but short of a full 1920-sample frame is
  discarded at save time and logged (`dropped_samples` in the `saved` metric). The model's
  state is always at a frame boundary because `_step` is synchronous: a cancelled task can only
  stop between frames (docstring of `_step`).
- **The gap is free for the model.** The model steps only when audio arrives, so during the gap
  it takes no steps; the client's script clock pauses too (`client.py` docstring).
- **Restore runs on the event loop thread**, not in a worker thread (`restore` is called
  directly in `_serve`). A disk restore therefore blocks the event loop for its duration.
- **The reconnect waits for the save.** If the reconnect arrives while the previous session's
  `_save` is still running, it waits on the lock; the wait is reported as `lock_wait_ms` in the
  `restored` event.

## 5. Process and threading model

One server process. Inside it:

| Thread | What runs there |
|---|---|
| **Event loop thread** (aiohttp, asyncio) | Accepting connections, parsing requests, the receive and send loops, **every model step** (`_step` is called synchronously from `model_loop`), the system prompt prefill, and **restore**. |
| **Worker thread** (default executor, via `asyncio.to_thread`) | `_save`: `capture()` plus the store update and the `saved` metric. |
| GPU | Kernels and CUDA graph replays launched from either thread. `capture` and `restore` call `torch.cuda.synchronize` so their timings include the copies. |

Consequences worth knowing:

- **Model steps block the event loop.** While `_step` runs (about 58 ms p50 with CUDA graphs,
  [01-concepts.md](01-concepts.md#8-cuda-graphs-and-why-restore-must-be-in-place)), no other
  coroutine runs. The receive and send loops get their turn between frames through
  `await asyncio.sleep(0.001)`. This is PersonaPlex's design, unchanged.
- **Saves do not block new connections.** The comment in `_serve` gives the reason for the worker
  thread: "a disk save can take seconds, and the event loop must keep accepting connections
  meanwhile (a reconnect then waits on the lock, and that wait is measured and reported)."
- **The save runs while no session is stepping**, because it holds the session lock. So the
  worker thread and the event loop never touch the model at the same time.
- **The task survives the dropped connection** through `asyncio.shield`, and `_sessions` keeps a
  strong reference so the task is not garbage-collected.

In the Modal setup there are two processes in one container: the Modal function process
(runner and client, its own asyncio loop) and the server subprocess. For
`restore-disk-newproc`, the function process kills the server subprocess during the gap and
starts a new one, which loads the model again (`modal_app.py`, `restart`).

## 6. One session at a time

`SessionServer.lock` is a single `asyncio.Lock`. `_serve_locked` holds it for the whole
session: prompt prefill or restore, streaming, and the save. A second client that connects
meanwhile is accepted at the WebSocket level and parsed, then **waits** on the lock. It gets
no handshake until the first session has ended and been saved. The client allows up to 300 s
for the handshake (`HANDSHAKE_TIMEOUT_S`), "covers waiting on the server lock and the prompt
prefill".

This is inherited from PersonaPlex's server: the model holds one streaming state (batch size 1,
`streaming_forever(1)`), so it can serve one conversation at a time. The README lists "One
session at a time, as in PersonaPlex; no batching" under Limits. Many *saved* sessions can
exist at once (up to `--max-sessions`); only one can be *live*.

## 7. Where state lives during a gap

During a gap, nothing is running. Three things exist:

1. The **live module tensors** inside the bundle still hold the old session's state. They are
   not cleared. The next session overwrites them, by reset and prompt prefill (fresh) or by
   in-place copy (restore).
2. The **`SessionEntry`** in the store (in the server process's memory): fingerprint,
   `frames_seen`, `saved_at`, and the `Snapshot` object.
3. The **snapshot payload**, whose home depends on the tier:

| Tier | Where the tensors are | Also in memory | Survives server process restart? | Survives container end? | Measured save / restore at 50 frames (graphs on) |
|---|---|---|---|---|---|
| `gpu` | Cloned tensors in GPU memory, same device as the model | Non-tensor fields (`meta`), RNG state | No | No | 37 ms / 24 ms |
| `cpu` | Page-locked (pinned) host RAM | `meta`, RNG state | No | No | 442 ms / 31 ms |
| `disk` | Files under `--snapshot-dir` (`/tmp/snapshots` on Modal): per-module `.safetensors` + `.json`, `extra.safetensors`, `manifest.json` | `meta`, RNG state, fp8 scales (`parts` is `None`) | Yes, if the manifest exists and the snapshot is younger than the TTL by wall clock (`_load_cold`, reported as `source: "disk-cold"`) | No: `/tmp` is container-local | 615 ms / 147 ms |

Timings are from `../results-summary/smoke/graphs.json` (snapshot of 218 MiB). The snapshot
size grows with the conversation until the ring wraps (1183 MiB at full ring); the tiers, file
format and the fp8 variant are covered in
[04-snapshot-and-restore.md](04-snapshot-and-restore.md).

What this means in practice:

- A `gpu` snapshot costs GPU memory for as long as it is stored. The smoke test measured a peak
  of 18.7 GiB of GPU memory on the 40 GB card (`peak_gpu_memory_gib`). The store limits the
  **number** of sessions (default 4), not their bytes; the code does not check free GPU or host
  memory before saving.
- `gpu` and `cpu` snapshots die with the process. Only `disk` survives a restart, and only on
  the same machine. Moving a session to another machine is not implemented or measured (README
  "Limits").
- The model's own clock does not move during the gap. No audio arrives, so no steps are taken
  and `frames_seen` is the same before and after.

## 8. Metrics log

If `--metrics-log` is set, the server appends one JSON object per line, each with a `t`
(Unix time) field, and fsyncs after every line (`_metric`):

| `type` | When | Fields |
|---|---|---|
| `saved` | After a successful save | `session_id`, `save_ms`, `snapshot_bytes`, `full_bytes`, `tier`, `fp8`, `frames_seen`, `dropped_samples`, `removed_sessions` |
| `save_failed` | `capture` raised | `session_id`, `error` (repr). The session's previous entry is also dropped. |
| `session_end` | After every session, saved or not | `session_id`, `resume`, `steps`, `step_ms_p50`, `step_ms_p95`, `step_ms_max`, `steps_over_80ms` |

The Modal app uses the `saved` lines to know when it is safe to kill the server during a
`restore-disk-newproc` gap (`saved_since` in `experiment.py`).

## 9. Known gaps in the code

These are behaviours visible in the code that a reader might not expect. They are listed so
nobody has to rediscover them; none was observed as a failure in the recorded results.

- **Some restore failures are not turned into error events.** `_serve` handles a missing entry
  (`session_not_found`) and a fingerprint mismatch (`prompt_mismatch`), but does not catch
  `SnapshotMismatch` from `restore()`, nor a malformed or wrong-version manifest in
  `load_snapshot()` (only `FileNotFoundError` is caught in `_load_cold`). Such an exception ends
  the session task; the client gets no `0x03` error event. What the client sees then is up to
  aiohttp's handling of the exception and is not specified in this repo.
- **The store is touched from two threads.** The store's docstring says it is only touched from
  the event loop, but `_save` (which calls `store.put` or `store.pop`) runs in a worker thread.
  The session lock means no restore (`store.get`) runs at the same time, so this is safe in the
  current one-session design; it would need a lock if that changed.
- **Eviction order is by save time, not by use.** `get` does not move an entry to the end of the
  order, so the entry evicted to make room is the one saved longest ago, not the one used least
  recently.
- **The `restore` path ignores `seed`, `tier` and `precision` for loading.** The snapshot's own
  tier and fp8 flag are used to restore. The `tier` and `precision` sent on reconnect decide how
  the session is saved the *next* time it ends.
