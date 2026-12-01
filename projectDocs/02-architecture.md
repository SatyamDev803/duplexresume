# 02. Architecture

duplexresume is a small Python package built around a WebSocket server that runs PersonaPlex in
the same way as NVIDIA's own server, except that it saves the model's streaming state when a
client disconnects and writes it back when the same session reconnects. The server is supported by
a snapshot module (capture and restore in three storage tiers), a hybrid module that splices a new
pinned prompt into a restored cache, an in-memory session store with time and count limits, a
model loader, a CLI, a scripted client that plays a recorded interview and closes the connection
at a chosen point, an experiment runner, and a Modal app that runs server and client together in
one GPU container, with a standby server in a second container for the cross-machine experiment.
This page describes how these components fit
together, how a disconnect and reconnect pass through them, how the process and its threads are
organized, and where a session's state is held while the client is away.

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

Background terms (frame, KV cache, pinned prompt, CUDA graph) are defined in
[01-concepts.md](01-concepts.md). A file-by-file walk-through is in [08-code-tour.md](08-code-tour.md).

---

## 1. Components at a glance

| Component | File | Role |
|---|---|---|
| Session server | [`../src/duplexresume/server.py`](../src/duplexresume/server.py) | aiohttp WebSocket endpoint `/api/chat`. PersonaPlex's chat loop plus session IDs, a JSON event channel, save on disconnect, and restore or hybrid restore on reconnect. With `save_sessions=False` it is a standby that only restores. |
| Snapshot | [`../src/duplexresume/snapshot.py`](../src/duplexresume/snapshot.py) | `capture()` and `restore()` of the streaming state of all model modules, in tiers `gpu`, `cpu`, `disk`, optionally with fp8 KV caches. `load_snapshot()` rebuilds a disk snapshot in a new process. |
| Hybrid splice | [`../src/duplexresume/hybrid.py`](../src/duplexresume/hybrid.py) | Finds every `PinnedRingKVCache`, copies a pinned prefix out of it, and splices a new prefix into a restored, wrapped cache in place (`copy_prefix`, `splice_prefix`, `splice_all`). |
| Session store | [`../src/duplexresume/session_store.py`](../src/duplexresume/session_store.py) | In-memory map from session ID to saved entry. Time limit (TTL) and count limit; deletes disk files when an entry is removed. |
| Model bundle | [`../src/duplexresume/bundle.py`](../src/duplexresume/bundle.py) | Dataclass holding the two Mimi codecs, `LMGen` and the tokenizer. `modules()` names the three modules whose state constitutes a session. |
| Model loader | [`../src/duplexresume/models.py`](../src/duplexresume/models.py) | Downloads weights from `nvidia/personaplex-7b-v1`, builds the bundle with the system prompt prefilled and pinned, and warms up (which captures the CUDA graphs). Fetches NVIDIA's voice prompts. |
| Prompt helpers | [`../src/duplexresume/prompt.py`](../src/duplexresume/prompt.py) | `<system>` tag wrapping, the prompt-frame budget, the resume prompts for the `text` and `hybrid-gpu` modes, and the session fingerprints. |
| CLI | [`../src/duplexresume/cli.py`](../src/duplexresume/cli.py) | `duplexresume-server`: loads the bundle, builds the store and server, runs aiohttp. |
| Scripted client | [`../src/duplexresume/client.py`](../src/duplexresume/client.py) | Plays the rendered interview in real time, disconnects at a turn boundary, waits, reconnects in one of 10 modes, and records timings and transcripts. |
| Experiment runner | [`../src/duplexresume/experiment.py`](../src/duplexresume/experiment.py) | `duplexresume-exp`: expands a YAML config into runs, calls the client for each, scores, appends to `runs.jsonl`, resumes after preemption. See [05-experiments.md](05-experiments.md). |
| Standby loop | [`../src/duplexresume/standby.py`](../src/duplexresume/standby.py) | The second machine's side of the cross-machine control channel: answers reload requests and stops when asked or when the experiment container's heartbeat stops. Free of Modal, so it is tested with a dict and a fake clock. |
| Modal app | [`../modal_app.py`](../modal_app.py) | Functions `smoke`, `experiment`, `cap_sweep`, `standby`, `talk` and the local entrypoint `sweep`. Starts the server as a subprocess on `localhost:8998` and runs the client in the same container; for `restore-disk-remote` it also spawns a standby server in a second GPU container. |
| Smoke test | [`../scripts/smoke.py`](../scripts/smoke.py) | Direct capture and restore exactness check on the real model, without the server. See [04-snapshot-and-restore.md](04-snapshot-and-restore.md#9-the-exactness-check-scriptssmokepy). |

PersonaPlex itself (`moshi` at commit `16419a2`) is a dependency. The server reimplements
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
            Hyb["hybrid.py<br/>copy_prefix / splice_all"]
            Bundle["bundle.py<br/>ModelBundle"]
            Loader["models.py<br/>load_bundle, warmup"]
            Prompt["prompt.py<br/>fingerprint, system tags"]
            PP["PersonaPlex moshi 16419a2<br/>LMGen, MimiModel, StreamingModule"]

            CLI --> Loader --> Bundle
            CLI --> Server
            Server --> Store
            Server --> Snap
            Server --> Hyb
            Server --> Prompt
            Server --> Bundle
            Store --> Snap
            Bundle --> PP
            Snap --> PP
            Hyb --> PP
        end

        Client -- "WebSocket ws://localhost:8998/api/chat" --> Server
        Snap -- "disk tier" --> Tmp[("/tmp/snapshots<br/>container-local disk")]
        Server -- "JSONL metrics" --> Vol[("Volume duplexresume-data<br/>/data: HF cache, results")]
        Runner -- "runs.jsonl, record.json, model.wav" --> Vol
    end
    HF[("Hugging Face<br/>nvidia/personaplex-7b-v1")] -- "weights, voices.tgz" --> Loader
```

The server and the client run in one container and communicate over `localhost` (`modal_app.py`,
module docstring and `_start_server`). The server is a child process started with
`python -m duplexresume.cli`. Disk-tier snapshots are written to `/tmp/snapshots`,
"container-local disk, not the network Volume" (`LOCAL_SNAPSHOTS`), whereas results and the Hugging
Face cache (`HF_HOME=/data/hf`) are written to the Modal Volume. The one exception is an
experiment that contains `restore-disk-remote`: there every disk snapshot, including those of the
same-machine `restore-disk` control, is written to the Volume under `/data/xfer-snapshots/<name>`,
so that the standby server in a second container can read it (`XFER_DIR` and `_run_matrix`). The
GPU label in the diagram is the `GPU` constant in `modal_app.py`. The age sweep and the recap
ablation ran on 80 GB A100 cards, which have the same number of streaming multiprocessors and clock
rates but higher memory bandwidth (paper, Section IV-E; `env.json` of each results folder). The
`standby` and `talk` functions are not shown. `standby` is the second container of the
cross-machine experiment (Section 3, "Experiment runner and Modal app"), and `talk` runs NVIDIA's
own `moshi.server` for a live browser conversation and does not use duplexresume.

## 3. Each component in more detail

### Session server (`server.py`)

`SessionServer` holds the bundle, the store, the snapshot directory, the pinned-frame cap, the
metrics log path, the voice prompt directory, the `save_sessions` flag, one `asyncio.Lock` and a
set of running session tasks. Its only route is `GET /api/chat`.

Each WebSocket connection is handled as follows.

1. `handle_chat` accepts the WebSocket and then parses the query string (`parse_request`). A
   malformed request receives an error event and a close ([03-protocol.md](03-protocol.md)).
2. It starts `_serve_locked` as a separate asyncio task and awaits it through `asyncio.shield`.
   The code comment gives the reason: aiohttp cancels the handler when the client's connection
   drops, "which is exactly when the session must be saved". The shield keeps the session task
   alive past that cancellation, and the server holds a reference to the task in `_sessions`
   until it ends.
3. `_serve_locked` acquires the lock (one session at a time) and records how long it waited
   (`lock_wait_ms`).
4. `_serve` restores (`resume=restore`), restores and splices (`resume=hybrid`), or starts a
   fresh session. A fresh start seeds the RNG if requested, loads the voice and text prompt
   (`_system_prompt`), resets all modules, prefills the system prompt with
   `lm_gen.step_system_prompts_async`, and then resets `mimi`. A hybrid reconnect first restores
   the snapshot; if the ring has wrapped, `_hybrid` then runs the request's system prompt the
   fresh way, copies each layer's new pinned prefix, restores the snapshot again and splices the
   prefix in (Section 4 and [04-snapshot-and-restore.md](04-snapshot-and-restore.md#hybrid-restore-splicing-a-new-pinned-prefix)).
5. It sends the handshake byte `0x00`, followed by the `restored` event in the case of a restore.
6. `_stream` runs PersonaPlex's three loops (receive, model, send) until any of them ends.
7. If the request carried a `session_id` and the server saves sessions (`save_sessions`, true
   unless the CLI was given `--no-save`), `_save` captures the state in a worker thread
   (`asyncio.to_thread`), still under the lock, and stores it.
8. It appends a `session_end` metrics line.

### Snapshot (`snapshot.py`)

The snapshot module flattens each module's streaming state with PersonaPlex's
`_flatten_streaming_state`, stores only the filled KV slots before the ring wraps, copies the
result to the chosen tier, and on restore checks shapes and dtypes before writing anything back in
place. [04-snapshot-and-restore.md](04-snapshot-and-restore.md) gives the details.

### Session store (`session_store.py`)

The store is an `OrderedDict` from session ID to `(SessionEntry, time stored)`. A `SessionEntry`
holds the `Snapshot`, its prompt fingerprint, `frames_seen` and the wall-clock time `saved_at`. By
default the store keeps at most 4 sessions with a 900 s TTL (CLI flags `--max-sessions` and
`--session-ttl-s`). Its docstring states that no lock is needed because the server runs one session
at a time; Section 9 notes a qualification. Eviction rules are described in
[04-snapshot-and-restore.md](04-snapshot-and-restore.md#8-the-session-store-limits-and-eviction).

### Model bundle and loader (`bundle.py`, `models.py`)

`load_bundle` follows PersonaPlex's server startup. It downloads `config.json`, the Mimi weights
(loaded twice, as `mimi` and `other_mimi`), the SentencePiece tokenizer and the 7B weights; builds
`LMGen` with `prefill_system_prompt=True`, `pin_system_prompt=True` and `max_pinned_frames`; puts
all three modules into streaming mode for batch size 1 (`streaming_forever(1)`); and runs
`warmup`, four silent frames that also capture the CUDA graphs. The Hugging Face repository is
gated, so `HF_TOKEN` must be set.

`ModelBundle.modules()` returns `{"mimi", "other_mimi", "lm_gen"}`; these three keys are the unit
of a snapshot. `frames_seen()` reads `lm_gen._streaming_state.offset`, the number of frames LMGen
has taken since its last reset, system prompt included.

### Prompt helpers (`prompt.py`)

- `fingerprint(voice_prompt, text_prompt, max_pinned_frames)`: SHA-256 of those three values. A
  restore is refused with `prompt_mismatch` if the reconnecting client's fingerprint differs from
  the saved one, because the saved KV cache already contains a specific prompt.
- `voice_fingerprint(voice_prompt, max_pinned_frames)`: the same without the text prompt, which
  the hybrid replaces by design. Every save records it in the snapshot's `info`, and a hybrid
  reconnect is checked against it.
- `wrap_with_system_tags`: a copy of PersonaPlex's helper.
- `prompt_frames`, `check_budget`, `build_resume_prompt`, `build_hybrid_prompt`,
  `extract_questions`: used by the `text` and `hybrid-gpu` modes and the cap sweep
  ([05-experiments.md](05-experiments.md)).

### CLI (`cli.py`)

```
duplexresume-server --port 8998 --max-pinned-frames 512 \
    --snapshot-dir /tmp/snapshots --metrics-log logs/server.jsonl
```

| Flag | Default | Meaning |
|---|---|---|
| `--host` | `localhost` | Bind address. The help text reads "server and client share one container". |
| `--port` | `8998` | |
| `--max-pinned-frames` | `512` | Pinned system prompt cap. Part of the fingerprint. |
| `--snapshot-dir` | `snapshots` | Directory for disk-tier snapshots. |
| `--metrics-log` | `logs/server.jsonl` | JSONL metrics (Section 8). |
| `--voice-prompt-dir` | NVIDIA's `voices/` from the HF repo | Voice prompts are looked up here by bare file name. |
| `--hf-repo` | `nvidia/personaplex-7b-v1` | |
| `--device` | `cuda` | |
| `--max-sessions` | `4` | Store count limit. |
| `--session-ttl-s` | `900.0` | Store time limit. |
| `--no-save` | off | Never save sessions. A standby that only restores snapshots another server wrote to `--snapshot-dir` (cold load), and leaves that directory as it found it. |

At startup the CLI seeds all RNGs with `42424242` "as PersonaPlex's server does" and disables
autograd globally.

### Scripted client (`client.py`)

The client plays a rendered interview (24 kHz WAV) as 80 ms Opus frames, either in real time
(`pace=1`) or faster, and follows a `DisconnectPlan(at_s, gap_s, mode)`:

1. connect with the role and voice prompt (and, for `restore-*` and `hybrid-*` modes, a
   `session_id` and the tier);
2. stream up to the turn boundary nearest `at_s`, then drain, that is, wait until the server has
   been quiet for 0.25 s (at most 5 s);
3. close the WebSocket;
4. sleep for `gap_s` (for `restore-disk-newproc`, restart the server process first through the
   `restart` hook; for `restore-disk-remote`, call the `relocate` hook first, which returns the
   URL of a server on another machine);
5. reconnect with mode-specific parameters (`_reconnect_params`), to that other URL for
   `restore-disk-remote`, and stream the remainder.

It records `reconnect_ms` (connect to handshake), `first_audio_ms` (handshake to first model
audio), the fields of the `restored` event, and the text received before and after the boundary.
The session ID is the run ID, `"{mode}-{at:03d}-s{seed}"` (for example `restore-gpu-060-s1`),
which satisfies the session ID rules. Modes and scoring are described in
[05-experiments.md](05-experiments.md).

### Experiment runner and Modal app (`experiment.py`, `modal_app.py`)

The runner expands a YAML config into (disconnect point, seed, mode) runs, executes each with
`run_session`, scores it, and appends a line to `runs.jsonl` with an fsync, so that a preempted
Modal call resumes where it stopped. The Modal app connects the runner to a server subprocess and
provides two hooks. Both first wait until the server's metrics log contains a `saved` line for
the session written by the current process (`saved_since`).

- `restart`, for `restore-disk-newproc`, then terminates the server and starts a new one.
- `relocate`, for `restore-disk-remote`, then hands the session to a standby server in a second
  GPU container (container B). Container A commits the Volume, writes a `reload` request into a
  shared `modal.Dict`, and waits for B's acknowledgement; B reloads the Volume so that the new
  snapshot is visible there, and answers with its URL, which is exposed through a Modal tunnel
  (TLS, `wss://`). The client then reconnects to B, which cold-loads the snapshot. B is started
  with `--no-save`, so it never writes to the Volume while A does.

B is spawned once per experiment as a warm standby and has loaded the model before the first run
starts, so its boot time is not part of any reconnect. Its request loop
([`../src/duplexresume/standby.py`](../src/duplexresume/standby.py), `answer_requests`) ends when
A sends `stop`, or when A's heartbeat, a counter that A bumps every 10 s, has not changed for
120 s, which covers the case in which A is preempted or replaced before it can send `stop`.
Reproduction steps are in [07-reproduce.md](07-reproduce.md).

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

Several properties of this sequence follow from the code. The save takes place after the stream
ends, whatever the cause: `_serve` calls `_save` whenever the request carried a `session_id`,
whether the client closed cleanly or the network failed, and a restored session that ends is saved
again, replacing its entry. Audio received but short of a full 1920-sample frame is discarded at
save time and logged (`dropped_samples` in the `saved` metric). The model's state is always at a
frame boundary, because `_step` is synchronous and a cancelled task can therefore stop only between
frames (docstring of `_step`).

The model steps only when audio arrives, so it takes no steps during the gap, and the client's
script clock is paused as well (`client.py` docstring). Restore runs on the event loop thread
rather than in a worker thread (`restore` is called directly in `_serve`), so a disk restore blocks
the event loop for its duration. Finally, a reconnect that arrives while the previous session's
`_save` is still running waits on the lock, and the wait is reported as `lock_wait_ms` in the
`restored` event.

A `hybrid-gpu` run follows the same sequence with `resume=hybrid` and a different `text_prompt`
(the role followed by the facts stated so far). The fingerprint check compares only the voice
prompt and the cap (`voice_fingerprint`), because the text prompt is replaced by design. After the
restore, `_hybrid` reads the ring layout of the pinned caches (`ring_layout`). If the ring has not
wrapped, nothing has left the window and the reconnect stays a plain restore
(`hybrid_applied: false`). Otherwise it runs `_system_prompt` for the new prompt (reset and
prefill), copies each layer's new pinned prefix (`copy_prefix`), restores the snapshot a second
time and splices the prefixes in (`splice_all`). The `restored` event then also carries
`hybrid_applied`, `pinned_frames_before`, `pinned_frames_after`, `ring_dropped` and `hybrid_ms`.
In the experiments the prefill and splice took a median of 480 and 468 ms at the two wrapped
boundaries (paper, Section V-G). When the session ends it is saved under the new prompt's
fingerprint, so a later plain restore must send the hybrid prompt.

## 5. Process and threading model

The server is a single process with the following threads of execution.

| Thread | What runs there |
|---|---|
| **Event loop thread** (aiohttp, asyncio) | Accepting connections, parsing requests, the receive and send loops, every model step (`_step` is called synchronously from `model_loop`), the system prompt prefill, restore, and the hybrid splice. |
| **Worker thread** (default executor, via `asyncio.to_thread`) | `_save`: `capture()` plus the store update and the `saved` metric. |
| GPU | Kernels and CUDA graph replays launched from either thread. `capture` and `restore` call `torch.cuda.synchronize` so that their timings include the copies. |

Model steps block the event loop. While `_step` runs (about 58 ms at the median with CUDA graphs,
[01-concepts.md](01-concepts.md#8-cuda-graphs-and-why-restore-must-be-in-place)), no other
coroutine runs; the receive and send loops are scheduled between frames through
`await asyncio.sleep(0.001)`. This is PersonaPlex's design and is unchanged.

Saves do not block new connections. The comment in `_serve` gives the reason for the worker
thread: "a disk save can take seconds, and the event loop must keep accepting connections
meanwhile (a reconnect then waits on the lock, and that wait is measured and reported)." Because
the save holds the session lock, it runs while no session is stepping, so the worker thread and
the event loop never access the model concurrently. The session task survives the dropped
connection through `asyncio.shield`, and `_sessions` keeps a strong reference so that the task is
not garbage-collected.

In the Modal setup, one container holds two processes: the Modal function process (runner and
client, with its own asyncio loop) and the server subprocess. For `restore-disk-newproc`, the
function process terminates the server subprocess during the gap and starts a new one, which loads
the model again (`modal_app.py`, `restart`). For `restore-disk-remote`, a second container on
another GPU machine runs the `standby` function: a server subprocess bound to `0.0.0.0` with
`--no-save`, and the request loop of `standby.py` in the function process. Container A also runs a
daemon thread that bumps the heartbeat counter every 10 s.

## 6. One session at a time

`SessionServer.lock` is a single `asyncio.Lock`, and `_serve_locked` holds it for the whole
session: prompt prefill or restore, streaming, and the save. A second client that connects
meanwhile is accepted at the WebSocket level and its request is parsed, but it then waits on the
lock and receives no handshake until the first session has ended and been saved. The client allows
up to 300 s for the handshake (`HANDSHAKE_TIMEOUT_S`), a limit that "covers waiting on the server
lock and the prompt prefill".

This restriction is inherited from PersonaPlex's server. The model holds one streaming state
(batch size 1, `streaming_forever(1)`) and can therefore serve one conversation at a time;
[06-results.md](06-results.md#10-limitations) lists this among the limitations. Many saved
sessions can exist at once (up to `--max-sessions`), but only one can be live.

## 7. Where state lives during a gap

During a gap no session is running, and three pieces of state exist.

1. The live module tensors inside the bundle still hold the previous session's state. They are not
   cleared; the next session overwrites them, either by reset and prompt prefill (fresh) or by
   in-place copy (restore).
2. The `SessionEntry` in the store, in the server process's memory: fingerprint, `frames_seen`,
   `saved_at`, and the `Snapshot` object.
3. The snapshot payload, whose location depends on the tier:

| Tier | Where the tensors are | Also in memory | Survives server process restart? | Survives container end? | Measured save / restore at 50 frames (graphs on) |
|---|---|---|---|---|---|
| `gpu` | Cloned tensors in GPU memory, same device as the model | Non-tensor fields (`meta`), RNG state | No | No | 37 ms / 24 ms |
| `cpu` | Page-locked (pinned) host RAM | `meta`, RNG state | No | No | 442 ms / 31 ms |
| `disk` | Files under `--snapshot-dir` (`/tmp/snapshots` on Modal; the Volume in the cross-machine experiment): per-module `.safetensors` + `.json`, `extra.safetensors`, `manifest.json` | `meta`, RNG state, fp8 scales (`parts` is `None`) | Yes, if the manifest exists and the snapshot is younger than the TTL by wall clock (`_load_cold`, reported as `source: "disk-cold"`) | Not under `/tmp`, which is container-local; yes on the Volume | 615 ms / 147 ms |

Timings are from `../results-summary/smoke/graphs.json` (snapshot of 218 MiB). The snapshot grows
with the conversation until the ring wraps (1183 MiB at full ring); the tiers, the file format and
the fp8 variant are described in [04-snapshot-and-restore.md](04-snapshot-and-restore.md).

A `gpu` snapshot occupies GPU memory for as long as it is stored. The smoke test measured a peak of
18.7 GiB of GPU memory on the 40 GB card (`peak_gpu_memory_gib`). The store limits the number of
sessions (default 4), not their size in bytes, and the code does not check free GPU or host memory
before saving. Moving idle snapshots from GPU to host memory and disk is the same kind of tiering
that text-serving systems apply to KV caches, for example
[CachedAttention (Gao et al., 2024)](10-references.md#cachedattention) and
[Mooncake (Qin et al., 2024)](10-references.md#mooncake) (paper, Section VI-C).

`gpu` and `cpu` snapshots are lost when the process exits. Only `disk` snapshots survive a
restart, and a disk snapshot in a directory that another machine can read can be restored there.
Both cases were measured. In the new-process experiment the server was replaced during the gap
(median restart 24 s), and once the new process was running a reconnect took 257 and 426 ms at
the two boundaries, against 235 and 404 ms in the same process. In the cross-machine experiment a
standby server on a second GPU machine restored the snapshot from the Modal Volume. In both, the
model's text after the reconnect was identical token for token to that of a same-process disk
restore of the same seed, but moving the session through network storage interrupted it for a
median of 17.4 and 19.3 s from disconnect to handshake (the relocation ran inside the 5 s gap): committing the snapshot and making it visible on
the second machine took 7.2 and 12.0 s, and the reconnect, which includes loading the snapshot,
10.4 and 6.4 s (paper, Section V-B). This is a
migration of a session between machines, comparable to the migration of running requests between
instances in [Llumnix (Sun et al., 2024)](10-references.md#llumnix); direct transfer of snapshots
between machines, as in [Mooncake (Qin et al., 2024)](10-references.md#mooncake) and
[DéjàVu (Strati et al., 2024)](10-references.md#dejavu), is not implemented (paper, Section VI-C).
The model's own clock does not advance during the gap: no audio arrives, no steps are taken, and
`frames_seen` is the same before and after.

## 8. Metrics log

If `--metrics-log` is set, the server appends one JSON object per line, each with a `t` field (Unix
time), and fsyncs after every line (`_metric`):

| `type` | When | Fields |
|---|---|---|
| `saved` | After a successful save | `session_id`, `save_ms`, `snapshot_bytes`, `full_bytes`, `tier`, `fp8`, `frames_seen`, `dropped_samples`, `removed_sessions` |
| `save_failed` | `capture` raised | `session_id`, `error` (repr). The session's previous entry is also dropped. |
| `session_end` | After every session, saved or not | `session_id`, `resume`, `steps`, `step_ms_p50`, `step_ms_p95`, `step_ms_max`, `steps_over_80ms`; for `resume=hybrid` also `hybrid` with the five hybrid fields of the `restored` event |

The Modal app uses the `saved` lines to determine when the server can be terminated during a
`restore-disk-newproc` gap, and when the snapshot can be handed to the standby during a
`restore-disk-remote` gap (`saved_since` in `experiment.py`). The standby keeps its own metrics log
on container-local disk, because `volume.reload()` fails while a file on the Volume is open, and
appends it to `standby-server.jsonl` in the results folder when it stops.

## 9. Known gaps in the code

The following behaviors are visible in the code and may not be expected by a reader. None was
observed as a failure in the recorded results.

- Some restore failures are not converted into error events. `_serve` handles a missing entry (`session_not_found`) and a
  fingerprint mismatch (`prompt_mismatch`), but does not catch `SnapshotMismatch` from `restore()`,
  nor a malformed or wrong-version manifest in `load_snapshot()` (only `FileNotFoundError` is
  caught in `_load_cold`). Such an exception ends the session task, and the client receives no
  `0x03` error event. What the client observes in that case depends on aiohttp's handling of the
  exception and is not specified in this repository.
- The store is accessed from two threads. Its docstring states that it is touched only from the
  event loop, but `_save` (which calls `store.put` or `store.pop`) runs in a worker thread. Because
  of the session lock, no restore (`store.get`) runs at the same time, so this is safe under the
  current one-session design; it would require a lock if that design changed.
- Eviction is ordered by save time rather than by use. `get` does not move an entry to the end of the order, so the entry
  evicted to make room is the one saved longest ago, not the one used least recently.
- The restore path ignores `seed`, `tier` and `precision`. The snapshot's own tier and fp8 flag are used
  for the restore. The `tier` and `precision` sent on reconnect determine how the session is saved
  the next time it ends.
