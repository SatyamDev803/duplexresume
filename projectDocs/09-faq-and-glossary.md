# 09. FAQ and glossary

This page answers the questions newcomers and reviewers ask most about duplexresume, and defines every term the project uses. duplexresume saves the full streaming state of NVIDIA PersonaPlex 7B (a full-duplex speech model built on Kyutai Moshi) when a client's connection drops, and writes it back into the running model when the same session reconnects. It measures that against re-sending a text summary and against a fresh session, using a scripted, fictional job interview. Every answer below points at the code, the configs, [`results-summary/`](../results-summary/) or the preprint ([`paper/duplexresume.pdf`](../paper/duplexresume.pdf)). Where the sources disagree or something was not measured, the answer says so. Numbers come from one NVIDIA A100-SXM4 40GB on Modal, PersonaPlex at commit `16419a2`, PyTorch 2.4.1+cu121, at pace 1 ([`results-summary/main/env.json`](../results-summary/main/env.json)).

**Contents**

1. [FAQ](#faq)
   - [The idea](#the-idea): problem, text replay, exactness, recall after 200 s, the `none` control
   - [Cost and capacity](#cost-and-capacity): reconnect cost, snapshot size, one session at a time, other machines, restarts
   - [Design choices](#design-choices): in-place restore, `moshi.server`, filled slots, fingerprint, failures, lock wait
   - [Experiment method](#experiment-method): pace, float8, re-greeting, seeds, text summary, scoring, boundaries, script time
   - [Limits and practice](#limits-and-practice): what is not measured, running without a GPU, the fictional interview
2. [Glossary](#glossary)

Sibling docs: [01-concepts.md](01-concepts.md) · [02-architecture.md](02-architecture.md) · [03-protocol.md](03-protocol.md) · [04-snapshot-and-restore.md](04-snapshot-and-restore.md) · [05-experiments.md](05-experiments.md) · [06-results.md](06-results.md) · [07-reproduce.md](07-reproduce.md) · [08-code-tour.md](08-code-tour.md)

---

## FAQ

### The idea

#### What problem does this solve?

A full-duplex speech model listens and speaks at the same time. Its whole memory of the conversation is its own streaming state, mostly a KV cache over a window of 80 ms audio frames. If the server ties that state to the client's connection, a dropped connection loses the conversation. duplexresume captures the state when the connection drops ([`server.py`](../src/duplexresume/server.py) `_save`) and writes it back when a client reconnects with the same `session_id` and `resume=restore`. The model then carries on from the exact frame where it stopped.

#### Why not just re-send a text summary ("text replay")?

Text replay is cheap and survives anything, and it does win in one case (see the next question but one). But it has three measured costs:

| | Restore (GPU tier) | Text replay | Source |
|---|---|---|---|
| Median reconnect time (client reconnect to handshake) | 31 ms | 677 ms | paper, Figure 1, both experiments pooled |
| Re-greeted the user after the reconnect | 0 of 49 runs | 56 of 56 (with fresh) | paper, Section 5.3 |
| GPU cost per 1,000 reconnects | about $0.02 | about $0.39 | paper, Section 5.2 |

Text replay is slower because it is a new session: the server resets the model and prefills a longer system prompt ([`server.py`](../src/duplexresume/server.py) `_serve`, fresh branch). It restarts the dialogue, so the model greets the user again. And a summary carries facts, not who said what, the turn in progress, or the voice and register. In the project, the summary is even a best case, because it comes from the script ([`script.facts_summary`](../src/duplexresume/script.py)).

#### Is restore exact?

Yes, for the three bf16 tiers, as measured by the smoke test. After 50 frames, it saves, takes 20 steps (tokens A), restores, and takes the same 20 steps again (tokens B). GPU, CPU and disk tiers gave A == B on all 20 steps, with CUDA graphs on and off. The CPU tier was also exact after 2100 frames, past the 2048-slot ring wrap ([`results-summary/smoke/graphs.json`](../results-summary/smoke/graphs.json), [`no-graphs.json`](../results-summary/smoke/no-graphs.json); [`scripts/smoke.py`](../scripts/smoke.py)). The wrapped case was run only for the CPU tier.

Exact means "the model continues as if never interrupted, given the same next input frames". Three things make it so in the code: every tensor of the three streaming modules is saved (only masked, unused ring slots are skipped), the RNG state is saved and restored, and the restore writes into the same tensors the CUDA graphs use. The float8 option is not exact (see below).

#### If restore is exact, why do restore runs score differently from the `none` control?

Because the *inputs* around the drop are not identical, and sampling then diverges. The restored state equals the state at the moment of the save. But in a disconnecting run:

- the client drains before hanging up, and the `none` run does not ([`client.py`](../src/duplexresume/client.py) `stream(..., drain=k is not None)`);
- the last Opus frames before a disconnect are not flushed (README, "Limits"), and a partial frame left in the server's buffer is dropped and logged as `dropped_samples` ([`server.py`](../src/duplexresume/server.py) `_save`);
- the reconnect starts a new Opus stream.

So "exact" is a claim about the restore, not about the whole run matching the control. In the results, the three exact tiers with the same seed do match each other: `restore-gpu-060-s1`, `restore-cpu-060-s1` and `restore-disk-060-s1` all scored the same facts (recall 0.80), and the three at 200 s all scored 0.00 ([`results-summary/main/runs.jsonl`](../results-summary/main/runs.jsonl)). That is why the main experiment runs the CPU and disk tiers on one seed only.

> **RNG state.** The snapshot also saves and restores the random-number generator state: `Snapshot.rng_cpu` and `rng_cuda`, set back at the end of `restore` ([`snapshot.py`](../src/duplexresume/snapshot.py)), and written to `<stem>.extra.safetensors` on disk.

#### Why does restore lose facts after about 200 s?

Because restore can only give back what the model still holds, and the model's memory is a ring that forgets. The numbers:

- The LM's KV cache is a ring of 2048 positions, 163.84 s at 12.5 frames per second (paper, Section 2.1).
- The system prompt is pinned in the first slots. In these runs it took about 120 frames: a save at the 65.75 s boundary reported `frames_seen` 942, and 65.75 s is 822 frames of user audio (paper, Sections 2.1 and 3.1).
- So the sliding part covers roughly the last 154 s. The candidate states all five facts by 44 s, so they leave the window around 198 s.

Recall at the 206.5 s boundary was still near the control's, though. The paper's explanation, which it says it has not tested directly: the model's own recap after the 65.75 s turn (at about 71 to 83 s) restates the facts and keeps them in the window until roughly 225 to 237 s. By the 238.5 s boundary that recap has left too, and restore drops to 0.08, the same as the uninterrupted control, while text replay holds at 0.52 (p = 0.024) ([`results-summary/age_sweep/summary.md`](../results-summary/age_sweep/summary.md); paper, Section 6.1).

The comment in [`experiments/age_sweep.yaml`](../experiments/age_sweep.yaml) predicted the crossover near (2048 − pinned prompt frames) / 12.5 s, "about 123 s at the 512-frame cap". That figure uses the cap (the maximum), not the actual prompt length of about 120 frames, so it is not the estimate the paper uses.

#### Why compare each mode with `none` and not on its own?

Two reasons, both from the README "Limits" and the paper:

1. **Training length.** PersonaPlex was trained on at most 2048 frames (163.84 s). Disconnects at 200 s and later also test the model past that length, so a drop in recall can come from length alone. `none` is the same conversation without a disconnect at the same point.
2. **Question wording matters.** The same uninterrupted session recalled 0.12 of the facts at 206.5 s with the script's own question, and 0.56 with the age-sweep question; at 65.75 s, 0.68 and 0.28 (paper, Section 5.5). So modes are only compared under the same question, and the main experiment and age sweep are never compared with each other.

### Cost and capacity

#### What does a reconnect cost?

The summary's "$ per 1k reconnects" column is the median of `(reconnect_ms − lock_wait_ms + restart_ms) / 1000 × gpu_usd_per_s × 1000` ([`experiment._cost`](../src/duplexresume/experiment.py)), with `gpu_usd_per_s: 0.000583` (about $2.10 per hour for an A100 40GB on Modal, per the config comment). The lock wait is subtracted because it is the previous session's save, not this reconnect.

| Mode | $ per 1k reconnects (per cell) |
|---|---|
| restore-gpu | 0.02 to 0.03 |
| restore-cpu, restore-cpu-fp8 | 0.03 to 0.04 |
| restore-disk | 0.08 to 0.11 |
| fresh | 0.19 |
| text | 0.34 to 0.44 |

Source: [`results-summary/main/summary.md`](../results-summary/main/summary.md), [`age_sweep/summary.md`](../results-summary/age_sweep/summary.md). This is GPU time only. It does not count the memory that holds idle snapshots. The paper reports that all 140 runs, with the smoke test, a pilot and a short live session, used $20.17 of GPU credit.

#### How much memory does a saved session take?

It grows with the conversation until the ring wraps, then stays at the full size:

| Point | Exact snapshot | float8 snapshot | Source |
|---|---|---|---|
| 50 frames | 218 MiB | 170 MiB | smoke test |
| 942 frames (65.75 s boundary) | 629.9 MiB | 371.3 MiB | main summary |
| Ring full (2100 frames, 206.5 s) | 1183.4 MiB | 648.0 MiB | smoke test, main summary |

The live state is 1183.4 MiB (`full_state_mib`). Before the wrap the snapshot is smaller because only filled ring slots are saved. Peak GPU memory for the server was 18.7 GiB on a 40 GB card ([`results-summary/smoke/graphs.json`](../results-summary/smoke/graphs.json)). The store keeps at most `--max-sessions` (default 4) for `--session-ttl-s` (default 900 s) ([`cli.py`](../src/duplexresume/cli.py)). How many idle sessions fit on a GPU or host was not measured.

#### Why does the server run one session at a time?

Because PersonaPlex's server does, and this server mirrors it. The model is built for batch size 1 (`streaming_forever(1)` in [`models.py`](../src/duplexresume/models.py)), its CUDA graphs are captured for that shape, and there is one set of streaming modules per process. [`server.py`](../src/duplexresume/server.py) holds an `asyncio.Lock` around each session (`_serve_locked`). The same lock makes a reconnect wait until the previous session's save has finished. Batching several sessions is out of scope (README, "Limits").

#### Can a session move to another machine?

Not measured. What the code supports:

- The disk tier is self-describing: per-module `.safetensors` and `.json`, `<stem>.extra.safetensors` (RNG, fp8 scales) and a manifest written last ([`snapshot.capture`](../src/duplexresume/snapshot.py)). `load_snapshot` rebuilds it in a new process.
- The server finds such a snapshot only in its own `--snapshot-dir`, by session ID (`_load_cold`).
- Before restoring, it checks the fingerprint (voice name, text prompt, cap) and every tensor's shape and dtype.

So copying the files to another machine with the same model, commit and settings is the obvious path, but nothing tests it. The saved CUDA RNG state comes from the original device, and whether the next tokens would match on different hardware is unknown. The README and paper both list moving a session across machines as not measured.

#### What happens if the server process restarts during the gap?

If the session was saved on the **disk** tier, the new process can restore it: the in-memory store is empty, so `_serve` falls back to `_load_cold`, which reads the manifest and applies the same TTL using the wall-clock `saved_at`. The `restored` event then says `source: "disk-cold"`. This is the `restore-disk-newproc` mode, and the tests cover it ([`tests/test_server.py`](../tests/test_server.py) `test_restore_in_new_process_*`, [`tests/test_client.py`](../tests/test_client.py)). On Modal, the restart hook waits for the old process's `saved` line before killing it ([`modal_app.py`](../modal_app.py) `restart`).

GPU and CPU tier snapshots live in process memory and are lost. Note that [`experiments/newproc.yaml`](../experiments/newproc.yaml) exists but no results for it are in `results-summary/`, and the paper lists "restarting the server process during the gap" as not measured.

### Design choices

#### Why restore "in place" instead of just assigning the saved tensors?

CUDA graphs. A step must fit in 80 ms; with graphs the median step was 57.6 ms (p95 62.2 ms), without them 318 ms (p95 373 ms), and 4520 steps ran over budget ([`results-summary/smoke/`](../results-summary/smoke/)). A captured graph reads and writes fixed device buffers. If restore put new tensor objects into the state, the graph would keep using the old memory. So [`snapshot.restore`](../src/duplexresume/snapshot.py) uses PersonaPlex's `set_streaming_state_inplace`, which copies into the existing tensors. The test `test_restore_keeps_tensor_identity` checks that the `data_ptr` does not change.

#### Why does the code never import `moshi.server`?

Because that module calls `main()` at import time: it parses `sys.argv` and starts a server. The pieces needed from it are copied instead: `wrap_with_system_tags` in [`prompt.py`](../src/duplexresume/prompt.py), `seed_all` and the chat handler's loops in [`server.py`](../src/duplexresume/server.py), the loading and warmup in [`models.py`](../src/duplexresume/models.py). The Modal `talk` function does run `moshi.server`, but as a separate process.

#### Why save only the filled slots of the KV cache?

Before the ring wraps, PersonaPlex treats slots `[0, end_offset)` as valid and masks the rest. Saving only the filled slots and writing them back into the same positions is exact; the stale remainder stays masked. It makes early snapshots much smaller: 218 MiB after 50 frames instead of 1183 MiB. Once the ring wraps, every slot is valid and the whole cache is saved ([`snapshot._rings`](../src/duplexresume/snapshot.py), `capture`; tests `test_capture_saves_only_filled_slots`, `test_wrapped_ring_is_saved_whole_and_roundtrips`).

#### How does the server know a snapshot belongs to this conversation's prompt?

By a fingerprint: sha256 of the JSON list `[voice_prompt, text_prompt, max_pinned_frames]` ([`prompt.fingerprint`](../src/duplexresume/prompt.py)). The reconnect must send the same voice and text prompt, and the server must run with the same cap. Otherwise the server sends `prompt_mismatch` and restores nothing. Separately, `snapshot._check` compares every field, shape and dtype before touching the model, so a snapshot that does not fit raises `SnapshotMismatch` and leaves the model unchanged.

#### What happens if a save fails, or the client drops during the prompt prefill?

- **Drop during prefill:** the session is not saved. `_serve` checks `is_alive()` before the handshake and returns without saving (`test_drop_during_prefill_saves_nothing`).
- **Save fails** (for example disk full): the server removes the session from the store, deleting its files, and writes a `save_failed` metric. *Why drop the older snapshot too:* a disk save rewrites the previous snapshot's files in place, so the old one can no longer be trusted. A later restore gets `session_not_found` (`test_failed_save_drops_the_session`).
- **Crash halfway through a disk save:** the manifest is deleted first and written last, so a half-written snapshot is never found by `load_snapshot`.

#### What if a client reconnects while the previous save is still running?

It waits. The save runs in a worker thread but under the session lock, so the event loop keeps accepting connections and the reconnect queues on the lock. The wait is reported as `lock_wait_ms` in the `restored` event and subtracted from the cost. In the committed runs it was a few microseconds (for example 0.004 ms in [`results-summary/main/runs.jsonl`](../results-summary/main/runs.jsonl)), because the client's 5 s gap is longer than the save.

### Experiment method

#### Why do the experiments run at pace 1 (real time)?

Because a faster pace changed the outputs. The smoke test ran one `restore-gpu` session at pace 1 and again at 0.5, and the text and scores differed: `pace_check (0.5 vs 1.0): DIFFERENT ['restore-gpu-060-s1']: keep pace 1` ([`results-summary/smoke/pace_check.txt`](../results-summary/smoke/pace_check.txt)). The config comment in [`experiment.py`](../src/duplexresume/experiment.py) states the condition: a pace under 1 changes only cost while the server's step time stays under pace × 80 ms. At 0.5 that budget is 40 ms, and the p95 step was 62 ms (paper, Section 4.4). The smoke test does not report the exact mechanism. One path visible in the code: when the server falls behind, frames still queued at the disconnect are counted as dropped samples and never reach the model.

#### Why is float8 not exact?

float8 e4m3 has far less precision than bf16. [`snapshot._to_fp8`](../src/duplexresume/snapshot.py) scales each head's KV cache by its max absolute value into the e4m3 range (max 448), rounds to float8, and on restore multiplies back (`_write_partial`). The rounding error changes the attention outputs slightly, and the sampled tokens diverge. Measured: 1 of 20 steps matched after 50 frames and 0 of 20 after the wrap ([`results-summary/smoke/graphs.json`](../results-summary/smoke/graphs.json)). Everything except the ring KV caches is still saved exactly. It saves about half the cache bytes (648 MiB against 1183 MiB when full). Recall was close to the exact tiers at 65.75 s (0.60) and lower at 206.5 s (0.08 against 0.24 for restore-gpu) ([`results-summary/main/summary.md`](../results-summary/main/summary.md)).

#### Why does the model re-greet even when the replay prompt says not to?

Because `fresh` and `text` reconnects are new sessions. The server resets all three modules and prefills a system prompt from scratch ([`server.py`](../src/duplexresume/server.py)), so the model's dialogue state is at the start of a conversation. The resume prompt does end with "Continue the interview; do not greet again." ([`prompt.build_resume_prompt`](../src/duplexresume/prompt.py)), and every text-replay run re-greeted anyway (paper, Sections 1 and 5.3: text replay "restarts the model's dialogue state"). The code does not test why the instruction is ignored. Note how re-greeting is scored: a regex match for `hello`, `hi`, `hey`, `welcome` or `nice to meet` as whole words in the model's text in the first 10 s after the boundary ([`score.regreeted`](../src/duplexresume/score.py)). Restored sessions never matched it (0 of 49), and neither did uninterrupted ones.

#### Why do some modes run fewer seeds?

`mode_seeds` in the configs ([`experiments/main.yaml`](../experiments/main.yaml)):

- `restore-cpu` and `restore-disk`: 1 seed. They put back the same bit-identical state as `restore-gpu`, so with the same seed their text is the same; one seed gives their restore time and snapshot size.
- `fresh`: 3 seeds. It keeps nothing from before the drop, so 3 seeds show its floor.

All other modes run 5 seeds. `expand` runs a listed mode only on the first N seeds.

#### Why is the text summary called a "best case"?

The facts re-sent by the `text` mode come from the script (`facts_summary` uses each fact's first accepted phrasing), not from what the model understood or what a real summariser would write. The questions part does come from the model's own text before the drop (`extract_questions`). A real deployment's summary could only be worse. Even so, the resume prompt must fit under the pinned-prompt cap, or the server rejects it with `prompt_too_long`.

#### How is recall scored, and how far can it be trusted?

Recall is the share of the five facts for which any accepted phrasing appears as whole words in the model's text inside the scoring window ([`score.recall`](../src/duplexresume/score.py), [`experiment.score_run`](../src/duplexresume/experiment.py)). Main experiment window: from the boundary to the start of the turn after the recap request. Age sweep window: the probe clip's speech plus its 12 s reply window.

It is a string heuristic. The paper notes two fresh runs "scored" a fact by inventing a plausible "3 years of experience". Transcripts are spot-checked by hand (README, "Limits"). Repeats use a string-similarity threshold of 0.8, and re-greeting is a word list.

#### Where exactly does the client disconnect?

At the turn boundary **nearest** the target time: `turn_at` picks the start of the next turn with the smallest absolute distance ([`script.py`](../src/duplexresume/script.py)). With the rendered script:

| Target `at_s` | Boundary used |
|---|---|
| 60 | 65.75 |
| 120 | 114.725 |
| 150 | 145.975 |
| 200 | 206.5 |
| 240 | 238.5 |

Source: `boundary_s` in [`results-summary/age_sweep/runs.jsonl`](../results-summary/age_sweep/runs.jsonl). The client disconnects at a turn boundary, so the cut falls where the candidate starts speaking, after the model's reply window.

#### Why are all times in "script time"?

The client records every text piece with the seconds of user audio sent so far ([`client.py`](../src/duplexresume/client.py) `clock`). During the gap no audio is sent and the model takes no steps, so its clock is paused too. Script time therefore lines up across modes and paces, and scoring windows can be the same for a run that disconnects and for `none`.

### Limits and practice

#### What is not measured?

From the README "Limits", the paper's Section 7 and the committed results:

- Moving a session to another machine.
- Restarting the server during the gap (`restore-disk-newproc`): implemented and tested on fakes, no committed results.
- Larger pinned prompts (the cap sweep at 768 and 1024): implemented, no committed results.
- The hybrid the paper proposes (restore, plus re-send only facts that aged out).
- Several sessions on one GPU, batching, and memory pressure from many idle snapshots.
- A real user: the candidate is a fixed Kokoro recording that does not react, in a voice outside the model's training data.
- A cold disk read: a restore right after a save may hit the OS page cache.
- More than one model, one script, and five seeds per cell; no correction for multiple tests.

#### Can I run anything without a GPU?

Yes: the whole test suite. [`tests/fakes.py`](../tests/fakes.py) builds CPU stand-ins on PersonaPlex's own `StreamingModule` that copy the shape of the real streaming states, so the real save and restore code runs. Install with `uv venv --python 3.12 && uv pip install -e ".[dev]"`, then run one file, for example `uv run pytest tests/test_snapshot.py`. The server's `models.py`, `scripts/smoke.py` and the experiments need the real model on a GPU; see [07-reproduce.md](07-reproduce.md) and [08-code-tour.md](08-code-tour.md#7-the-test-suite).

#### Is the interview real?

No. The candidate (Arjun Mehta), the interviewer persona (Priya) and the company (Northwind Robotics) are invented ([`scripts/interview_v1.yaml`](../scripts/interview_v1.yaml)). The candidate's voice is synthetic (Kokoro voice `am_michael`).

---

## Glossary

Terms are grouped by topic, alphabetical within each group.

### The model

| Term | Meaning |
|---|---|
| **bf16** | bfloat16, the 16-bit float the KV caches use. The exact snapshot tiers keep it (`precision=bf16`) |
| **Codes, audio tokens** | Mimi's discrete output: 8 codebook values per frame. LMGen consumes the user's codes and emits a text token plus 8 audio tokens per frame (`tokens[:, 1:9]`) |
| **CUDA graph** | A recorded sequence of GPU kernels replayed as one unit. It saves launch overhead (needed for the 80 ms budget) but reads and writes fixed buffers, so restore must copy into existing tensors. `NO_CUDA_GRAPH=1` turns graphs off in PersonaPlex |
| **Depth transformer** | The small transformer in Moshi that produces the audio codebooks for each step. Its state is part of LMGen's streaming state |
| **Frame** | 80 ms of audio: 1920 samples at 24 kHz, 12.5 frames per second. The model takes one step per frame |
| **Frame budget** | 80 ms: a step must finish within one frame to keep up in real time. `steps_over_80ms` counts misses |
| **frames_seen** | LMGen's frame counter since the last reset, system prompt included (`ModelBundle.frames_seen`). Reported in `saved` and `restored` events |
| **Full-duplex** | Listening and speaking at the same time, as opposed to turn-by-turn |
| **KV cache** | The keys and values of every past position a transformer attends to. For a streaming model it *is* the conversation memory |
| **LMGen** | Moshi's streaming generator wrapping the 7B language model: `step(codes)` per frame, sampling with the global RNG |
| **Mimi** | Moshi's neural audio codec: encodes 24 kHz audio into codes at 12.5 Hz and decodes back. The server holds two (`mimi`, `other_mimi`), as PersonaPlex's server does |
| **Moshi** | Kyutai's full-duplex speech-text model and codebase. PersonaPlex is built on it; the Python package is `moshi` |
| **PersonaPlex 7B** | NVIDIA's fine-tune of Moshi that follows a role (text prompt) and a voice (voice prompt). Hugging Face repo `nvidia/personaplex-7b-v1`, gated under the NVIDIA Open Model License |
| **Pinned prompt, pinning** | The system prompt's KV entries kept in the first ring slots for the whole conversation (`PinnedRingKVCache.pin`). About 120 frames in these runs |
| **Pinned-prompt cap, `max_pinned_frames`** | The largest system prompt that can be pinned (default 512 frames). A longer prompt fails with `prompt_too_long`. Part of the fingerprint |
| **Prefill** | Computing the system prompt's KV entries before the conversation starts (`step_system_prompts_async`). It is most of a fresh or text reconnect's time |
| **Ring buffer, ring KV cache** | A fixed-size KV cache (2048 positions for the LM) written cyclically; once full, the oldest entries are overwritten. `RingKVCache` and `PinnedRingKVCache` in moshi |
| **RNG state** | The state of torch's CPU and CUDA random generators. LMGen samples with it, so the snapshot saves and restores it |
| **Sliding window** | The part of the ring that is not pinned: the most recent conversation, roughly the last 154 s here |
| **Step** | One frame through encode, `lm_gen.step` and decode (`SessionServer._step`). Step time p50 and p95 are logged per session |
| **StreamingModule** | Moshi's base class for modules with per-stream state: `streaming_forever`, `reset_streaming`, `get_streaming_state`, `set_streaming_state_inplace`. The fakes subclass it |
| **Streaming state** | All per-session state of the streaming modules: KV caches, offsets, codec buffers, generator caches |
| **System prompt** | What is prefilled before the conversation: the voice prompt, silence, the `<system>`-wrapped text prompt, silence. Frames: round(12.5 × voice seconds) + text tokens + 11 |
| **`<system>` tags** | PersonaPlex wraps the text prompt as `<system> ... <system>` (`wrap_with_system_tags`) |
| **Text piece** | One sentencepiece token of the model's text stream, sent as a `0x02` message with `▁` turned into a space |
| **Text prompt, role prompt** | The text that sets the model's role. In the interview: Priya, an interviewer at Northwind Robotics |
| **Training length** | 2048 frames (163.84 s), the longest sequence PersonaPlex was trained on |
| **Voice prompt** | A short audio sample (or precomputed `.pt` embeddings) that sets the model's voice, e.g. `NATF2.pt` |
| **Wrap** | The moment the ring fills and starts overwriting. Before it, snapshots save only filled slots; after it, the whole cache |

### Save and restore

| Term | Meaning |
|---|---|
| **Capture** | Copying the streaming state and RNG into a snapshot (`snapshot.capture`) |
| **Cold load, `disk-cold`** | Restoring a disk snapshot that is not in the in-memory store (after a server restart) via `load_snapshot`. Reported as `source: "disk-cold"`; otherwise `"memory"` |
| **Filled slots** | Ring slots `[0, end_offset)` before the wrap; the only ones saved |
| **Fingerprint** | sha256 of `[voice_prompt, text_prompt, max_pinned_frames]`. A restore with a different one gets `prompt_mismatch` |
| **float8 e4m3, fp8** | An 8-bit float (4 exponent, 3 mantissa bits, max 448). Optional storage for KV caches in a snapshot (`precision=fp8`), with one **scale** per head. Lossy |
| **In-place restore** | Writing saved values into the existing state tensors instead of replacing them, so CUDA graphs stay valid |
| **Manifest** | `<stem>.manifest.json`, the last file a disk save writes: version, fingerprint, modules, sizes, trimmed keys, `info`. Without it a snapshot is not found |
| **Non-blocking copy** | An asynchronous host-device copy; the CPU tier uses them with pinned memory |
| **Pinned memory** | Page-locked host memory that the GPU can copy to and from directly and asynchronously. The CPU tier stores snapshots there |
| **Restore** | Writing a snapshot back into the live modules and RNG (`snapshot.restore`), after checking that it fits |
| **safetensors** | The tensor file format the disk tier writes (`<stem>.<module>.safetensors`) |
| **Snapshot** | One saved session state (`snapshot.Snapshot`): tensors per module, metadata, RNG, fingerprint, sizes |
| **`SnapshotMismatch`** | Raised when a snapshot does not fit the modules (names, shapes, dtypes). Nothing is modified |
| **Tier** | Where a snapshot lives: `gpu` (a clone in GPU memory), `cpu` (pinned host memory), `disk` (files in `--snapshot-dir`) |

### Server and protocol

| Term | Meaning |
|---|---|
| **Event (`0x03`)** | A JSON message added by this project: `restored` (with `restore_ms`, `snapshot_bytes`, `tier`, `fp8`, `frames_seen`, `source`, `lock_wait_ms`) or `error` (with a `code`) followed by a close |
| **Error codes** | `invalid_session_id`, `invalid_request`, `session_not_found`, `prompt_mismatch`, `prompt_too_long` |
| **Handshake (`0x00`)** | The byte the server sends when the session is ready (after prefill or restore) |
| **Lock wait** | Time a connection waits for the server's one-session lock, usually behind the previous session's save. `lock_wait_ms` |
| **Message kinds** | First byte of each websocket message: `0x00` handshake, `0x01` Opus audio, `0x02` text, `0x03` event. See [03-protocol.md](03-protocol.md) |
| **Metrics log** | The server's JSONL file: `saved`, `save_failed` and `session_end` lines, each with a timestamp `t` |
| **Opus** | The audio codec on the wire, through the `sphn` library's `OpusStreamReader` and `OpusStreamWriter` |
| **Partial frame, dropped samples** | Audio left over at a disconnect that is less than a full frame; never fed to the model, counted in `dropped_samples` |
| **`resume`** | Query parameter: `fresh` (run the system prompt) or `restore` (load the saved state) |
| **Session** | One conversation, possibly over several connections, identified by a `session_id` |
| **Session ID** | 1 to 64 characters of `[A-Za-z0-9_-]`, safe as a file name. The client uses the run ID |
| **Session store** | The server's in-memory map of saved sessions (`SessionStore`), with a size limit (eviction of the oldest) and a TTL; it deletes disk files when entries leave |
| **TTL** | Time to live of a saved session: `--session-ttl-s`, default 900 s |

### Experiments

| Term | Meaning |
|---|---|
| **A100** | The NVIDIA A100-SXM4 GPU the runs used: 40GB for the smoke test and main experiment, 80GB (assigned by Modal) for the age sweep |
| **Age sweep** | The experiment that disconnects at five points (60 to 240 s) and asks the same recall question right after each ([`experiments/age_sweep.yaml`](../experiments/age_sweep.yaml)) |
| **`at_s`, disconnect point** | The target time for a disconnect in the config. The actual cut is the nearest turn boundary |
| **Boundary, `boundary_s`** | The script time of the actual disconnect: the start of the turn after the one the client disconnects after |
| **Cap sweep** | The experiment that varies `--max-pinned-frames` (512, 768, 1024) for `none` and `text` |
| **Drain** | Before hanging up, the client waits until the server has been quiet for 0.25 s (at most 5 s) |
| **Fact** | One item the candidate states (`name`, `experience`, `main language`, `last project`, `notice period`), with accepted phrasings and the turn it is stated in |
| **First audio** | `first_audio_ms`: time from the reconnect handshake to the first audio message |
| **Gap** | The wait between hang-up and reconnect: 5 s × pace, longer if a server restart takes longer |
| **Hybrid** | The paper's proposed next step: restore the exact state and add to the pinned prompt only facts that aged out of the window. Not implemented |
| **Infrastructure error** | `connect_failed`, `handshake_timeout`, `closed`, `server_closed`: the server is down or stuck. The runner raises instead of recording the run |
| **Kokoro** | The open TTS model used to render the candidate's voice, in a separate environment |
| **Main experiment** | 7 modes × 2 points, 50 runs ([`experiments/main.yaml`](../experiments/main.yaml)) |
| **Matrix** | All (point, seed, mode) runs of one config, in that order (`expand`) |
| **Mode** | How the client recovers: `none`, `fresh`, `text`, `restore-gpu`, `restore-cpu`, `restore-disk`, `restore-cpu-fp8`, `restore-disk-newproc` |
| **`mode_seeds`** | Config field that runs a mode on only its first N seeds |
| **Newproc** | `restore-disk-newproc`: the server process is restarted during the gap and the session comes back only from its disk files |
| **`none`** | The control: no disconnect, scored at the same boundary |
| **Pace** | Wall time per second of script audio: 1 is real time, 0.5 twice as fast, 0 as fast as possible (tests only). All reported runs used 1 |
| **Pace check** | The smoke test's comparison of one session at pace 1 and at a faster pace (`same_outputs`) |
| **Preemption** | Modal stopping a function early. The runner appends each run as it finishes and resumes after a retry |
| **Probe, probe turn, probe clip** | A recall question. Probe turns (5 and 14) are script turns placed right after the 65.75 s and 206.5 s boundaries; the probe clip is a separately rendered question the age sweep plays right after each boundary |
| **Recall, recall rate** | Per fact: whether an accepted phrasing appears in the model's text in the scoring window. Recall rate is the share of the five facts |
| **Reconnect time** | `reconnect_ms`: from the client opening the new connection to the handshake byte, including any lock wait and the restore or prefill |
| **`record.json`, `runs.jsonl`** | Per-run full record (with text before and after) in the run's folder; one line per finished run (no text, plus scores) in the results directory |
| **Re-greet** | A greeting word in the model's text in the first 10 s after the boundary |
| **Repeated question** | A question after the boundary at least 0.8 similar to one asked before it |
| **Reply window** | The silence after a candidate turn, when the model talks |
| **Resume prompt** | The `text` mode's prompt: role, questions already asked, facts so far, "Continue the interview; do not greet again." |
| **Run, run ID** | One session of one (mode, point, seed), named like `restore-gpu-060-s1`; the run ID is also the session ID |
| **Script, turn** | The fixed interview (`interview_v1.yaml`): 18 candidate turns, each speech plus a reply window |
| **Script time** | Seconds of user audio sent so far; the clock all record timestamps use |
| **Seed** | Passed to the server on fresh connections (`seed_all`); seeds 1 to 5 per cell |
| **Smoke test** | [`scripts/smoke.py`](../scripts/smoke.py) on the GPU: exactness per tier, snapshot size, step time, peak memory, with and without CUDA graphs |
| **TTS** | Text to speech; here, Kokoro rendering the candidate |

### Infrastructure

| Term | Meaning |
|---|---|
| **`env.json`** | Versions and hardware written once per results directory (`env_info`). The committed ones carry the key `plexrestore` from before the project was renamed |
| **Modal** | The cloud platform that runs the GPU work ([`modal_app.py`](../modal_app.py)) |
| **Modal Function** | A decorated function that runs in a container with a GPU, a timeout and optional retries (`smoke`, `experiment`, `cap_sweep`, `talk`) |
| **Modal Secret** | `huggingface-secret`, which holds `HF_TOKEN` for the gated weights |
| **Modal Volume** | `duplexresume-data`, persistent storage mounted at `/data`: the Hugging Face cache and results. Snapshots go to container-local `/tmp/snapshots` instead |
| **`uv`** | The Python package manager used for the environment and the throwaway Kokoro environment |
