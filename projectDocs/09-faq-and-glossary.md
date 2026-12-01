# 09. FAQ and glossary

This page answers the questions most often raised about duplexresume and defines the terms used throughout the documentation. The project saves the complete streaming state of NVIDIA PersonaPlex 7B ([PersonaPlex (Roy et al., 2026)](10-references.md#personaplex)), a full-duplex speech model fine-tuned from Moshi ([Moshi (Défossez et al., 2024)](10-references.md#moshi)), when a client connection drops, and copies it back into the running model when the same session reconnects. It compares this restore with text replay, in which a new session receives a text summary of the conversation, and with a fresh session, over a scripted, fictional job interview. Each answer cites the code, the experiment configs, [`results-summary/`](../results-summary/) or the preprint ([`paper/duplexresume.pdf`](../paper/duplexresume.pdf)); where the sources disagree or a quantity was not measured, the answer says so. Measurements come from NVIDIA A100-SXM4 GPUs on Modal (40 GB cards for the smoke test and the main experiment, 80 GB cards for the age sweep), with PersonaPlex at commit `16419a2` and PyTorch 2.4.1+cu121, at pace 1 ([`results-summary/main/env.json`](../results-summary/main/env.json), [`results-summary/age_sweep/env.json`](../results-summary/age_sweep/env.json); paper, Section IV-E).

**Contents**

1. [FAQ](#faq)
   - [The idea](#the-idea): problem, text replay, exactness, recall after 200 s, the `none` control
   - [Cost and capacity](#cost-and-capacity): reconnect cost, snapshot size, one session at a time, other machines, restarts
   - [Design choices](#design-choices): in-place restore, `moshi.server`, filled slots, fingerprint, failures, lock wait
   - [Experiment method](#experiment-method): pace, float8, re-greeting, seeds, text summary, scoring, boundaries, script time
   - [Limits and practice](#limits-and-practice): what is not measured, running without a GPU, the fictional interview
2. [Glossary](#glossary)

Sibling docs: [01-concepts.md](01-concepts.md) · [02-architecture.md](02-architecture.md) · [03-protocol.md](03-protocol.md) · [04-snapshot-and-restore.md](04-snapshot-and-restore.md) · [05-experiments.md](05-experiments.md) · [06-results.md](06-results.md) · [07-reproduce.md](07-reproduce.md) · [08-code-tour.md](08-code-tour.md) · [10-references.md](10-references.md)

---

## FAQ

### The idea

#### What problem does this solve?

A full-duplex speech model listens and speaks at the same time, so overlap, backchannels and interruptions are modeled directly instead of being scheduled by a separate turn-taking component ([Skantze (2021)](10-references.md#skantze); [dGSLM (Nguyen et al., 2023)](10-references.md#dgslm); [Moshi (Défossez et al., 2024)](10-references.md#moshi)). In PersonaPlex the model's memory of the conversation is its streaming state, most of which is the KV cache of the temporal transformer over a bounded window of 80 ms audio frames. A server that ties this state to the client connection loses the conversation when the connection drops. duplexresume captures the state when the connection closes ([`server.py`](../src/duplexresume/server.py) `_save`) and copies it back when a client reconnects with the same `session_id` and `resume=restore`. The model then continues from the frame at which it stopped.

#### Why not just re-send a text summary ("text replay")?

Text replay starts a new session whose prompt carries an account of the conversation so far, in the manner of summary-based dialogue memory ([Wang et al. (2023)](10-references.md#recsum); [MemGPT (Packer et al., 2023)](10-references.md#memgpt)). It is simple and survives any failure, and it retains early facts better than restore once those facts have left the attention window (see [Why does restore lose facts after about 200 s?](#why-does-restore-lose-facts-after-about-200-s)). It differed from restore on two measured quantities:

| | Restore (GPU tier) | Text replay | Source |
|---|---|---|---|
| Median reconnect time (client reconnect to handshake) | 31 ms | 677 ms | paper, Fig. 1, both experiments pooled |
| Re-greeted the user after the reconnect | 0 of 49 runs | 56 of 56 (with fresh) | paper, Section V-C |

Text replay is slower because it opens a new session: the server resets the model and prefills a longer system prompt ([`server.py`](../src/duplexresume/server.py) `_serve`, fresh branch). Because the dialogue starts again, the model greets the user again. A summary also carries facts but not which questions have been asked and answered, the turn in progress, or the voice and register of the exchange (paper, Section VI-B). The summary used in this project is a best case for text replay, because it is taken from the script ([`script.facts_summary`](../src/duplexresume/script.py)).

#### Is restore exact?

It is exact for the three bf16 tiers, as measured by the smoke test ([`scripts/smoke.py`](../scripts/smoke.py)). The test runs 50 frames, saves a snapshot, takes 20 steps (tokens A), restores, and repeats the same 20 steps (tokens B). The GPU, CPU and disk tiers gave A == B on all 20 steps, with CUDA graphs enabled and disabled. The CPU tier was also exact after 2100 frames, beyond the point at which the 2048-slot ring wraps; the wrapped case was run only for the CPU tier ([`results-summary/smoke/graphs.json`](../results-summary/smoke/graphs.json), [`no-graphs.json`](../results-summary/smoke/no-graphs.json); paper, Table III).

Exact means that, given identical subsequent input frames, the restored model produces the same outputs as it would have without the interruption (paper, Section III-A). Three properties of the code provide this. Every tensor of the three streaming modules is saved, except ring slots that are masked and unused. The CPU and CUDA random-number generator states are saved (`Snapshot.rng_cpu` and `rng_cuda`, written to `<stem>.extra.safetensors` on disk) and set back at the end of `restore` ([`snapshot.py`](../src/duplexresume/snapshot.py)). Restore writes into the same tensors that the CUDA graphs use. The float8 option is not exact (see [Why is float8 not exact?](#why-is-float8-not-exact)).

#### If restore is exact, why do restore runs score differently from the `none` control?

The inputs around the disconnect are not identical, and sampled outputs diverge from that point. The restored state equals the state at the moment of the save, but a disconnecting run differs from the `none` run in three respects. The client drains before hanging up, and the `none` run does not ([`client.py`](../src/duplexresume/client.py) `stream(..., drain=k is not None)`). A partial frame left in the server's buffer would be dropped and logged as `dropped_samples` ([`server.py`](../src/duplexresume/server.py) `_save`), but this count was 0 in all 98 saves, and the server received every frame sent before the boundary. The reconnect starts a new Opus stream, which is the likely cause of the divergence; it has not been isolated.

Exactness is therefore a property of the restore, not a claim that the whole run reproduces the control (paper, Section III-B). The three exact tiers do agree with one another under the same seed: `restore-gpu-060-s1`, `restore-cpu-060-s1` and `restore-disk-060-s1` all scored the same facts (recall 0.80), and the three corresponding runs at 200 s all scored 0.00 ([`results-summary/main/runs.jsonl`](../results-summary/main/runs.jsonl)). For this reason the main experiment runs the CPU and disk tiers on one seed only.

#### Why does restore lose facts after about 200 s?

Restore can return only what the model still holds, and the model's memory is a ring cache whose oldest entries are overwritten. The temporal transformer's KV cache has 2048 positions, or 163.84 s at 12.5 frames per second (paper, Section II-A). The system prompt is pinned in the first positions, in a manner similar to the attention sinks of [StreamingLLM (Xiao et al., 2024)](10-references.md#streamingllm), and the remaining positions form a sliding window in the sense of [Longformer (Beltagy et al., 2020)](10-references.md#longformer). In these runs the pinned prompt occupied about 120 frames: a save at the 65.75 s boundary reported `frames_seen` 942, and 65.75 s corresponds to 822 frames of user audio (paper, Sections II-A and III-A). The sliding window therefore covers approximately the most recent 154 s. The candidate states all five facts by 44 s, so by Eq. (1) of the paper they leave the window at approximately 198 s.

Recall at the 206.5 s boundary nevertheless remained comparable to earlier boundaries for both restore and the control. The paper offers an explanation that it has not tested directly: the model's own recap after the 65.75 s turn, at approximately 71 to 83 s, restates the facts and keeps them attendable until approximately 225 to 237 s. By the 238.5 s boundary this recap has also been evicted, and recall after restore falls to 0.08, equal to the uninterrupted control, while text replay remains at 0.52 (p = 0.024, two-sided exact permutation test; [Good (2005)](10-references.md#good)) ([`results-summary/age_sweep/summary.md`](../results-summary/age_sweep/summary.md); paper, Sections V-D and VI-A).

The comment in [`experiments/age_sweep.yaml`](../experiments/age_sweep.yaml) predicted the crossover near (2048 − pinned prompt frames) / 12.5 s, "about 123 s at the 512-frame cap". That figure uses the cap, which is an upper bound, rather than the measured prompt length of about 120 frames, and it is not the estimate the paper uses.

#### Why compare each mode with `none` and not on its own?

Two confounds make absolute recall values difficult to interpret (paper, Sections V-E and VII). First, the ring KV cache holds 2048 frames (163.84 s), so disconnects at 200 s and later occur after the ring has wrapped, and recall may fall for that reason alone. The `none` run is the same conversation without a disconnect, scored at the same boundary, and is subject to the same effect. Second, recall depends strongly on the wording of the question. The same uninterrupted session recalled 0.12 of the facts at 206.5 s when asked the script's question and 0.56 when asked the age-sweep question; at 65.75 s the corresponding values were 0.68 and 0.28. Modes are therefore compared only under the same question, and recall is not compared between the main experiment and the age sweep.

### Cost and capacity

#### What does a reconnect cost?

The direct cost of a reconnect is the time from the client's reconnect to the server's handshake, during which the single-session server is occupied. Median reconnect time, pooled over both experiments, was 31 ms for a GPU restore, 59 ms for CPU, 62 ms for CPU float8, 168 ms for disk, 326 ms for a fresh session and 677 ms for text replay (paper, Fig. 1). For restore, the more significant cost is memory: each idle session holds a snapshot of up to 1183 MiB (see the next question; paper, Section V-B).

The summary files ([`results-summary/main/summary.md`](../results-summary/main/summary.md), [`age_sweep/summary.md`](../results-summary/age_sweep/summary.md)) also include a derived cost column. `experiment._cost` computes it from the median reconnect time, excluding the wait for the previous session's save (`lock_wait_ms`) and including any server restart (`restart_ms`), multiplied by an assumed GPU price taken from the config (`gpu_usd_per_s`) ([`experiment.py`](../src/duplexresume/experiment.py)). The column counts GPU time only, does not account for the memory that holds idle snapshots, and is not used in the paper.

#### How much memory does a saved session take?

Snapshot size grows with the conversation until the ring wraps and then remains at the full size, because only filled ring slots are saved before the wrap (paper, Section III-A).

| Point | Exact snapshot | float8 snapshot | Source |
|---|---|---|---|
| 50 frames | 218 MiB | 170 MiB | smoke test |
| 942 frames (65.75 s boundary) | 629.9 MiB | 371.3 MiB | main summary |
| Ring full (2100 frames, 206.5 s) | 1183.4 MiB | 648.0 MiB | smoke test, main summary |

The live state is 1183.4 MiB (`full_state_mib`). Peak GPU memory in the smoke test was 18.7 GiB on a 40 GB card ([`results-summary/smoke/graphs.json`](../results-summary/smoke/graphs.json)). The session store holds at most `--max-sessions` sessions (default 4) for at most `--session-ttl-s` seconds (default 900) ([`cli.py`](../src/duplexresume/cli.py)). The number of idle sessions that fit on a GPU or host was not measured.

#### Why does the server run one session at a time?

PersonaPlex's own server serves one session at a time, and this server follows it. The model is built for batch size 1 (`streaming_forever(1)` in [`models.py`](../src/duplexresume/models.py)), its CUDA graphs are captured for that shape, and each process has one set of streaming modules. [`server.py`](../src/duplexresume/server.py) holds an `asyncio.Lock` for the duration of each session (`_serve_locked`); the same lock makes a reconnect wait until the previous session's save has finished. Batching several sessions is outside the scope of the project (README, "Limits").

#### Can a session move to another machine?

This was not measured (paper, Section VII). The disk tier is self-describing: each snapshot consists of per-module `.safetensors` and `.json` files, a `<stem>.extra.safetensors` file holding the RNG states and fp8 scales, and a manifest written last ([`snapshot.capture`](../src/duplexresume/snapshot.py)), and `load_snapshot` rebuilds it in a new process. The server looks for such a snapshot only in its own `--snapshot-dir`, by session ID (`_load_cold`). Before restoring, it checks the fingerprint (voice prompt name, text prompt and cap) and the shape and dtype of every tensor. Copying the files to another machine with the same model, commit and settings is therefore the likely route, but no test exercises it. The saved CUDA RNG state comes from the original device, and whether subsequent tokens would match on different hardware is unknown. Text serving systems already move running requests and their KV caches between instances ([Llumnix (Sun et al., 2024)](10-references.md#llumnix)) and resume generation after failures ([DéjàVu (Strati et al., 2024)](10-references.md#dejavu)); the restore studied here is a single-node instance of the same idea (paper, Section VIII).

#### What happens if the server process restarts during the gap?

A session saved on the disk tier can be restored by the new process. Its in-memory store is empty, so `_serve` falls back to `_load_cold`, which reads the manifest and applies the same TTL using the wall-clock `saved_at`; the `restored` event then reports `source: "disk-cold"`. This is the `restore-disk-newproc` mode, and the tests cover it ([`tests/test_server.py`](../tests/test_server.py) `test_restore_in_new_process_*`, [`tests/test_client.py`](../tests/test_client.py)). On Modal, the restart hook waits for the old process's `saved` line before terminating it ([`modal_app.py`](../modal_app.py) `restart`).

Snapshots on the GPU and CPU tiers live in process memory and are lost with the process. [`experiments/newproc.yaml`](../experiments/newproc.yaml) exists, but no results for it are committed in `results-summary/`, and the paper lists restarting the server process during the gap as not measured (Section VII).

### Design choices

#### Why restore "in place" instead of just assigning the saved tensors?

The server runs under CUDA graphs, and a captured graph reads and writes fixed device addresses. CUDA graphs are needed to meet the 80 ms frame budget: with them the median step was 57.6 ms (p95 62.2 ms), and without them it was 318 ms (p95 373 ms), with 4520 steps over budget ([`results-summary/smoke/`](../results-summary/smoke/); paper, Section II-B). If restore replaced the state tensors with new objects, the graph would continue to operate on the old buffers. [`snapshot.restore`](../src/duplexresume/snapshot.py) therefore uses PersonaPlex's `set_streaming_state_inplace`, which copies into the existing tensors, and `test_restore_keeps_tensor_identity` checks that each tensor's `data_ptr` is unchanged.

#### Why does the code never import `moshi.server`?

That module calls `main()` at import time, which parses `sys.argv` and starts a server. The parts this project needs are copied instead: `wrap_with_system_tags` in [`prompt.py`](../src/duplexresume/prompt.py), `seed_all` and the chat handler's loops in [`server.py`](../src/duplexresume/server.py), and the loading and warmup in [`models.py`](../src/duplexresume/models.py). The Modal `talk` function does run `moshi.server`, but as a separate process.

#### Why save only the filled slots of the KV cache?

Before the ring wraps, PersonaPlex treats slots `[0, end_offset)` as valid and masks the rest. Saving only the filled slots and writing them back into the same positions is exact, because the stale remainder stays masked. This makes early snapshots considerably smaller (218 MiB after 50 frames, against 1183 MiB for the full state). Once the ring wraps, every slot is valid and the whole cache is saved ([`snapshot._rings`](../src/duplexresume/snapshot.py), `capture`; tests `test_capture_saves_only_filled_slots` and `test_wrapped_ring_is_saved_whole_and_roundtrips`).

#### How does the server know a snapshot belongs to this conversation's prompt?

It compares fingerprints. A fingerprint is the sha256 of the JSON list `[voice_prompt, text_prompt, max_pinned_frames]` ([`prompt.fingerprint`](../src/duplexresume/prompt.py)), so the reconnect must send the same voice and text prompt and the server must run with the same cap. Otherwise the server sends `prompt_mismatch` and restores nothing. Independently, `snapshot._check` compares every field name, shape and dtype before modifying the model, so a snapshot that does not fit raises `SnapshotMismatch` and leaves the model unchanged.

#### What happens if a save fails, or the client drops during the prompt prefill?

If the client drops during the prefill, the session is not saved: `_serve` checks `is_alive()` before the handshake and returns without saving (`test_drop_during_prefill_saves_nothing`). If a save fails, for example because the disk is full, the server removes the session from the store, deletes its files and writes a `save_failed` metric; a later restore receives `session_not_found` (`test_failed_save_drops_the_session`). The older snapshot is discarded as well, because a disk save rewrites the previous snapshot's files in place and the old snapshot can no longer be trusted. If the process crashes partway through a disk save, no partial snapshot is found by `load_snapshot`, because the manifest is deleted first and written last.

#### What if a client reconnects while the previous save is still running?

The reconnect waits. The save runs in a worker thread but holds the session lock, so the event loop continues to accept connections and the reconnect queues on the lock. The wait is reported as `lock_wait_ms` in the `restored` event and excluded from the derived cost column. In the committed runs it was a few microseconds (for example 0.004 ms in [`results-summary/main/runs.jsonl`](../results-summary/main/runs.jsonl)), because the client's 5 s gap is longer than the save.

### Experiment method

#### Why do the experiments run at pace 1 (real time)?

A faster pace changed the outputs. The smoke test ran one `restore-gpu` session at pace 1 and again at pace 0.5, and the text and scores differed: `pace_check (0.5 vs 1.0): DIFFERENT ['restore-gpu-060-s1']: keep pace 1` ([`results-summary/smoke/pace_check.txt`](../results-summary/smoke/pace_check.txt)). The config comment in [`experiment.py`](../src/duplexresume/experiment.py) states the condition under which a pace below 1 leaves results unchanged: the server's step time must stay under pace × 80 ms. At pace 0.5 that budget is 40 ms, and the p95 step was 62 ms (paper, Section IV-E). The smoke test does not identify the exact path by which a slow step alters the output. One path visible in the code is that, when the server falls behind, frames still queued at the disconnect are counted as dropped samples and never reach the model.

#### Why is float8 not exact?

float8 e4m3 has far less precision than bf16. [`snapshot._to_fp8`](../src/duplexresume/snapshot.py) scales each head's KV cache by its maximum absolute value into the e4m3 range (maximum 448) and rounds it to float8; on restore, `_write_partial` multiplies it back. The rounding error perturbs the attention outputs, and the sampled tokens diverge: 1 of 20 steps matched after 50 frames and 0 of 20 after the wrap ([`results-summary/smoke/graphs.json`](../results-summary/smoke/graphs.json); paper, Table III). All tensors other than the ring KV caches are still saved exactly. A full-ring snapshot shrinks from 1183 MiB to 648 MiB. Recall was close to that of the GPU tier at 65.75 s (0.60 against 0.52) and lower at 206.5 s (0.08 against 0.24), with five runs each ([`results-summary/main/summary.md`](../results-summary/main/summary.md); paper, Section V-F). KV cache quantization performs well for text models when judged by task accuracy ([KIVI (Liu et al., 2024)](10-references.md#kivi)); the paper argues that when the cache is the conversation it should also be evaluated against exactness (Section VI-C).

#### Why does the model re-greet even when the replay prompt says not to?

`fresh` and `text` reconnects are new sessions. The server resets all three modules and prefills a system prompt from the beginning ([`server.py`](../src/duplexresume/server.py)), so the model's dialogue state is that of a conversation that has just started. The resume prompt ends with "Continue the interview; do not greet again." ([`prompt.build_resume_prompt`](../src/duplexresume/prompt.py)), yet every text-replay run re-greeted (paper, Sections I and V-C; the introduction notes that text replay "resets the model's dialogue state"). The project does not test why the instruction is ignored. Re-greeting is scored as a whole-word, case-insensitive match for `hello`, `hi`, `hey`, `welcome` or `nice to meet` in the model's text during the first 10 s after the boundary ([`score.regreeted`](../src/duplexresume/score.py)). No restored session matched (0 of 49), and no uninterrupted session did either.

#### Why do some modes run fewer seeds?

The `mode_seeds` field in [`experiments/main.yaml`](../experiments/main.yaml) limits two groups of modes. `restore-cpu` and `restore-disk` run one seed, because they restore the same bit-identical state as `restore-gpu` and therefore produce the same text under the same seed; one seed suffices to measure their restore time and snapshot size. `fresh` runs three seeds, because it retains nothing from before the drop and three seeds establish its floor. All other modes run five seeds, and `expand` runs a listed mode only on the first N seeds.

#### Why is the text summary called a "best case"?

The facts re-sent by the `text` mode come from the script (`facts_summary` uses each fact's first accepted phrasing), not from what the model understood or what an automatic summarizer would produce. The list of questions does come from the model's own text before the drop (`extract_questions`). A summary produced in deployment could only be less accurate (paper, Section III-C). The resume prompt must still fit under the pinned-prompt cap, or the server rejects it with `prompt_too_long`.

#### How is recall scored, and how far can it be trusted?

Recall is the fraction of the five facts for which any accepted phrasing appears, as whole words, in the model's text within the scoring window ([`score.recall`](../src/duplexresume/score.py), [`experiment.score_run`](../src/duplexresume/experiment.py)). In the main experiment the window runs from the boundary to the start of the turn after the recap request; in the age sweep it covers the probe clip's speech and its 12 s reply window.

Keyword matching admits false positives. The paper reports that two fresh runs in the main experiment were credited with a fact after the model produced a plausible guess of three years of experience (Section VII). Transcripts are spot-checked by hand (README, "Limits"). Repeated questions are detected with a string-similarity threshold of 0.8, and re-greeting with a word list.

#### Where exactly does the client disconnect?

The client disconnects at the turn boundary nearest the target time: `turn_at` selects the start of the next turn with the smallest absolute distance from the target ([`script.py`](../src/duplexresume/script.py)). With the rendered script the boundaries are as follows.

| Target `at_s` | Boundary used |
|---|---|
| 60 | 65.75 |
| 120 | 114.725 |
| 150 | 145.975 |
| 200 | 206.5 |
| 240 | 238.5 |

Source: `boundary_s` in [`results-summary/age_sweep/runs.jsonl`](../results-summary/age_sweep/runs.jsonl). Because the cut falls at a turn boundary, it occurs where the candidate begins to speak, after the model's reply window.

#### Why are all times in "script time"?

The client timestamps every text piece with the number of seconds of user audio sent so far ([`client.py`](../src/duplexresume/client.py) `clock`). No audio is sent during the gap and the model takes no steps, so the model's clock is paused as well. Script time therefore aligns across modes and paces, and a run that disconnects can be scored over the same window as a `none` run.

### Limits and practice

#### What is not measured?

According to the paper (Section VII) and the committed results, the following were not measured:

- Moving a session to another machine.
- Restarting the server during the gap (`restore-disk-newproc`), which is implemented and tested on fakes but has no committed results.
- Larger pinned prompts (the cap sweep at 768 and 1024 frames), which is implemented but has no committed results.
- The hybrid the paper proposes, which restores the exact state and re-sends only facts that have aged out of the window.
- Several sessions on one GPU, batching, and memory pressure from many idle snapshots.
- A real user. The candidate is a fixed Kokoro recording that does not react, in a synthetic voice that differs from the speech the model was trained on.
- A cold disk read. A restore immediately after a save may be served from the operating system's page cache.
- More than one model, more than one script, or more than five seeds per cell; the comparisons are not corrected for multiple testing.

#### Can I run anything without a GPU?

The test suite runs on a CPU. [`tests/fakes.py`](../tests/fakes.py) builds CPU stand-ins on PersonaPlex's own `StreamingModule` that reproduce the structure of the real streaming states, so the actual save and restore code is exercised. Install with `uv venv --python 3.12 && uv pip install -e ".[dev]"`, then run a single file, for example `uv run pytest tests/test_snapshot.py`. The server's `models.py`, `scripts/smoke.py` and the experiments require the real model on a GPU; see [07-reproduce.md](07-reproduce.md) and [08-code-tour.md](08-code-tour.md#7-the-test-suite).

#### Is the interview real?

No. The candidate (Arjun Mehta), the interviewer persona (Priya) and the company (Northwind Robotics) are invented ([`scripts/interview_v1.yaml`](../scripts/interview_v1.yaml)). The candidate's voice is synthesized with the Kokoro voice `am_michael`.

---

## Glossary

Terms are grouped by topic and listed alphabetically within each group.

### The model

| Term | Meaning |
|---|---|
| **bf16** | bfloat16, the 16-bit floating-point format of the KV caches. The exact snapshot tiers keep it (`precision=bf16`). |
| **Codes, audio tokens** | Mimi's discrete output, 8 codebook values per frame. LMGen consumes the user's codes and emits one text token and 8 audio tokens per frame (`tokens[:, 1:9]`). |
| **CUDA graph** | A recorded sequence of GPU kernels that is replayed as one unit, which removes per-kernel launch overhead and is needed to meet the 80 ms budget. A graph reads and writes fixed buffers, so restore must copy into the existing tensors; `NO_CUDA_GRAPH=1` disables graphs in PersonaPlex. |
| **Depth transformer** | The smaller transformer in Moshi that predicts the codebook tokens of the current frame ([Moshi (Défossez et al., 2024)](10-references.md#moshi)). It carries no state between frames and is not part of the snapshot (paper, Section III-A). |
| **Frame** | 80 ms of audio, or 1920 samples at 24 kHz; there are 12.5 frames per second. The model takes one step per frame. |
| **Frame budget** | The 80 ms within which a step must finish for the model to keep up in real time. `steps_over_80ms` counts the steps that exceed it. |
| **frames_seen** | LMGen's frame counter since the last reset, including the system prompt (`ModelBundle.frames_seen`). It is reported in `saved` and `restored` events. |
| **Full-duplex** | Listening and speaking at the same time, as opposed to strict alternation of turns ([dGSLM (Nguyen et al., 2023)](10-references.md#dgslm); [Moshi (Défossez et al., 2024)](10-references.md#moshi)). |
| **KV cache** | The stored keys and values of past positions that a transformer attends to, which dominates the memory of transformer inference ([Pope et al. (2023)](10-references.md#pope)). In a streaming speech model it holds the conversation itself. |
| **LMGen** | Moshi's streaming generator around the 7B language model. It is called once per frame (`step(codes)`) and samples with the global RNG. |
| **Mimi** | Moshi's neural audio codec, a residual vector-quantized codec in the line of [SoundStream (Zeghidour et al., 2022)](10-references.md#soundstream), which encodes 24 kHz audio into codes at 12.5 Hz and decodes them back. The server holds two instances (`mimi`, `other_mimi`), as PersonaPlex's server does. |
| **Moshi** | Kyutai's full-duplex speech-text model and codebase ([Moshi (Défossez et al., 2024)](10-references.md#moshi)). PersonaPlex is built on it, and the Python package is `moshi`. |
| **PersonaPlex 7B** | NVIDIA's fine-tune of Moshi that follows a role given by a text prompt and a voice given by a voice prompt ([PersonaPlex (Roy et al., 2026)](10-references.md#personaplex)). The weights are in the Hugging Face repo `nvidia/personaplex-7b-v1`, gated under the NVIDIA Open Model License. |
| **Pinned prompt, pinning** | The system prompt's KV entries, kept in the first ring slots for the whole conversation (`PinnedRingKVCache.pin`), similar to the attention sinks of [StreamingLLM (Xiao et al., 2024)](10-references.md#streamingllm). It occupied about 120 frames in these runs. |
| **Pinned-prompt cap, `max_pinned_frames`** | The largest system prompt that can be pinned (default 512 frames); a longer prompt fails with `prompt_too_long`. The cap is part of the fingerprint. |
| **Prefill** | Computing the system prompt's KV entries before the conversation starts (`step_system_prompts_async`). It accounts for most of the reconnect time of a fresh or text-replay session. |
| **Ring buffer, ring KV cache** | A fixed-size KV cache (2048 positions for the language model) written cyclically, so that once it is full the oldest entries are overwritten. It is implemented by `RingKVCache` and `PinnedRingKVCache` in `moshi`. |
| **RNG state** | The state of torch's CPU and CUDA random-number generators. LMGen samples with it, so the snapshot saves and restores it. |
| **Sliding window** | The unpinned part of the ring, holding the most recent conversation, approximately the last 154 s in these runs; the term follows [Longformer (Beltagy et al., 2020)](10-references.md#longformer). |
| **Step** | One frame passed through encoding, `lm_gen.step` and decoding (`SessionServer._step`). Step time p50 and p95 are logged per session. |
| **StreamingModule** | Moshi's base class for modules with per-stream state, providing `streaming_forever`, `reset_streaming`, `get_streaming_state` and `set_streaming_state_inplace`. The test fakes subclass it. |
| **Streaming state** | All per-session state of the streaming modules: KV caches, offsets, codec buffers and generator caches. |
| **System prompt** | The input prefilled before the conversation: the voice prompt, silence, the `<system>`-wrapped text prompt, and silence. Its length in frames is round(12.5 × voice seconds) + text tokens + 11. |
| **`<system>` tags** | The markers with which PersonaPlex wraps the text prompt, `<system> ... <system>` (`wrap_with_system_tags`). |
| **Text piece** | One sentencepiece token of the model's text stream, sent as a `0x02` message with `▁` replaced by a space. |
| **Text prompt, role prompt** | The text that sets the model's role. In the interview it describes Priya, an interviewer at Northwind Robotics. |
| **Context length** | 2048 frames (163.84 s), the capacity of the temporal transformer's ring KV cache. |
| **Voice prompt** | A short audio sample, or precomputed `.pt` embeddings, that sets the model's voice, for example `NATF2.pt`. |
| **Wrap** | The point at which the ring is full and begins to overwrite its oldest entries. Before it, snapshots save only the filled slots; after it, the whole cache. |

### Save and restore

| Term | Meaning |
|---|---|
| **Capture** | Copying the streaming state and RNG state into a snapshot (`snapshot.capture`). |
| **Cold load, `disk-cold`** | Restoring, through `load_snapshot`, a disk snapshot that is not in the in-memory store, as after a server restart. It is reported as `source: "disk-cold"`; otherwise the source is `"memory"`. |
| **Exact** | A restore is exact if, given identical subsequent inputs, the model produces the same outputs as without the interruption (paper, Section III-A). The GPU, CPU and disk tiers are exact; the float8 option is not. |
| **Filled slots** | Ring slots `[0, end_offset)` before the wrap, which are the only slots saved. |
| **Fingerprint** | The sha256 of `[voice_prompt, text_prompt, max_pinned_frames]`. A restore whose fingerprint differs receives `prompt_mismatch`. |
| **float8 e4m3, fp8** | An 8-bit floating-point format with 4 exponent bits and 3 mantissa bits (maximum 448), offered as lossy storage for the KV caches in a snapshot (`precision=fp8`) with one scale per head. KV cache quantization for text models is studied in [KIVI (Liu et al., 2024)](10-references.md#kivi). |
| **In-place restore** | Writing saved values into the existing state tensors instead of replacing them, so that CUDA graphs remain valid. |
| **Manifest** | `<stem>.manifest.json`, the last file a disk save writes, recording the version, fingerprint, modules, sizes, trimmed keys and `info`. A snapshot without a manifest is not found. |
| **Non-blocking copy** | An asynchronous copy between host and device. The CPU tier uses non-blocking copies with pinned memory. |
| **Pinned memory** | Page-locked host memory that the GPU can copy to and from directly and asynchronously. The CPU tier stores snapshots there. |
| **Restore** | Writing a snapshot back into the live modules and RNG (`snapshot.restore`) after checking that it fits. |
| **safetensors** | The tensor file format written by the disk tier (`<stem>.<module>.safetensors`). |
| **Snapshot** | One saved session state (`snapshot.Snapshot`), comprising tensors per module, metadata, RNG state, the fingerprint and sizes. |
| **`SnapshotMismatch`** | The exception raised when a snapshot does not fit the modules in names, shapes or dtypes. Nothing is modified when it is raised. |
| **Tier** | The location of a snapshot: `gpu` (a clone in GPU memory), `cpu` (pinned host memory) or `disk` (files in `--snapshot-dir`). Text serving systems tier KV caches across the same levels ([CachedAttention (Gao et al., 2024)](10-references.md#cachedattention); [Mooncake (Qin et al., 2024)](10-references.md#mooncake)). |

### Server and protocol

| Term | Meaning |
|---|---|
| **Event (`0x03`)** | A JSON message added by this project: `restored` (with `restore_ms`, `snapshot_bytes`, `tier`, `fp8`, `frames_seen`, `source` and `lock_wait_ms`), or `error` (with a `code`) followed by a close. |
| **Error codes** | `invalid_session_id`, `invalid_request`, `session_not_found`, `prompt_mismatch` and `prompt_too_long`. |
| **Handshake (`0x00`)** | The byte the server sends when the session is ready, after prefill or restore. |
| **Lock wait** | The time a connection waits for the server's one-session lock, usually behind the previous session's save (`lock_wait_ms`). |
| **Message kinds** | The first byte of each WebSocket message: `0x00` handshake, `0x01` Opus audio, `0x02` text, `0x03` event. See [03-protocol.md](03-protocol.md). |
| **Metrics log** | The server's JSONL file of `saved`, `save_failed` and `session_end` lines, each with a timestamp `t`. |
| **Opus** | The audio codec used on the wire, through the `sphn` library's `OpusStreamReader` and `OpusStreamWriter`. |
| **Partial frame, dropped samples** | Audio left over at a disconnect that is shorter than a full frame. It is never fed to the model and is counted in `dropped_samples`. |
| **`resume`** | The query parameter that selects `fresh` (run the system prompt) or `restore` (load the saved state). |
| **Session** | One conversation, possibly spanning several connections, identified by a `session_id`. |
| **Session ID** | A string of 1 to 64 characters from `[A-Za-z0-9_-]`, safe as a file name. The client uses the run ID. |
| **Session store** | The server's in-memory map of saved sessions (`SessionStore`), with a size limit enforced by evicting the oldest entry and a TTL. It deletes an entry's disk files when the entry leaves. |
| **TTL** | The time to live of a saved session, set by `--session-ttl-s` (default 900 s). |

### Experiments

| Term | Meaning |
|---|---|
| **A100** | The NVIDIA A100-SXM4 GPU used for all runs: 40 GB for the smoke test and the main experiment, 80 GB (assigned by Modal) for the age sweep. |
| **Age sweep** | The experiment that disconnects at five points between 60 and 240 s and asks the same recall question immediately after each ([`experiments/age_sweep.yaml`](../experiments/age_sweep.yaml)). |
| **`at_s`, disconnect point** | The target time for a disconnect in the config. The actual cut is made at the nearest turn boundary. |
| **Boundary, `boundary_s`** | The script time of the actual disconnect, which is the start of the turn following the one after which the client disconnects. |
| **Cap sweep** | The experiment that varies `--max-pinned-frames` (512, 768, 1024) for the `none` and `text` modes. |
| **Drain** | Before hanging up, the client waits until the server has been quiet for 0.25 s, for at most 5 s. |
| **Fact** | One item the candidate states (`name`, `experience`, `main language`, `last project`, `notice period`), together with its accepted phrasings and the turn in which it is stated. |
| **First audio** | `first_audio_ms`, the time from the reconnect handshake to the first audio message. |
| **Fresh session** | The `fresh` mode: a new session with the original system prompt and nothing carried over from before the drop. |
| **Gap** | The wait between hang-up and reconnect, 5 s × pace, extended if a server restart takes longer. |
| **Hybrid** | The design the paper proposes as next step: restore the exact state and add to the pinned prompt only the facts that have aged out of the window, combining state restore with summary-based memory ([Wang et al. (2023)](10-references.md#recsum); [MemGPT (Packer et al., 2023)](10-references.md#memgpt)). It is not implemented. |
| **Infrastructure error** | `connect_failed`, `handshake_timeout`, `closed` or `server_closed`, indicating that the server is down or unresponsive. The runner raises instead of recording the run. |
| **Kokoro** | The open text-to-speech model used to render the candidate's voice, in a separate environment. |
| **Main experiment** | The experiment covering 7 modes at 2 disconnect points, 50 runs in total ([`experiments/main.yaml`](../experiments/main.yaml)). |
| **Matrix** | All (point, seed, mode) runs of one config, in that order (`expand`). |
| **Mode** | How the client recovers from the disconnect: `none`, `fresh`, `text`, `restore-gpu`, `restore-cpu`, `restore-disk`, `restore-cpu-fp8` or `restore-disk-newproc`. |
| **`mode_seeds`** | The config field that runs a mode on only its first N seeds. |
| **Newproc** | The `restore-disk-newproc` mode, in which the server process is restarted during the gap and the session is recovered only from its disk files. |
| **`none`** | The control: no disconnect, scored at the same boundary as the other modes. |
| **Pace** | Wall-clock time per second of script audio: 1 is real time, 0.5 twice as fast, and 0 as fast as possible (tests only). All reported runs used pace 1. |
| **Pace check** | The smoke test's comparison of one session at pace 1 and at a faster pace (`same_outputs`). |
| **Permutation test** | The two-sided exact permutation test used to compare per-run recall between modes ([Good (2005)](10-references.md#good)); the paper treats the resulting p-values as descriptive (Section IV-D). |
| **Preemption** | Modal stopping a function before it finishes. The runner appends each run as it completes and resumes after a retry. |
| **Probe, probe turn, probe clip** | A recall question. Probe turns 5 and 14 are script turns placed immediately after the 65.75 s and 206.5 s boundaries; the probe clip is a separately rendered question that the age sweep plays immediately after each boundary. |
| **Recall, recall rate** | For each fact, whether an accepted phrasing appears in the model's text within the scoring window. The recall rate is the fraction of the five facts recalled. |
| **Reconnect time** | `reconnect_ms`, measured from the client opening the new connection to the handshake byte, and including any lock wait and the restore or prefill. |
| **`record.json`, `runs.jsonl`** | The full record of one run, including the text before and after the boundary, in the run's folder; and one line per finished run, without the text but with scores, in the results directory. |
| **Re-greet** | A greeting word in the model's text within the first 10 s after the boundary. |
| **Repeated question** | A question after the boundary with a similarity of at least 0.8 to a question asked before it. |
| **Reply window** | The silence after a candidate turn, during which the model speaks. |
| **Resume prompt** | The `text` mode's prompt: the role, the questions already asked, the facts stated so far, and "Continue the interview; do not greet again." |
| **Run, run ID** | One session for one (mode, point, seed) combination, named like `restore-gpu-060-s1`. The run ID also serves as the session ID. |
| **Script, turn** | The fixed interview (`interview_v1.yaml`), consisting of 18 candidate turns, each made up of speech followed by a reply window. |
| **Script time** | The number of seconds of user audio sent so far, which is the clock used by all record timestamps. |
| **Seed** | The value passed to the server on fresh connections (`seed_all`). Each cell uses seeds 1 to 5. |
| **Smoke test** | [`scripts/smoke.py`](../scripts/smoke.py), run on the GPU to measure exactness per tier, snapshot size, step time and peak memory, with and without CUDA graphs. |
| **Text replay** | The `text` mode: a new session whose prompt adds the questions already asked and a summary of the facts, a form of summary-based dialogue memory ([Wang et al. (2023)](10-references.md#recsum); [MemGPT (Packer et al., 2023)](10-references.md#memgpt)). |
| **TTS** | Text to speech; in this project, Kokoro rendering the candidate's turns. |

### Infrastructure

| Term | Meaning |
|---|---|
| **`env.json`** | The versions and hardware recorded once per results directory (`env_info`). The committed files carry the key `plexrestore`, from before the project was renamed. |
| **Modal** | The cloud platform that runs the GPU work ([`modal_app.py`](../modal_app.py)). |
| **Modal Function** | A decorated function that runs in a container with a GPU, a timeout and optional retries (`smoke`, `experiment`, `cap_sweep`, `talk`). |
| **Modal Secret** | `huggingface-secret`, which holds `HF_TOKEN` for the gated weights. |
| **Modal Volume** | `duplexresume-data`, persistent storage mounted at `/data` that holds the Hugging Face cache and results. Snapshots are written to container-local `/tmp/snapshots` instead. |
| **`uv`** | The Python package manager used for the project environment and for the separate Kokoro environment. |
