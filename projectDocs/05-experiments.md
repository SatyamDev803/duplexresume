# 05. Experiments: script, modes, configs and metrics

This page describes exactly what an experiment run does and how every number in the results tables is computed. A run plays a fixed, fictional job interview into PersonaPlex as recorded candidate audio. At a turn boundary it drops the connection, waits 5 s, and reconnects in one of eight modes. It then scores the model's text stream after the boundary for recall of five facts, re-greeting and repeated questions, and records reconnect, restore and first-audio timings. Two configurations were run (`main`, 50 runs, and `age_sweep`, 90 runs). Two more exist in the repo but were not run (`newproc`, `cap_sweep`). Everything here is taken from the code and configs linked inline. Results are in [06-results.md](06-results.md), and how to rerun them is in [07-reproduce.md](07-reproduce.md).

**Contents**

1. [The interview script](#1-the-interview-script)
2. [Rendering: how turn times are made](#2-rendering-how-turn-times-are-made)
3. [Reconnect modes](#3-reconnect-modes)
4. [Disconnect boundaries](#4-disconnect-boundaries)
5. [The gap and the model's clock](#5-the-gap-and-the-models-clock)
6. [Experiment configs](#6-experiment-configs)
7. [`mode_seeds`](#7-mode_seeds)
8. [`pace`, and why it stays 1.0](#8-pace-and-why-it-stays-10)
9. [Metrics, exactly as computed](#9-metrics-exactly-as-computed)
10. [Resuming after preemption, and `ConfigMismatch`](#10-resuming-after-preemption-and-configmismatch)

---

## 1. The interview script

Source: [`../scripts/interview_v1.yaml`](../scripts/interview_v1.yaml), loaded by [`../src/duplexresume/script.py`](../src/duplexresume/script.py).

The company (Northwind Robotics), the interviewer (Priya) and the candidate (Arjun Mehta) are invented.

| Field | Value |
|---|---|
| `role_prompt` | "You are Priya, a friendly technical interviewer at Northwind Robotics. You are interviewing a candidate for a backend engineer role. Ask one question at a time, keep each reply short, and build on what the candidate has already told you." |
| `voice_prompt` | `NATF2.pt`, the PersonaPlex voice the model (interviewer) speaks with |
| `user_voice` | `am_michael`, the Kokoro TTS voice for the scripted candidate |
| turns | 18 candidate turns, each followed by a silent reply window in which the model talks |
| `probe_turns` | `[5, 14]`, the recap requests used by the main experiment |
| `probe_text` | "Sorry, quick check before we go on: could you remind me what you know about me so far?" (age sweep only) |
| `probe_reply_window_s` | 12 |

The model plays the interviewer. The candidate track is a fixed recording, so it never reacts to what the model says.

### The five facts

Each fact has a key, a list of accepted phrasings (any one counts as recalled) and the turn that states it.

| Key | Accepted phrasings | Stated in turn | Turn speech (rendered) |
|---|---|---|---|
| `name` | `Arjun Mehta`, `Arjun` | 0 | 0.0 to 4.075 s |
| `experience` | `three years`, `3 years` | 1 | 11.075 to 16.3 s |
| `main language` | `Rust` | 1 | 11.075 to 16.3 s |
| `last project` | `reconciliation` | 2 | 24.3 to 31.15 s |
| `notice period` | `forty-five days`, `45 days` | 3 | 39.15 to 44.1 s |

So all five facts are stated by 44.1 s of script time. The YAML comment says "about the first 40 s", which was the estimate before rendering. The paper says 44 s, which matches the rendered times.

### All turns with rendered times

Times come from the rendered, timed script (`results/audio/interview_v1.timed.yaml`, git-ignored, produced by the TTS step below). `start_s` is when the candidate starts speaking, `end_s` is when they stop, and the reply window follows.

| # | Candidate says | start_s | end_s | reply window (s) |
|---|---|---|---|---|
| 0 | Hi, thanks for having me. My name is Arjun Mehta. | 0.0 | 4.075 | 7 |
| 1 | I have three years of experience as a backend engineer, mostly in Rust. | 11.075 | 16.3 | 8 |
| 2 | My last project was a payments reconciliation service that matched bank records every night. | 24.3 | 31.15 | 8 |
| 3 | One more thing up front: my notice period is forty-five days. | 39.15 | 44.1 | 8 |
| 4 | Sure, I am happy to go deeper into the reconciliation service. | 52.1 | 56.75 | 9 |
| **5** | **Before we continue, could you quickly sum up what you know about me so far?** (probe) | **65.75** | 70.975 | 12 |
| 6 | The hardest part was handling duplicate bank records without counting a payment twice. | 82.975 | 89.1 | 10 |
| 7 | We used idempotency keys and a small state machine for each transaction. | 99.1 | 104.725 | 10 |
| 8 | For storage we used Postgres, with careful indexes on the settlement date. | 114.725 | 120.325 | 10 |
| 9 | I wrote most of the matching engine myself, and a teammate built the dashboards. | 130.325 | 135.975 | 10 |
| 10 | For testing, we ran property-based tests against recorded bank files. | 145.975 | 151.3 | 10 |
| 11 | When a nightly run failed, it restarted from the last committed batch. | 161.3 | 166.5 | 10 |
| 12 | I also mentored two junior engineers during that project. | 176.5 | 181.125 | 10 |
| 13 | Outside work, I contribute to a small open-source logging library. | 191.125 | 196.5 | 10 |
| **14** | **Sorry, I lost my train of thought. Could you remind me what you already know about my background?** (probe) | **206.5** | 213.05 | 12 |
| 15 | Thanks. What does the team I would join work on? | 225.05 | 228.5 | 10 |
| 16 | That sounds interesting. How does on-call work on your team? | 238.5 | 242.875 | 10 |
| 17 | Great, thank you. Is there anything else you would like to ask me? | 252.875 | 257.425 | 10 |

The full wav is 257.425 + 10 = 267.425 s long. The age-sweep probe clip (`interview_v1.probe.wav`) is 6.1 s of speech (`probe_end_s: 6.1`) followed by 12 s of silence.

### Probe turns

- **Main experiment.** The probe is simply the script's next turn after the boundary. Turn 5 follows the ~60 s boundary and turn 14 follows the ~200 s boundary. The two probes have different wording.
- **Age sweep.** The client plays the separate probe clip (`probe_text`) right after the boundary, in place of the rest of the script, and the run ends after its reply window. Every age-sweep point asks the same question.

[`../scripts/render_tts.py`](../scripts/render_tts.py) checks after rendering that the boundary nearest 60 s and 200 s falls right before a probe turn, and that every age-sweep point has a turn boundary within 10 s. Note: its `AGE_SWEEP_POINTS_S` list includes 180 s, which `age_sweep.yaml` does not use. That is harmless (it only adds one check).

## 2. Rendering: how turn times are made

Source: [`../src/duplexresume/tts.py`](../src/duplexresume/tts.py) (`render_script`), driven by [`../scripts/render_tts.py`](../scripts/render_tts.py).

1. For each turn, Kokoro synthesises the text as float32 mono at 24 kHz.
2. `reply_window_s` seconds of zeros are appended.
3. A cursor in samples gives `start_s = start / 24000` and `end_s = (start + speech samples) / 24000`. The next turn starts at `end_s + reply_window_s`.
4. Everything goes into one wav (`results/audio/interview_v1.wav`). A copy of the script with times filled in is saved as `interview_v1.timed.yaml` next to it.
5. If `probe_text` is set, it is rendered to its own `<stem>.probe.wav` (speech + `probe_reply_window_s` of silence) and `probe_end_s` is set to the speech length.

So the only source of timing is the TTS output length. A different Kokoro version or voice gives different `start_s` values and therefore different boundaries (see section 4). The experiment configs point at the timed script (`script: ../results/audio/interview_v1.timed.yaml`), not at the source YAML.

Kokoro runs in a throwaway uv environment because its dependency pins conflict with PersonaPlex's. The command is in [07-reproduce.md](07-reproduce.md#4-render-the-candidate-voice-with-kokoro).

## 3. Reconnect modes

Source: [`../src/duplexresume/client.py`](../src/duplexresume/client.py) (`MODES`, `run_session`, `_reconnect_params`, `snapshot_params`). The server side is covered in [02-architecture.md](02-architecture.md), [03-protocol.md](03-protocol.md) and [04-snapshot-and-restore.md](04-snapshot-and-restore.md).

Every connection sends `text_prompt`, `voice_prompt` and `seed` as query parameters. For the `restore-*` modes, the **first** connection also sends `session_id=<run_id>` plus `tier` and `precision`, so that the server saves the state to that tier when the client hangs up.

| Mode | First connection | What happens on reconnect (query parameters) | Run in |
|---|---|---|---|
| `none` | plain | No disconnect. The same connection streams straight through the boundary. Control. | main, age sweep |
| `fresh` | plain | New session with the original role prompt and seed. Nothing from before the drop. | main, age sweep |
| `text` | plain | New session whose `text_prompt` is a resume prompt (below). | main, age sweep |
| `restore-gpu` | `session_id`, `tier=gpu`, `precision=bf16` | `resume=restore`, same `session_id`. The server copies the saved state back from GPU memory. | main, age sweep |
| `restore-cpu` | `tier=cpu` | As above, from pinned CPU memory | main |
| `restore-disk` | `tier=disk` | As above, from container-local disk (`/tmp/snapshots` on Modal) | main |
| `restore-cpu-fp8` | `tier=cpu`, `precision=fp8` | As `restore-cpu`, but the KV caches are stored as float8 (lossy, smaller) | main |
| `restore-disk-newproc` | `tier=disk` | The server process is restarted during the gap. The new process finds the session only through its disk snapshot. | `newproc.yaml` (not run) |

`snapshot_params` turns the mode name into parameters: `restore-cpu-fp8` gives `tier=cpu, precision=fp8`, and `restore-disk-newproc` gives `tier=disk, precision=bf16`.

The restore request carries the same `text_prompt` and `voice_prompt` as the original. The server checks a fingerprint of (voice prompt, text prompt, `max_pinned_frames`) and refuses a mismatch with `prompt_mismatch`. See [04-snapshot-and-restore.md](04-snapshot-and-restore.md).

### The `text` resume prompt

Built by `build_resume_prompt` in [`../src/duplexresume/prompt.py`](../src/duplexresume/prompt.py), one part per line:

```
<role_prompt>
Questions already asked: <every sentence ending in '?' that the model said before the drop, first occurrence kept>
What the candidate told you: <facts summary>
Continue the interview; do not greet again.
```

- **Questions** come from the model's own text stream on the first connection (`extract_questions`: split after `.`, `!` or `?`, keep sentences ending in `?`, case-insensitive de-duplication).
- **Facts summary** comes from the script, not from what the model heard (`facts_summary(script, k)`): `"<key>: <first accepted phrasing>."` for every fact with `stated_in_turn <= k`. Every boundary used in the experiments is after turn 3, so all five facts are always included:

  ```
  name: Arjun Mehta. experience: three years. main language: Rust. last project: reconciliation. notice period: forty-five days.
  ```

  This is a **best case** for text replay. A real system would have to produce the summary from the conversation.

The server wraps the prompt in `<system> ... <system>` and pins it. If the prompt does not fit in `max_pinned_frames`, the server answers with the error event `prompt_too_long`. That counts as a *result* (the run is recorded with the error), not an infrastructure failure. No run in `main` or `age_sweep` hit it: both tables report 0 errors. The frame cost of a prompt is `round(12.5 x voice seconds) + text tokens + 11` (`prompt_frames`). The resume prompt grows with the number of questions asked, which is why `text` reconnect time rises with the boundary (see [06-results.md](06-results.md#reconnect-latency-and-cost)).

## 4. Disconnect boundaries

Configs give target times (`disconnect_at_s`). The client never cuts mid-turn. `turn_at(script, target_s)` in [`../src/duplexresume/script.py`](../src/duplexresume/script.py) looks at every boundary between turn *k* and *k+1* (that is, the `start_s` of turn *k+1*) and picks the one **nearest** to the target, before or after it. The client disconnects after turn *k* and continues from turn *k+1*.

| Target (s) | Nearest boundary (s) | Distance | Disconnect after turn | Next turn played |
|---|---|---|---|---|
| 60 | 65.75 | +5.75 | 4 | 5 (probe, main) |
| 120 | 114.725 | −5.275 | 7 | 8 |
| 150 | 145.975 | −4.025 | 9 | 10 |
| 200 | 206.5 | +6.5 | 13 | 14 (probe, main) |
| 240 | 238.5 | −1.5 | 15 | 16 |

The `boundary_s` column in every `runs.jsonl` line confirms these values.

> **Note.** The client drops at the *nearest* turn boundary, so three of the five age-sweep boundaries (114.7, 146.0, 238.5 s) come *before* their target.

In the client, the boundary becomes a frame index `round(boundary_s / 0.08)`. The audio before it is the "head" and the rest is the "tail". In a probe run (age sweep), the probe clip replaces the tail. The boundary is computed for **every** mode, including `none`. `none` streams through it on one connection, but it is scored in the same window as the modes that disconnect there.

Before hanging up, the client "drains": it waits until the server has sent nothing for 0.25 s (at most 5 s), so the model's answer to the last frames arrives. The README notes that the last ~2 Opus frames before a disconnect are not flushed. They fall in a silent reply window.

## 5. The gap and the model's clock

- `gap_s` is 5 in every config.
- The client sleeps `max(0, gap_s x pace − time already spent)`. At pace 1 that is 5 s of wall time. For `restore-disk-newproc`, the server restart happens inside the gap, and a restart longer than 5 s makes the gap longer (its duration is recorded as `restart_ms`).
- **The model's clock is paused during the gap.** PersonaPlex steps once per incoming 80 ms audio frame. During the gap no audio arrives, so the model takes no steps. A 5 s gap therefore does not age the model's memory. Only script time counts.
- All times in records (`text_before`, `text_after`, `boundary_s`) are **script time**: frames of user audio sent so far × 0.08 s. Each model text piece is stamped with the script time at which it arrived.

## 6. Experiment configs

Configs live in [`../experiments/`](../experiments/) and are loaded by `load_config` in [`../src/duplexresume/experiment.py`](../src/duplexresume/experiment.py). Fields:

| Field | Meaning |
|---|---|
| `name` | Results directory name (`/data/results/<name>` on Modal) |
| `script` | Path to the **timed** script, relative to the config file |
| `max_pinned_frames` | The pinned system-prompt cap the server is started with (512 everywhere) |
| `seeds` | Seed list, sent to the server as `seed` (PersonaPlex `seed_all`) |
| `disconnect_at_s` | Target times (mapped to boundaries, section 4) |
| `gap_s` | Seconds between hang-up and reconnect |
| `modes` | Modes to run |
| `probe` | `true` for the age sweep: play the probe clip after the boundary, then stop |
| `gpu_usd_per_s` | GPU price for the `$ per 1k reconnects` column (0.000583 ≈ $2.10/h, "Nov 2026 pricing page") |
| `pace` | Wall seconds per second of script audio (default 1.0, section 8) |
| `mode_seeds` | Run a mode on only the first N seeds (section 7) |

The matrix order is disconnect point → seed → mode (`expand`). The modes take turns, so slow drift on the GPU affects every mode alike. Run IDs are `<mode>-<target, 3 digits>-s<seed>`, e.g. `restore-gpu-060-s1`. The run ID is also the session ID.

### Run: `main.yaml`

| Setting | Value |
|---|---|
| Targets → boundaries | 60 → 65.75 s, 200 → 206.5 s |
| Modes | `none, fresh, text, restore-gpu, restore-cpu, restore-disk, restore-cpu-fp8` |
| Seeds | 1 to 5; `mode_seeds: {fresh: 3, restore-cpu: 1, restore-disk: 1}` |
| Probe | no: the script continues after the boundary to the end |
| Runs | 2 × (5 + 3 + 5 + 5 + 1 + 1 + 5) = **50** |
| Estimate in the config comment | about 4.5 A100 hours at pace 1 |

### Run: `age_sweep.yaml`

| Setting | Value |
|---|---|
| Targets → boundaries | 60 → 65.75, 120 → 114.725, 150 → 145.975, 200 → 206.5, 240 → 238.5 s |
| Modes | `none, fresh, text, restore-gpu` |
| Seeds | 1 to 5; `mode_seeds: {fresh: 3}` |
| Probe | **yes**: the probe clip right after the boundary, then the run ends |
| Runs | 5 × (5 + 3 + 5 + 5) = **90** |
| Estimate in the config comment | about 4.5 A100 hours at pace 1 |

The config comment predicted the crossover (where text starts to beat restore) near `(2048 − pinned prompt frames) / 12.5` s, "about 123 s at the 512-frame cap". That assumed the prompt fills the whole 512-frame cap. The paper later estimates the prompt took about 120 frames, which gives a window of roughly 154 s. The crossover was observed between 207 and 239 s ([06-results.md](06-results.md#6-the-crossover-between-207-and-239-s)).

### Not run: `newproc.yaml`

`restore-disk` against `restore-disk-newproc` at 60 and 200 s, 5 seeds, 20 runs. The config comment estimates "about 1 to 1.5 A100 hours", because each newproc run reloads the model. The restart hook lives in `modal_app.py` (`_run_matrix.restart`). It waits until the server's metrics log has a `saved` line for the session written by the current process (`saved_since`, timeout 120 s), terminates the process and starts a new one. A `newproc` mode without a restart hook fails before any run starts (`ValueError`). The local `duplexresume-exp run` CLI passes no hook, so this config only runs through Modal.

### Not run: `cap_sweep.yaml`

`none` and `text` at 200 s, 3 seeds, 6 runs per cap, at caps 512, 768 and 1024. Through Modal (`sweep` → `cap_sweep(cap)`), the server starts with `--max-pinned-frames <cap>` and results go to `cap_sweep-<cap>`. The local CLI's `--max-pinned-frames` override does the same renaming. Its purpose: how much re-sent text fits, and what a larger cap costs in step time.

Neither config was run within the $30 budget ([06-results.md](06-results.md#not-run)).

## 7. `mode_seeds`

`mode_seeds: {mode: N}` runs that mode on the first N seeds only. Validation: every key must be a mode in the config, and 1 ≤ N ≤ number of seeds.

Why each entry exists (from the config comments):

- `fresh: 3`. A fresh session keeps nothing from before the drop, so 3 seeds are enough to show its floor.
- `restore-cpu: 1`, `restore-disk: 1` (main only). These tiers put back the same bit-identical state as `restore-gpu`. The smoke test showed `equal: true`, 20/20 matching steps, for GPU, CPU and disk. With the same seed, their text matches `restore-gpu`, so one seed each is enough to measure restore time and snapshot size. The comment says to remove a tier from `mode_seeds` if the smoke test ever shows `equal=False` for it.
- `restore-cpu-fp8` is **not** in `mode_seeds`. float8 is lossy (1/20 matching steps in the smoke test), so it runs all 5 seeds.

A consequence: the 1-seed CPU and disk rows show seed 1 only. Their recall (0.80 at 65.75 s, 0.00 at 206.5 s) is one sample, not a mean. Compare it with seed 1 of `restore-gpu`, not with the GPU mean.

## 8. `pace`, and why it stays 1.0

`pace` is wall seconds per second of script audio. 1 means real time, 0.5 means twice as fast, and 0 means as fast as the server answers (used in tests). The client sends one 80 ms frame every `0.08 × pace` s, and the gap is `gap_s × pace`. The idea in [`experiment.py`](../src/duplexresume/experiment.py): output is computed frame by frame, so a faster pace should change cost but not results, as long as the server's step time stays under `pace × 80 ms`.

The smoke test ([`modal_app.py`](../modal_app.py) `smoke`) checks this. It runs one `restore-gpu` session (target 60 s, seed 1) at pace 1, then again at `fast_pace` (default 0.5), and compares the text and scores with `same_outputs`. The result, in [`../results-summary/smoke/pace_check.txt`](../results-summary/smoke/pace_check.txt):

```
pace_check (0.5 vs 1.0): DIFFERENT ['restore-gpu-060-s1']: keep pace 1
```

The step time explains it. With CUDA graphs, a step takes 57.6 ms at p50 and 62.2 ms at p95 ([`../results-summary/smoke/graphs.json`](../results-summary/smoke/graphs.json)). That does not fit in half a frame (40 ms). So both configs ran at `pace: 1.0`, as their saved `config.yaml` files show. Because the pace is part of the saved config, resuming at a different pace raises `ConfigMismatch` instead of mixing paces in one table.

## 9. Metrics, exactly as computed

Per run, `score_run` in [`../src/duplexresume/experiment.py`](../src/duplexresume/experiment.py) scores the text and adds the result as `scores` to the run's line in `runs.jsonl`. The string heuristics live in [`../src/duplexresume/score.py`](../src/duplexresume/score.py). Timings come from [`../src/duplexresume/client.py`](../src/duplexresume/client.py). The table is built by `summarize`.

### Splitting text into before and after

- Modes that reconnect: `text_before` is everything from the first connection and `text_after` everything from the second.
- `none` (no second connection): the single stream is split at the boundary, with times `<= boundary` before and `> boundary` after.

### Normalisation

`_normalize(text)`: lowercase, replace every run of characters outside `[0-9a-z]` with a space, collapse spaces, and pad with one space at each end. Matching is substring search on padded strings, so only whole words match.

### Recall

`recall(text, facts)`: for each fact, `True` if any accepted phrasing, normalised, occurs in the normalised text. `recall_rate` = facts hit / 5.

**The scoring window differs between the experiments.**

| Experiment | Window (script time) | Concretely |
|---|---|---|
| main (`probe: false`) | `[boundary, start of the turn after the boundary turn)` (`_window_end`) | 65.75 → 82.975 s (17.2 s: turn 5 and its reply window); 206.5 → 225.05 s (18.55 s: turn 14 and its reply window) |
| age sweep (`probe: true`) | `[boundary, boundary + probe_end_s + probe_reply_window_s)` | boundary → boundary + 6.1 + 12 = 18.1 s: the probe clip and its reply window, after which the run ends |

The two experiments ask different questions in different windows. **Their recall numbers must not be compared with each other.** Section 5.5 of the paper ([`../paper/duplexresume.pdf`](../paper/duplexresume.pdf)) and [06-results.md](06-results.md#7-question-wording-sensitivity) show how much the wording alone moves recall.

What this heuristic does and does not catch, with examples from the run records:

- "45 day notice" does **not** match `45 days`. In age sweep `text-240-s4` the model said "…gave yourself a 45 day notice", and `notice period` scored `False`.
- A fact can be hit by a wrong or invented statement. In the same run, "You've been with us for three years" counts for `experience`. In main `fresh-060-s1` the model, which never heard the candidate, said "you said you have 3 years of experience, most recently working on a web application with Node.js and MongoDB", and that scored `experience = True`. The paper mentions two such fresh runs in the main experiment (`fresh-060-s1` and `fresh-200-s3` are the two fresh runs with a hit).

### Re-greeting

`regreeted(text)`: the regex `\b(hello|hi|hey|welcome|nice to meet)\b` (case-insensitive) on the after-text whose time is `< boundary + 10 s` (`REGREET_WINDOW_S = 10.0`). The table shows the share of runs with `True`.

### Repeated questions

`repeated_questions(before, after, threshold=0.8)`:

1. `extract_questions` on all before-text and on all after-text. Note that the after-text is **not** windowed here.
2. A question after the boundary counts as repeated if `difflib.SequenceMatcher(None, normalised q, normalised p).ratio() >= 0.8` for any question *p* asked before.

`repeat_count` is the number of such questions. The table shows the mean per cell.

### Timings

| Field | Measured by | From → to |
|---|---|---|
| `reconnect_ms` | client | Start of the reconnect `ws_connect` → handshake byte (`0x00`) received. Includes any wait on the server's session lock, the restore or the system-prompt prefill, and the WebSocket setup. Only set for modes that reconnect. |
| `first_audio_ms` | client | Handshake received → first audio message (`0x01`) on the reconnected socket |
| `restore_ms` | server, `restored` event | Time to copy the snapshot back into the live tensors |
| `snapshot_bytes` | server, `restored` event | Bytes of the stored snapshot (shown as MiB = bytes / 2^20) |
| `lock_wait_ms` | server, `restored` event | Part of the reconnect spent waiting for the session lock, which is held while the previous connection's state is saved. Restore modes only. |
| `restart_ms` | client | `restore-disk-newproc` only: server restart time inside the gap |
| `restore_source` | server | `memory` (found in the session store) or `disk-cold` (loaded from a snapshot written by an earlier process). Every restore in `main` and `age_sweep` was `memory`. |

In the summary table, restore, reconnect and first-audio columns are medians (p50) over the runs in the cell that have the value. Snapshot MiB is also a median.

### `$ per 1k reconnects`

Shown only if the config has `gpu_usd_per_s` (`_cost` in `experiment.py`):

```
seconds = median over runs of (reconnect_ms − lock_wait_ms + restart_ms) / 1000
$ per 1k = seconds × gpu_usd_per_s × 1000
```

`lock_wait_ms` and `restart_ms` count as 0 when missing. The idea is the GPU time one reconnect holds the single-session server: the reconnect itself, minus waiting for the previous save, plus a server restart for newproc. Worked example, `text` at 65.75 s in main: 0.5806 s × 0.000583 $/s × 1000 = **$0.34**. In the actual runs `lock_wait_ms` was about 0.005 ms, so in practice the column is reconnect time × price, which is how the paper describes it.

### Other table columns

- `n`: runs in the cell.
- `recall (mean ± sd)`: mean and sample standard deviation of `recall_rate`. A cell with one run shows the single value.
- `errors`: runs with any error string. Both run tables show 0.

## 10. Resuming after preemption, and `ConfigMismatch`

Modal can preempt a function at any moment. `experiment` and `cap_sweep` in `modal_app.py` are declared with `retries=modal.Retries(max_retries=3)` and a 10 h (experiment) or 3 h (cap sweep) timeout. A retry calls the same function again, and it writes to the same directory `/data/results/<name>`. `run_matrix` makes that safe:

1. **Claim the directory.** `_claim` writes `config.yaml`, the whole `MatrixConfig` including the resolved absolute script path, `pace` and `mode_seeds`. If `config.yaml` already exists and differs in any field, it raises **`ConfigMismatch`** ("holds results for a different config"). That prevents mixing, for example, two paces or two caps in one table.
2. **Write `env.json` once** (Python, torch, CUDA, GPU name, PersonaPlex commit, package version, timestamp).
3. **Read finished runs.** `_finished_runs` parses `runs.jsonl`. A torn last line (invalid JSON) is dropped and the file is rewritten atomically without it.
4. **For each planned run:** skip it if its ID is finished. If a run directory exists without a line (the run started but never finished), delete it and redo the run.
5. **After each run:** if any error is an infrastructure error (`connect_failed`, `handshake_timeout`, `closed`, `server_closed`), raise `ServerUnavailable` **without** recording the run, so a retry redoes it. Otherwise, drop the text lists from the record, add `scores`, append one line to `runs.jsonl`, `flush` + `fsync`, then call `on_run_done` (Modal passes `volume.commit`, so the line survives preemption).

Each run directory also keeps `record.json` (the full record, including `text_before`/`text_after` as `[time, text]` lists) and `model.wav` (the model's audio).

Practical consequences:

- Resume with the **same** config and the same `--pace`. Otherwise you get `ConfigMismatch`.
- On Modal the directory name is fixed (`results/<name>`). Rerunning a finished experiment on the same Volume either skips every run (identical config) or raises `ConfigMismatch` (anything changed). The script path is part of the config, so even moving the code root counts as a change. The committed `results-summary/*/config.yaml` records `script: /root/plexrestore/...` from before the project was renamed, and today's `modal_app.py` uses `/root/duplexresume`. To start over, move or delete the old directory on the Volume first ([07-reproduce.md](07-reproduce.md#starting-over-on-the-same-volume)).
- Locally, `duplexresume-exp run` defaults to a new timestamped directory, `results/<YYYYmmdd-HHMMSS>-<name>`. Pass `--results-dir` to resume one.
