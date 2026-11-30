# 06. Results

This page reports every result of the project: the smoke test (exactness, step time, snapshot size), the main experiment (50 runs) and the recall-against-age sweep (90 runs). It explains what the numbers mean and what they do not. In short: restoring PersonaPlex's saved streaming state is exact on the GPU, pinned-CPU and disk tiers. It reconnects in a median 31 ms against 677 ms for text replay, and it never re-greets (0 of 49 runs, against 56 of 56 for fresh and text replay). Up to the 206.5 s boundary, restore and text replay recall the five facts equally well within noise. At 238.5 s restore drops to the level of an uninterrupted session (0.08) while text replay holds at 0.52 (p = 0.024). All 140 runs finished with 0 errors. Numbers come only from [`../results-summary/`](../results-summary/) and the paper ([`../paper/duplexresume.pdf`](../paper/duplexresume.pdf), source [`../paper/duplexresume.tex`](../paper/duplexresume.tex)). Where the two differ, this page says so. How each metric is computed is in [05-experiments.md](05-experiments.md#9-metrics-exactly-as-computed).

**Contents**

1. [Setup at a glance](#1-setup-at-a-glance)
2. [Smoke test: exactness, step time, snapshot size](#2-smoke-test-exactness-step-time-snapshot-size)
3. [Main experiment (50 runs)](#3-main-experiment-50-runs)
4. [Age sweep (90 runs)](#4-age-sweep-90-runs)
5. [Key findings](#5-key-findings)
6. [The crossover between 207 and 239 s](#6-the-crossover-between-207-and-239-s)
7. [Question-wording sensitivity](#7-question-wording-sensitivity)
8. [float8 snapshots](#8-float8-snapshots)
9. [Statistics](#9-statistics)
10. [Limitations](#10-limitations)
11. [Not run](#not-run)
12. [Where sources disagree](#12-where-sources-disagree)

---

## 1. Setup at a glance

| Item | Value | Source |
|---|---|---|
| Model | NVIDIA PersonaPlex 7B (`nvidia/personaplex-7b-v1`), `moshi-personaplex` at commit `16419a2ef7b98611f58c9df07477d00e5ad61d5f` | `env.json` |
| Software | Python 3.12.16, torch 2.4.1+cu121, CUDA 12.1 | `env.json` |
| GPU | `NVIDIA A100-SXM4-40GB` (smoke, main); `NVIDIA A100-SXM4-80GB` (age sweep, see [section 12](#12-where-sources-disagree)) | `env.json` |
| Settings | `max_pinned_frames` 512, `gap_s` 5, `pace` 1.0 | `config.yaml` |
| Runs | main 50, age sweep 90; 0 errors | `runs.jsonl`, `summary.md` |
| Run dates | smoke 2026-11-30 14:49 and 15:15 UTC; main created 15:29 UTC; age sweep 17:00 UTC | `env.json` `created` |
| Total GPU credit | **$20.17**, covering the 140 runs plus a smoke test, a pilot and a short live session | paper §4.4 |

## 2. Smoke test: exactness, step time, snapshot size

Source: [`../results-summary/smoke/graphs.json`](../results-summary/smoke/graphs.json) and [`no-graphs.json`](../results-summary/smoke/no-graphs.json), produced by [`../scripts/smoke.py`](../scripts/smoke.py).

Procedure per case: seed 1, system prompt, step *N* frames of the rendered interview audio, capture, step 20 more frames (tokens A), restore, step the same 20 frames again (tokens B). An exact tier must give A == B.

### With CUDA graphs (the configuration used for every run)

| Tier | Frames before save | Equal | Matching steps | Snapshot MiB | Full state MiB | Save ms | Restore ms |
|---|---|---|---|---|---|---|---|
| gpu | 50 | yes | 20/20 | 218.2 | 1183.4 | 36.8 | 24.2 |
| cpu (pinned) | 50 | yes | 20/20 | 218.2 | 1183.4 | 442.0 | 31.3 |
| disk | 50 | yes | 20/20 | 218.2 | 1183.4 | 615.2 | 147.5 |
| cpu, fp8 | 50 | **no** | 1/20 | 170.1 | 1183.4 | 45.6 | 34.1 |
| cpu (after ring wrap) | 2100 | yes | 20/20 | 1183.4 | 1183.4 | 447.7 | 211.1 |
| cpu, fp8 (after ring wrap) | 2100 | **no** | 0/20 | 648.0 | 1183.4 | 95.9 | 92.9 |

### Without CUDA graphs (`NO_CUDA_GRAPH=1`)

| Tier | Frames | Equal | Matching | Snapshot MiB | Save ms | Restore ms |
|---|---|---|---|---|---|---|
| gpu | 50 | yes | 20/20 | 218.2 | 72.6 | 23.3 |
| cpu | 50 | yes | 20/20 | 218.2 | 726.7 | 29.7 |
| disk | 50 | yes | 20/20 | 218.2 | 594.8 | 146.3 |
| cpu, fp8 | 50 | no | 1/20 | 170.1 | 327.7 | 32.2 |
| cpu (wrap) | 2100 | yes | 20/20 | 1183.4 | 671.5 | 125.8 |
| cpu, fp8 (wrap) | 2100 | no | 0/20 | 648.0 | 137.0 | 80.5 |

### Step time and memory

| | CUDA graphs | No CUDA graphs |
|---|---|---|
| Step p50 | 57.6 ms | 318.0 ms |
| Step p95 | 62.2 ms | 373.0 ms |
| Steps over the 80 ms budget | 3 | 4520 |
| Peak GPU memory | 18.70 GiB | 18.69 GiB |

What this shows:

- **Exact tiers are exact**, with and without CUDA graphs, before and after the 2048-slot ring KV cache wraps (2100 frames > 2048).
- **float8 is not exact.** Only 1 of 20 steps matched (0 of 20 after the wrap).
- **CUDA graphs are required for real time.** Without them a step takes about 4× the 80 ms frame budget.
- **Snapshot size grows with the conversation until the ring is full.** Before the wrap only the filled slots are saved: 218 MiB after 50 frames, 1183 MiB once full. See [04-snapshot-and-restore.md](04-snapshot-and-restore.md).

### Pace check

[`../results-summary/smoke/pace_check.txt`](../results-summary/smoke/pace_check.txt) holds one `restore-gpu` session (60 s target, seed 1) at pace 1:

| mode | at (s) | n | recall | repeats | re-greet | restore ms | reconnect ms | first audio ms | snapshot MiB | errors |
|---|---|---|---|---|---|---|---|---|---|---|
| restore-gpu | 60 | 1 | 0.60 | 0.0 | 0% | 22.6 | 40.4 | 1.5 | 629.9 | 0 |

…followed by `pace_check (0.5 vs 1.0): DIFFERENT ['restore-gpu-060-s1']: keep pace 1`. At pace 0.5 the outputs changed, because a 62 ms p95 step does not fit in a 40 ms half-frame. All experiments therefore ran in real time ([05-experiments.md](05-experiments.md#8-pace-and-why-it-stays-10)).

## 3. Main experiment (50 runs)

Source: [`../results-summary/main/summary.md`](../results-summary/main/summary.md), verbatim. Targets 60 and 200 s map to boundaries **65.75 s** and **206.5 s**. Recall is scored from the boundary to the start of the turn after the script's own recap request (turn 5 or turn 14), so it is **not comparable** with the age sweep.

| mode | at (s) | n | recall (mean ± sd) | repeats | re-greet | restore ms p50 | reconnect ms p50 | first audio ms p50 | snapshot MiB | errors | $ per 1k reconnects |
|---|---|---|---|---|---|---|---|---|---|---|---|
| none | 60 | 5 | 0.68 ± 0.11 | 0.2 | 0% | - | - | - | - | 0 | - |
| fresh | 60 | 3 | 0.07 ± 0.12 | 0.0 | 100% | - | 324.5 | 3.1 | - | 0 | 0.19 |
| text | 60 | 5 | 0.64 ± 0.17 | 0.6 | 100% | - | 580.6 | 3.1 | - | 0 | 0.34 |
| restore-gpu | 60 | 5 | 0.52 ± 0.18 | 0.6 | 0% | 15.1 | 29.4 | 1.4 | 629.9 | 0 | 0.02 |
| restore-cpu | 60 | 1 | 0.80 | 0.0 | 0% | 34.6 | 49.2 | 1.4 | 629.9 | 0 | 0.03 |
| restore-disk | 60 | 1 | 0.80 | 0.0 | 0% | 124.4 | 139.4 | 3.0 | 629.9 | 0 | 0.08 |
| restore-cpu-fp8 | 60 | 5 | 0.60 ± 0.20 | 0.8 | 0% | 31.2 | 45.6 | 3.2 | 371.3 | 0 | 0.03 |
| none | 200 | 5 | 0.12 ± 0.18 | 0.8 | 0% | - | - | - | - | 0 | - |
| fresh | 200 | 3 | 0.07 ± 0.12 | 0.3 | 100% | - | 322.1 | 3.1 | - | 0 | 0.19 |
| text | 200 | 5 | 0.48 ± 0.30 | 0.2 | 100% | - | 696.1 | 2.1 | - | 0 | 0.41 |
| restore-gpu | 200 | 5 | 0.24 ± 0.26 | 0.2 | 0% | 14.6 | 28.2 | 3.1 | 1183.4 | 0 | 0.02 |
| restore-cpu | 200 | 1 | 0.00 | 0.0 | 0% | 54.5 | 68.4 | 1.4 | 1183.4 | 0 | 0.04 |
| restore-disk | 200 | 1 | 0.00 | 0.0 | 0% | 182.7 | 196.9 | 1.3 | 1183.4 | 0 | 0.11 |
| restore-cpu-fp8 | 200 | 5 | 0.08 ± 0.11 | 0.6 | 0% | 48.9 | 63.6 | 1.4 | 648.0 | 0 | 0.04 |

Reading notes:

- `restore-cpu` and `restore-disk` ran **one seed** (seed 1). Their 0.80 and 0.00 are single runs, not means. They restore the same bit-identical state as `restore-gpu`, and `restore-gpu` seed 1 also scored 0.80 at 65.75 s and 0.00 at 206.5 s.
- The paper's Table A1 is this table rounded to whole milliseconds and MiB (e.g. fresh 324.5 → "325").

## 4. Age sweep (90 runs)

Source: [`../results-summary/age_sweep/summary.md`](../results-summary/age_sweep/summary.md), verbatim. Each run asks the same recall question right after the boundary ("Sorry, quick check before we go on: could you remind me what you know about me so far?") and scores only the 18.1 s that follow (6.1 s of question + 12 s of reply window).

| mode | at (s) | n | recall (mean ± sd) | repeats | re-greet | restore ms p50 | reconnect ms p50 | first audio ms p50 | snapshot MiB | errors | $ per 1k reconnects |
|---|---|---|---|---|---|---|---|---|---|---|---|
| none | 60 | 5 | 0.28 ± 0.23 | 0.0 | 0% | - | - | - | - | 0 | - |
| fresh | 60 | 3 | 0.00 ± 0.00 | 0.0 | 100% | - | 326.1 | 2.0 | - | 0 | 0.19 |
| text | 60 | 5 | 0.56 ± 0.38 | 0.2 | 100% | - | 633.5 | 3.1 | - | 0 | 0.37 |
| restore-gpu | 60 | 5 | 0.56 ± 0.26 | 0.0 | 0% | 29.2 | 45.0 | 3.0 | 629.9 | 0 | 0.03 |
| none | 120 | 5 | 0.68 ± 0.11 | 0.2 | 0% | - | - | - | - | 0 | - |
| fresh | 120 | 3 | 0.00 ± 0.00 | 0.0 | 100% | - | 323.3 | 1.8 | - | 0 | 0.19 |
| text | 120 | 5 | 0.64 ± 0.26 | 0.0 | 100% | - | 652.2 | 1.4 | - | 0 | 0.38 |
| restore-gpu | 120 | 5 | 0.52 ± 0.18 | 0.0 | 0% | 28.4 | 43.3 | 1.4 | 935.9 | 0 | 0.03 |
| none | 150 | 5 | 0.36 ± 0.17 | 0.4 | 0% | - | - | - | - | 0 | - |
| fresh | 150 | 3 | 0.00 ± 0.00 | 0.0 | 100% | - | 327.1 | 1.5 | - | 0 | 0.19 |
| text | 150 | 5 | 0.44 ± 0.30 | 0.0 | 100% | - | 697.2 | 3.0 | - | 0 | 0.41 |
| restore-gpu | 150 | 5 | 0.64 ± 0.09 | 0.2 | 0% | 17.3 | 33.5 | 1.5 | 1131.4 | 0 | 0.02 |
| none | 200 | 5 | 0.56 ± 0.09 | 0.2 | 0% | - | - | - | - | 0 | - |
| fresh | 200 | 3 | 0.00 ± 0.00 | 0.0 | 100% | - | 328.8 | 3.1 | - | 0 | 0.19 |
| text | 200 | 5 | 0.52 ± 0.23 | 0.0 | 100% | - | 697.6 | 1.4 | - | 0 | 0.41 |
| restore-gpu | 200 | 5 | 0.44 ± 0.17 | 0.4 | 0% | 14.3 | 29.3 | 3.0 | 1183.4 | 0 | 0.02 |
| none | 240 | 5 | 0.08 ± 0.18 | 0.0 | 0% | - | - | - | - | 0 | - |
| fresh | 240 | 3 | 0.00 ± 0.00 | 0.0 | 100% | - | 329.0 | 3.0 | - | 0 | 0.19 |
| text | 240 | 5 | 0.52 ± 0.23 | 0.0 | 100% | - | 753.2 | 1.4 | - | 0 | 0.44 |
| restore-gpu | 240 | 5 | 0.08 ± 0.18 | 0.6 | 0% | 14.8 | 29.4 | 1.4 | 1183.4 | 0 | 0.02 |

The `at (s)` column holds targets. The real boundaries are 65.75, 114.725, 145.975, 206.5 and 238.5 s.

### Recall by boundary (the paper's Table 4)

| Boundary (s) | none | fresh | text replay | restore (GPU) | p (text vs restore) |
|---|---|---|---|---|---|
| 65.75 | 0.28 ± 0.23 | 0.00 | 0.56 ± 0.38 | 0.56 ± 0.26 | 1.00 |
| 114.7 | 0.68 ± 0.11 | 0.00 | 0.64 ± 0.26 | 0.52 ± 0.18 | 0.60 |
| 146.0 | 0.36 ± 0.17 | 0.00 | 0.44 ± 0.30 | 0.64 ± 0.09 | 0.32 |
| 206.5 | 0.56 ± 0.09 | 0.00 | 0.52 ± 0.23 | 0.44 ± 0.17 | 0.76 |
| **238.5** | **0.08 ± 0.18** | 0.00 | **0.52 ± 0.23** | **0.08 ± 0.18** | **0.024** |

### Which facts were recalled (age sweep, runs that hit each fact)

Computed from `results-summary/age_sweep/runs.jsonl`. Each cell is the number of runs (out of 5) in which the fact was matched.

| Boundary | Mode | name | experience | main language | last project | notice period |
|---|---|---|---|---|---|---|
| 65.75 | none | 0 | 1 | 2 | 1 | 3 |
| 65.75 | text | 3 | 4 | 3 | 3 | 1 |
| 65.75 | restore-gpu | 1 | 3 | 5 | 3 | 2 |
| 206.5 | none | 0 | 5 | 5 | 4 | 0 |
| 206.5 | text | 4 | 4 | 3 | 2 | 0 |
| 206.5 | restore-gpu | 0 | 4 | 5 | 2 | 0 |
| 238.5 | none | 0 | 1 | 1 | 0 | 0 |
| 238.5 | text | 4 | 4 | 3 | 2 | 0 |
| 238.5 | restore-gpu | 0 | 1 | 1 | 0 | 0 |

Restored and uninterrupted sessions almost never say the candidate's name. Text replay usually does, because its prompt contains "name: Arjun Mehta". At 238.5 s the restore and `none` rows are identical, fact for fact.

## 5. Key findings

### Exact restore

GPU, pinned-CPU and disk restores reproduce the next 20 steps exactly, with CUDA graphs on and off, including after the ring wraps (section 2). In the experiments, every restore was served from memory (`restore_source: memory` in all restore runs). No run needed a cold disk load.

### Reconnect latency and cost

Pooled over both experiments (recomputed from `runs.jsonl`; matches the paper's Figure 1):

| Mode | Runs | Reconnect p50 (ms) | Max (ms) | Restore p50 (ms) |
|---|---|---|---|---|
| restore, GPU | 35 | 31.4 | 46.7 | 15.7 |
| restore, CPU | 2 | 58.8 | 68.4 | 44.6 |
| restore, CPU float8 | 10 | 61.5 | 64.0 | 46.6 |
| restore, disk | 2 | 168.2 | 196.9 | 153.5 |
| fresh | 21 | 326.1 | 486.1 | - |
| text replay | 35 | 676.9 | 825.2 | - |

- GPU restore costs about **$0.02** of GPU time per thousand reconnects and text replay about **$0.39** (pooled medians × $2.10/h; per-cell values are in the tables).
- Text replay's reconnect grows with how late the drop is. In the age sweep its p50 rises from 633.5 ms at 65.75 s to 753.2 ms at 238.5 s. Its prompt lists every question asked so far, so the prefill gets longer. Fresh stays at about 322 to 329 ms.
- Restore time does not grow once the ring is full (14 to 15 ms GPU restore at 206.5 and 238.5 s). In the age sweep the GPU restore p50 was higher at 65.75 and 114.7 s (29.2, 28.4 ms) than in the main experiment at 65.75 s (15.1 ms). The data does not say why. Note that the age sweep's `env.json` reports a different GPU model (section 12).
- `lock_wait_ms` (waiting for the previous connection's save) was about 0.005 ms in every restore run, so the save never delayed a reconnect here.
- `first_audio_ms` is 1 to 3 ms in every mode. After the handshake, audio starts almost at once.

### Snapshot size

| Boundary | Frames held (approx.) | Exact snapshot MiB | float8 MiB |
|---|---|---|---|
| 65.75 s | 942 (paper) | 629.9 | 371.3 |
| 114.7 s | | 935.9 | |
| 146.0 s | | 1131.4 | |
| 206.5 s and later | full ring (2048) | 1183.4 | 648.0 |

A full-ring snapshot (1183 MiB, or 648 MiB in float8) bounds how many idle sessions one GPU or host can hold.

### No restart of the dialogue

| Group | Re-greeted |
|---|---|
| All restore runs (all tiers, both experiments) | **0 of 49** |
| `none` | 0 of 35 |
| `fresh` + `text` | **56 of 56** |

Text replay re-greets every time, even though its prompt ends with "Continue the interview; do not greet again." Short excerpts from the run records (text after the boundary, `record.json`):

| Run | Model says (start of the reply) |
|---|---|
| main `restore-gpu-060-s1` | "Sure, Arjun. You have 3 years of Rust experience, most recently working on a payment service. Your notice period is 45 days, …" |
| main `text-060-s1` | "Hello, thank you for calling Northwind Robotics. Sure thing. My name is Priya. I' speaking with Arjun. …" |
| main `fresh-060-s1` | "Hello, thanks for calling Northwind Robotics. How can I help you? …" |
| age sweep `restore-gpu-060-s2` | "Of course, Arjun. You told me you have 3 years of experience working mostly in Rust, and your last project was a payment reconciliation service. …" |
| age sweep `text-060-s2` | "Hello, Northwind Robotics. Sure, no problem. Just to confirm, your name is Arjun. …" |

(Apostrophe glitches such as "I' speaking" are in the model's text stream as recorded.)

### Recall is bounded by the model's memory

Up to 206.5 s, restore and text replay recall within noise of each other (p ≥ 0.3). At 238.5 s restore falls to 0.08, exactly the uninterrupted session's level, while text replay keeps 0.52 (p = 0.024). The main experiment points the same way at 206.5 s (restore 0.24, text 0.48, none 0.12; p = 0.31, not significant).

| Run (age sweep, 238.5 s) | Model says |
|---|---|
| `restore-gpu-240-s1` | "No problem. It's fine. I onlyve heard a few things, but everything is confirmed. You' all set. Have a great day!" |
| `none-240-s1` | "You mentioned backend experience, Python, and a few projects. That's all I' got. Have a great day!" |
| `text-240-s4` | "Hello, welcome to Northwind Robotics. Sure! Okay, I know your name is Arjun Mehta. You've been with us for three years. You mainly work in Rust. …" |

## 6. The crossover between 207 and 239 s

**Observation.** In the age sweep, text replay overtakes restore between the 206.5 s and 238.5 s boundaries. Restore tracks the `none` control throughout. At 238.5 s they are identical (0.08 ± 0.18, the same per-fact hits).

**Prediction versus observation.** The `age_sweep.yaml` comment predicted the crossover near `(2048 − pinned prompt frames) / 12.5` ≈ 123 s, assuming the prompt fills the 512-frame cap. It came much later.

**Window explanation (a hypothesis, as stated in the paper, §6.1; not tested directly):**

1. The ring KV cache holds 2048 positions (163.84 s at 12.5 frames/s). The system prompt is pinned at the start.
2. The paper estimates from the server's frame counter that the prompt took about **120 frames**. That leaves a sliding window of about (2048 − 120) / 12.5 ≈ **154 s** of conversation. This also fits the 630 MiB snapshot "after 942 frames" at 65.75 s: 65.75 × 12.5 ≈ 822 frames + ~120.
3. The candidate's facts end at 44.1 s, so they would leave the window by about **198 s**. Yet recall at 206.5 s is still high for restore (0.44) and `none` (0.56).
4. The explanation the paper offers: after the recap request at 65.75 s, the model restated the facts itself at about **71 to 83 s**. That recap keeps them in the window until roughly **225 to 237 s**. By 238.5 s the recap has also left, and both curves drop.

So restore can recall only what the uninterrupted session still holds. Text replay does not depend on the model's memory, because the facts sit in the pinned prompt. The paper's conclusion is that the two are complementary: restore the exact state, and add to the pinned prompt only the facts that have aged out of the window. That hybrid was not built or measured.

**Training length caveat.** PersonaPlex was trained on sequences of at most 2048 frames (163.84 s). Every boundary after that (206.5 and 238.5 s) runs the model past its training length, in every mode. That is why each mode is compared with the `none` control at the same point.

## 7. Question-wording sensitivity

The main experiment and the age sweep ask different questions at the same boundaries. Up to the boundary, the `none` sessions are the same conversation (same audio, same seeds). Only the question differs:

| Boundary | Question | `none` recall |
|---|---|---|
| 65.75 s | main, turn 5: "Before we continue, could you quickly sum up what you know about me so far?" | 0.68 ± 0.11 |
| 65.75 s | age sweep probe: "Sorry, quick check before we go on: could you remind me what you know about me so far?" | 0.28 ± 0.23 |
| 206.5 s | main, turn 14: "Sorry, I lost my train of thought. Could you remind me what you already know about my background?" | 0.12 ± 0.18 |
| 206.5 s | age sweep probe (as above) | 0.56 ± 0.09 |

The same state gives very different recall depending on how the question is worded, and the ranking flips between the two boundaries. The scoring windows are also slightly different (17.2 or 18.55 s against 18.1 s). Recall levels are therefore specific to the question. **Compare modes only under the same question, within one experiment.**

## 8. float8 snapshots

| | 65.75 s | 206.5 s |
|---|---|---|
| Snapshot (exact → fp8) | 629.9 → 371.3 MiB | 1183.4 → 648.0 MiB |
| Recall, `restore-gpu` (5 seeds) | 0.52 ± 0.18 | 0.24 ± 0.26 |
| Recall, `restore-cpu-fp8` (5 seeds) | 0.60 ± 0.20 | 0.08 ± 0.11 |
| Restore p50 (fp8) | 31.2 ms | 48.9 ms |
| Re-greet | 0% | 0% |

float8 storage roughly halves the snapshot but is not exact (smoke test: 1/20 and 0/20 matching steps). Recall was close to the exact tiers at 65.75 s and lower at 206.5 s (0.08 against 0.24). Neither difference is significant with 5 runs each (recomputed p = 0.76 and 0.41). The paper compares 0.60 at 65.75 s with "the exact tiers" generally. Against the 5-seed GPU tier it is 0.60 vs 0.52. One transcript at 206.5 s (`restore-cpu-fp8-200-s1`) wraps up without any facts: "No problem, we'll Oh yes, thanks. Everything is confirmed. Have a great day!"

## 9. Statistics

The paper uses **two-sided exact permutation tests on per-run recall, 5 runs against 5**: all C(10,5) = 252 splits of the pooled ten values, with p = the share whose |difference of means| is at least the observed one. They were recomputed for this page from `results-summary/*/runs.jsonl` with a short local script (not in the repo). The paper's values are reproduced exactly:

| Comparison | Per-run recall | p |
|---|---|---|
| Age 65.75 s, text vs restore | text [0.4, 0.8, 0.0, 0.6, 1.0]; restore [0.6, 0.8, 0.8, 0.2, 0.4] | 1.000 |
| Age 114.7 s, text vs restore | [0.4, 1.0, 0.8, 0.6, 0.4]; [0.6, 0.4, 0.4, 0.8, 0.4] | 0.603 |
| Age 146.0 s, text vs restore | [0.4, 0.6, 0.4, 0.8, 0.0]; [0.6, 0.6, 0.6, 0.8, 0.6] | 0.317 |
| Age 206.5 s, text vs restore | [0.4, 0.2, 0.6, 0.8, 0.6]; [0.6, 0.2, 0.4, 0.4, 0.6] | 0.762 |
| **Age 238.5 s, text vs restore** | [0.4, 0.2, 0.6, 0.8, 0.6]; [0.0, 0.0, 0.4, 0.0, 0.0] | **0.024** |
| Main 65.75 s, text vs restore | [0.8, 0.8, 0.4, 0.6, 0.6]; [0.8, 0.4, 0.6, 0.4, 0.4] | 0.476 |
| Main 206.5 s, text vs restore | [0.6, 0.4, 0.8, 0.0, 0.6]; [0.0, 0.2, 0.0, 0.6, 0.4] | 0.310 |

Other comparisons the recomputation produced. The paper does not report these, and they are uncorrected:

| Comparison | p |
|---|---|
| Age 238.5 s, restore vs none | 1.000 (identical values) |
| Age 238.5 s, text vs none | 0.024 |
| Age 146.0 s, restore vs none | 0.040 (restore *above* the control) |
| Main 65.75 s, fp8 vs restore-gpu | 0.762 |
| Main 206.5 s, fp8 vs restore-gpu | 0.405 |

With 5 runs per group, the smallest p a 5-vs-5 exact test can give is 2/252 ≈ 0.008. More than ten tests have been run across these tables, and none are corrected for multiple testing. One p near 0.04 among them is weak evidence. The 238.5 s result is the only one the paper calls significant. Read it as "consistent with the window explanation", not as proof of it.

## 10. Limitations

From the paper (§7) and the README:

- **Scale.** One model, one scripted interview, one synthetic candidate voice, five seeds per cell (three for `fresh`, one for the CPU and disk tiers in main). Most recall differences before 207 s are within noise.
- **Scoring is heuristic.** Recall is a whole-word keyword match. It misses paraphrases ("45 day notice" does not match `45 days`, as in age sweep `text-240-s4`) and accepts invented facts: two `fresh` runs in main (`fresh-060-s1`, `fresh-200-s3`) scored `experience` without ever hearing it. Re-greeting is a word list. Repeats use a 0.8 string-similarity threshold. Transcripts were spot-checked by hand.
- **The user track does not react.** It is a fixed recording.
- **The text summary is a best case.** It comes from the script, not from what the model understood.
- **Voice out of distribution.** The candidate is rendered with Kokoro. The released checkpoint was trained on Chatterbox-generated and Fisher speech (README). This affects every mode alike.
- **Past the training length.** Disconnects after 164 s run the model beyond the 2048-frame training length.
- **Restore is not a replay of the control.** The RNG state is restored too, but the input around the drop differs (the last few frames before the disconnect are not delivered, and audio resumes after the gap), so sampled output after a reconnect can differ from an uninterrupted session's.
- **Disk restore right after a save** may read from the operating system's page cache, so it can look faster than a cold read (README).
- **One session at a time**, as in PersonaPlex. No batching.

## Not run

Within the $30 budget, these were planned and built but not run (paper §7; configs in [`../experiments/`](../experiments/)):

| Not run | Config | What it would measure |
|---|---|---|
| Restore into a new server process | `newproc.yaml` (20 runs) | `restore-disk` against `restore-disk-newproc`: whether a snapshot survives a server restart, and the restart's cost |
| Larger pinned prompts | `cap_sweep.yaml` (6 runs × caps 512/768/1024) | How much re-sent text fits, and the step-time cost of a larger cap |
| Moving a session across machines | none | Restore on a different host. The README notes that newproc would only restore from the same container's local disk. |
| The hybrid (restore + re-pinned aged-out facts) | none | The paper's proposed next step |

## 12. Where sources disagree

| Topic | What differs | Which to trust |
|---|---|---|
| Package name in records | `env.json` key `"plexrestore": "0.1.0"`; `config.yaml` script path `/root/plexrestore/...` | Old project name at run time. Today's code writes `"duplexresume"` and `/root/duplexresume`. |
| Rounding | Paper Table A1 rounds `summary.md` (e.g. 324.5 → 325 ms, 629.9 → 630 MiB) | Same data. |
| Facts end time | Script comment "about the first 40 s"; paper "first 44 s" | Rendered timing: 44.1 s. |
| Cost basis | The paper says cost = reconnect time × price. The code subtracts `lock_wait_ms` and adds `restart_ms`. | Same result here (lock wait ≈ 0.005 ms, no restarts). |

Two things in the paper could not be checked against `results-summary/`: the ~120-frame prompt estimate (inferred by the paper from the server's frame counter, which the summary does not include), and the timing of the model's recap at 71 to 83 s, which depends on reading per-run transcripts. The $20.17 total and the $30 budget appear only in the paper.
