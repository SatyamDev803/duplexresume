# 06. Results

This page reports all results of the project: the smoke test (exactness, step time, snapshot size), the main experiment (50 runs) and the age sweep, which measures recall as a function of the disconnect boundary (90 runs). For each result it states what the measurement supports and where its interpretation is limited. Restoring PersonaPlex's saved streaming state was exact on the GPU, pinned-CPU and disk tiers. Restore reconnected in a median of 31 ms, compared with 677 ms for text replay, and no restored session re-greeted the user (0 of 49 runs, against 56 of 56 for fresh sessions and text replay). Up to the 206.5 s boundary, recall of the five facts did not differ measurably between restore and text replay. At 238.5 s, recall after restore fell to the level of an uninterrupted session (0.08), while text replay retained 0.52 (p = 0.024). All 140 runs completed with 0 errors. The numbers on this page are taken only from [`../results-summary/`](../results-summary/) and the paper ([`../paper/duplexresume.pdf`](../paper/duplexresume.pdf), source [`../paper/duplexresume.tex`](../paper/duplexresume.tex)); where the two differ, the page says so. The computation of each metric is described in [05-experiments.md](05-experiments.md#9-metrics-exactly-as-computed).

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
| GPU | `NVIDIA A100-SXM4-40GB` (smoke, main); `NVIDIA A100-SXM4-80GB` (age sweep) | `env.json` |
| Settings | `max_pinned_frames` 512, `gap_s` 5, `pace` 1.0 | `config.yaml` |
| Runs | main 50, age sweep 90; 0 errors | `runs.jsonl`, `summary.md` |
| Run dates | smoke 2026-11-30 14:49 and 15:15 UTC; main created 15:29 UTC; age sweep 17:00 UTC | `env.json` `created` |
| Compute | 8.3 GPU-hours of server time for the two experiments (3.7 main, 4.5 age sweep), excluding the smoke test and a pilot | paper, Section IV-E |

## 2. Smoke test: exactness, step time, snapshot size

Source: [`../results-summary/smoke/graphs.json`](../results-summary/smoke/graphs.json) and [`no-graphs.json`](../results-summary/smoke/no-graphs.json), produced by [`../scripts/smoke.py`](../scripts/smoke.py).

Each case proceeds as follows: with seed 1 and the system prompt, the model steps through *N* frames of the rendered interview audio; the state is captured; the model steps through 20 further frames (tokens A); the state is restored; and the same 20 frames are stepped again (tokens B). An exact tier must give A == B.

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

The exact tiers reproduced all 20 steps with and without CUDA graphs, both before and after the 2048-position ring KV cache wraps (2100 frames > 2048). Float8 storage was not exact: 1 of 20 steps matched, and 0 of 20 after the wrap. Without CUDA graphs a step takes about 4× the 80 ms frame budget, so real-time operation requires them. The snapshot grows with the conversation until the ring is full, because before the wrap only the filled positions are saved: 218 MiB after 50 frames and 1183 MiB once the ring is full (see [04-snapshot-and-restore.md](04-snapshot-and-restore.md)).

### Pace check

[`../results-summary/smoke/pace_check.txt`](../results-summary/smoke/pace_check.txt) records one `restore-gpu` session (60 s target, seed 1) at pace 1:

| mode | at (s) | n | recall | repeats | re-greet | restore ms | reconnect ms | first audio ms | snapshot MiB | errors |
|---|---|---|---|---|---|---|---|---|---|---|
| restore-gpu | 60 | 1 | 0.60 | 0.0 | 0% | 22.6 | 40.4 | 1.5 | 629.9 | 0 |

The file ends with `pace_check (0.5 vs 1.0): DIFFERENT ['restore-gpu-060-s1']: keep pace 1`. At pace 0.5 the outputs changed, because a step of 62 ms at the 95th percentile does not fit within a 40 ms half-frame. All experiments were therefore run in real time ([05-experiments.md](05-experiments.md#8-pace-and-why-it-stays-10)).

## 3. Main experiment (50 runs)

Source: [`../results-summary/main/summary.md`](../results-summary/main/summary.md), reproduced without its final `$ per 1k reconnects` column. Targets of 60 and 200 s map to boundaries at 65.75 s and 206.5 s. Recall is scored from the boundary to the start of the turn after the script's own recap request (turn 5 or turn 14), so it is not comparable with recall in the age sweep.

| mode | at (s) | n | recall (mean ± sd) | repeats | re-greet | restore ms p50 | reconnect ms p50 | first audio ms p50 | snapshot MiB | errors |
|---|---|---|---|---|---|---|---|---|---|---|
| none | 60 | 5 | 0.68 ± 0.11 | 0.2 | 0% | - | - | - | - | 0 |
| fresh | 60 | 3 | 0.07 ± 0.12 | 0.0 | 100% | - | 324.5 | 3.1 | - | 0 |
| text | 60 | 5 | 0.64 ± 0.17 | 0.6 | 100% | - | 580.6 | 3.1 | - | 0 |
| restore-gpu | 60 | 5 | 0.52 ± 0.18 | 0.6 | 0% | 15.1 | 29.4 | 1.4 | 629.9 | 0 |
| restore-cpu | 60 | 1 | 0.80 | 0.0 | 0% | 34.6 | 49.2 | 1.4 | 629.9 | 0 |
| restore-disk | 60 | 1 | 0.80 | 0.0 | 0% | 124.4 | 139.4 | 3.0 | 629.9 | 0 |
| restore-cpu-fp8 | 60 | 5 | 0.60 ± 0.20 | 0.8 | 0% | 31.2 | 45.6 | 3.2 | 371.3 | 0 |
| none | 200 | 5 | 0.12 ± 0.18 | 0.8 | 0% | - | - | - | - | 0 |
| fresh | 200 | 3 | 0.07 ± 0.12 | 0.3 | 100% | - | 322.1 | 3.1 | - | 0 |
| text | 200 | 5 | 0.48 ± 0.30 | 0.2 | 100% | - | 696.1 | 2.1 | - | 0 |
| restore-gpu | 200 | 5 | 0.24 ± 0.26 | 0.2 | 0% | 14.6 | 28.2 | 3.1 | 1183.4 | 0 |
| restore-cpu | 200 | 1 | 0.00 | 0.0 | 0% | 54.5 | 68.4 | 1.4 | 1183.4 | 0 |
| restore-disk | 200 | 1 | 0.00 | 0.0 | 0% | 182.7 | 196.9 | 1.3 | 1183.4 | 0 |
| restore-cpu-fp8 | 200 | 5 | 0.08 ± 0.11 | 0.6 | 0% | 48.9 | 63.6 | 1.4 | 648.0 | 0 |

Two notes apply to this table. First, `restore-cpu` and `restore-disk` ran one seed (seed 1), so their values of 0.80 and 0.00 are single runs rather than means. They restore the same bit-identical state as `restore-gpu`, and seed 1 of `restore-gpu` also scored 0.80 at 65.75 s and 0.00 at 206.5 s. Second, Table VI of the paper is this table rounded to whole milliseconds and MiB (for example, fresh 324.5 → "325").

## 4. Age sweep (90 runs)

Source: [`../results-summary/age_sweep/summary.md`](../results-summary/age_sweep/summary.md), reproduced without its final `$ per 1k reconnects` column. Each run asks the same recall question immediately after the boundary ("Sorry, quick check before we go on: could you remind me what you know about me so far?") and scores only the following 18.1 s (6.1 s of question and a 12 s reply window).

| mode | at (s) | n | recall (mean ± sd) | repeats | re-greet | restore ms p50 | reconnect ms p50 | first audio ms p50 | snapshot MiB | errors |
|---|---|---|---|---|---|---|---|---|---|---|
| none | 60 | 5 | 0.28 ± 0.23 | 0.0 | 0% | - | - | - | - | 0 |
| fresh | 60 | 3 | 0.00 ± 0.00 | 0.0 | 100% | - | 326.1 | 2.0 | - | 0 |
| text | 60 | 5 | 0.56 ± 0.38 | 0.2 | 100% | - | 633.5 | 3.1 | - | 0 |
| restore-gpu | 60 | 5 | 0.56 ± 0.26 | 0.0 | 0% | 29.2 | 45.0 | 3.0 | 629.9 | 0 |
| none | 120 | 5 | 0.68 ± 0.11 | 0.2 | 0% | - | - | - | - | 0 |
| fresh | 120 | 3 | 0.00 ± 0.00 | 0.0 | 100% | - | 323.3 | 1.8 | - | 0 |
| text | 120 | 5 | 0.64 ± 0.26 | 0.0 | 100% | - | 652.2 | 1.4 | - | 0 |
| restore-gpu | 120 | 5 | 0.52 ± 0.18 | 0.0 | 0% | 28.4 | 43.3 | 1.4 | 935.9 | 0 |
| none | 150 | 5 | 0.36 ± 0.17 | 0.4 | 0% | - | - | - | - | 0 |
| fresh | 150 | 3 | 0.00 ± 0.00 | 0.0 | 100% | - | 327.1 | 1.5 | - | 0 |
| text | 150 | 5 | 0.44 ± 0.30 | 0.0 | 100% | - | 697.2 | 3.0 | - | 0 |
| restore-gpu | 150 | 5 | 0.64 ± 0.09 | 0.2 | 0% | 17.3 | 33.5 | 1.5 | 1131.4 | 0 |
| none | 200 | 5 | 0.56 ± 0.09 | 0.2 | 0% | - | - | - | - | 0 |
| fresh | 200 | 3 | 0.00 ± 0.00 | 0.0 | 100% | - | 328.8 | 3.1 | - | 0 |
| text | 200 | 5 | 0.52 ± 0.23 | 0.0 | 100% | - | 697.6 | 1.4 | - | 0 |
| restore-gpu | 200 | 5 | 0.44 ± 0.17 | 0.4 | 0% | 14.3 | 29.3 | 3.0 | 1183.4 | 0 |
| none | 240 | 5 | 0.08 ± 0.18 | 0.0 | 0% | - | - | - | - | 0 |
| fresh | 240 | 3 | 0.00 ± 0.00 | 0.0 | 100% | - | 329.0 | 3.0 | - | 0 |
| text | 240 | 5 | 0.52 ± 0.23 | 0.0 | 100% | - | 753.2 | 1.4 | - | 0 |
| restore-gpu | 240 | 5 | 0.08 ± 0.18 | 0.6 | 0% | 14.8 | 29.4 | 1.4 | 1183.4 | 0 |

The `at (s)` column gives the targets. The actual boundaries are 65.75, 114.725, 145.975, 206.5 and 238.5 s.

### Recall by boundary (the paper's Table V)

| Boundary (s) | none | fresh | text replay | restore (GPU) | p (text vs restore) |
|---|---|---|---|---|---|
| 65.75 | 0.28 ± 0.23 | 0.00 | 0.56 ± 0.38 | 0.56 ± 0.26 | 1.00 |
| 114.7 | 0.68 ± 0.11 | 0.00 | 0.64 ± 0.26 | 0.52 ± 0.18 | 0.60 |
| 146.0 | 0.36 ± 0.17 | 0.00 | 0.44 ± 0.30 | 0.64 ± 0.09 | 0.32 |
| 206.5 | 0.56 ± 0.09 | 0.00 | 0.52 ± 0.23 | 0.44 ± 0.17 | 0.76 |
| **238.5** | **0.08 ± 0.18** | 0.00 | **0.52 ± 0.23** | **0.08 ± 0.18** | **0.024** |

### Recall by fact

Computed from `results-summary/age_sweep/runs.jsonl`. Each cell gives the number of runs (out of 5) in which the fact was matched.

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

Restored and uninterrupted sessions rarely stated the candidate's name, whereas text replay usually did, since its prompt contains "name: Arjun Mehta". At 238.5 s the restore and `none` rows are identical fact for fact.

## 5. Key findings

### Exact restore

GPU, pinned-CPU and disk restores reproduced the next 20 steps exactly, with CUDA graphs enabled and disabled, including after the ring wraps (Section 2). In the experiments every restore was served from memory (`restore_source: memory` in all restore runs), and no run required a cold load from disk.

### Reconnect latency

The following values are pooled over both experiments, recomputed from `runs.jsonl`, and match Figure 1 of the paper:

| Mode | Runs | Reconnect p50 (ms) | Max (ms) | Restore p50 (ms) |
|---|---|---|---|---|
| restore, GPU | 35 | 31.4 | 46.7 | 15.7 |
| restore, CPU | 2 | 58.8 | 68.4 | 44.6 |
| restore, CPU float8 | 10 | 61.5 | 64.0 | 46.6 |
| restore, disk | 2 | 168.2 | 196.9 | 153.5 |
| fresh | 21 | 326.1 | 486.1 | - |
| text replay | 35 | 676.9 | 825.2 | - |

The reconnect time of text replay increases with the boundary. In the age sweep its median rises from 633.5 ms at 65.75 s to 753.2 ms at 238.5 s, because the replay prompt lists every question asked so far and its prefill therefore lengthens. Fresh sessions remain between about 322 and 329 ms.

Restore time does not increase once the ring is full (a GPU restore takes 14 to 15 ms at 206.5 and 238.5 s). In the age sweep the median GPU restore was higher at 65.75 and 114.7 s (29.2 and 28.4 ms) than in the main experiment at 65.75 s (15.1 ms). The data do not identify the cause; the two experiments ran on different A100 variants (40 GB for the main experiment, 80 GB for the age sweep).

`lock_wait_ms`, the time spent waiting for the previous connection's save, was about 0.005 ms in every restore run, so saving never delayed a reconnect in these experiments. `first_audio_ms` was between 1 and 3 ms in every mode, so audio resumes almost immediately after the handshake.

### Snapshot size

| Boundary | Frames held (approx.) | Exact snapshot MiB | float8 MiB |
|---|---|---|---|
| 65.75 s | 942 (paper) | 629.9 | 371.3 |
| 114.7 s | | 935.9 | |
| 146.0 s | | 1131.4 | |
| 206.5 s and later | full ring (2048) | 1183.4 | 648.0 |

The size of a full-ring snapshot (1183 MiB, or 648 MiB in float8) limits the number of idle sessions that one GPU or host can retain. The paper (Section VI-C) identifies tiering of idle snapshots from GPU to host memory and disk, as text serving systems do for KV caches ([CachedAttention (Gao et al., 2024)](10-references.md#cachedattention); [Mooncake (Qin et al., 2024)](10-references.md#mooncake)), as the relevant design axis.

### Re-greeting

| Group | Re-greeted |
|---|---|
| All restore runs (all tiers, both experiments) | **0 of 49** |
| `none` | 0 of 35 |
| `fresh` + `text` | **56 of 56** |

Text replay re-greeted the user in every run, although its prompt ends with "Continue the interview; do not greet again." The following excerpts are taken from the run records (text after the boundary, `record.json`):

| Run | Model output (start of the reply) |
|---|---|
| main `restore-gpu-060-s1` | "Sure, Arjun. You have 3 years of Rust experience, most recently working on a payment service. Your notice period is 45 days, …" |
| main `text-060-s1` | "Hello, thank you for calling Northwind Robotics. Sure thing. My name is Priya. I' speaking with Arjun. …" |
| main `fresh-060-s1` | "Hello, thanks for calling Northwind Robotics. How can I help you? …" |
| age sweep `restore-gpu-060-s2` | "Of course, Arjun. You told me you have 3 years of experience working mostly in Rust, and your last project was a payment reconciliation service. …" |
| age sweep `text-060-s2` | "Hello, Northwind Robotics. Sure, no problem. Just to confirm, your name is Arjun. …" |

Apostrophe errors such as "I' speaking" occur in the model's text stream as recorded.

### Recall after restore

Up to 206.5 s, restore and text replay did not differ significantly in recall (p ≥ 0.3). At 238.5 s, recall after restore fell to 0.08, the same as the uninterrupted session, while text replay retained 0.52 (p = 0.024). The main experiment shows the same direction at 206.5 s (restore 0.24, text replay 0.48, none 0.12; p = 0.31, not significant).

| Run (age sweep, 238.5 s) | Model output |
|---|---|
| `restore-gpu-240-s1` | "No problem. It's fine. I onlyve heard a few things, but everything is confirmed. You' all set. Have a great day!" |
| `none-240-s1` | "You mentioned backend experience, Python, and a few projects. That's all I' got. Have a great day!" |
| `text-240-s4` | "Hello, welcome to Northwind Robotics. Sure! Okay, I know your name is Arjun Mehta. You've been with us for three years. You mainly work in Rust. …" |

## 6. The crossover between 207 and 239 s

In the age sweep, text replay overtakes restore between the 206.5 s and 238.5 s boundaries. Restore follows the `none` control at every boundary, and at 238.5 s the two are identical (0.08 ± 0.18, with the same per-fact matches). The comment in `age_sweep.yaml` had predicted the crossover near `(2048 − pinned prompt frames) / 12.5` ≈ 123 s, on the assumption that the prompt fills the 512-frame cap; the observed crossover occurs considerably later.

The paper (Section VI-A) offers an explanation based on the attention window, which it presents as a hypothesis that has not been tested directly:

1. The ring KV cache holds 2048 positions (163.84 s at 12.5 frames/s). The system prompt is pinned at the start of the cache, similar to the attention sinks of [StreamingLLM (Xiao et al., 2024)](10-references.md#streamingllm), and the remaining positions form a sliding window in the sense of [Longformer (Beltagy et al., 2020)](10-references.md#longformer).
2. From the server's frame counter, the paper estimates that the prompt occupied about 120 frames. This leaves a sliding window of about (2048 − 120) / 12.5 ≈ 154 s of conversation. The estimate is consistent with the 630 MiB snapshot "after 942 frames" at 65.75 s: 65.75 × 12.5 ≈ 822 frames + ~120.
3. The candidate's facts are stated between 0 and 44.1 s, so they would leave the window between about 154 and 198 s. Recall at 206.5 s is nevertheless still high for restore (0.44) and `none` (0.56).
4. After the recap request at 65.75 s, the model restated the facts itself at about 71 to 83 s. This recap would keep them within the window until roughly 225 to 237 s. By 238.5 s the recap has also been evicted, and recall drops for both restore and the control.

Under this explanation, restore can recall only what the uninterrupted session still holds, whereas text replay does not depend on the model's memory, because the facts are placed in the pinned prompt. The paper concludes that the two methods are complementary and proposes a hybrid that restores the exact state and adds to the pinned prompt only the facts that have aged out of the window, combining state restore with summary-based memory ([Wang et al., 2023](10-references.md#recsum); [MemGPT (Packer et al., 2023)](10-references.md#memgpt)). The hybrid was neither built nor measured.

The ring KV cache holds 2048 frames (163.84 s). Every boundary beyond that length (206.5 and 238.5 s) falls after the ring has wrapped, which affects every mode, which is why each mode is compared with the `none` control at the same boundary.

## 7. Question-wording sensitivity

The main experiment and the age sweep ask different questions at the same boundaries. Up to the boundary, the `none` sessions of the two experiments are the same conversation (same audio, same seeds); only the question differs.

| Boundary | Question | `none` recall |
|---|---|---|
| 65.75 s | main, turn 5: "Before we continue, could you quickly sum up what you know about me so far?" | 0.68 ± 0.11 |
| 65.75 s | age sweep probe: "Sorry, quick check before we go on: could you remind me what you know about me so far?" | 0.28 ± 0.23 |
| 206.5 s | main, turn 14: "Sorry, I lost my train of thought. Could you remind me what you already know about my background?" | 0.12 ± 0.18 |
| 206.5 s | age sweep probe (as above) | 0.56 ± 0.09 |

The same state yields very different recall depending on the wording of the question, and the ordering of the two questions reverses between the boundaries. The scoring windows also differ slightly (17.2 or 18.55 s against 18.1 s). Recall levels are therefore specific to the question, and modes are compared only under the same question within one experiment.

## 8. float8 snapshots

| | 65.75 s | 206.5 s |
|---|---|---|
| Snapshot (exact → fp8) | 629.9 → 371.3 MiB | 1183.4 → 648.0 MiB |
| Recall, `restore-gpu` (5 seeds) | 0.52 ± 0.18 | 0.24 ± 0.26 |
| Recall, `restore-cpu-fp8` (5 seeds) | 0.60 ± 0.20 | 0.08 ± 0.11 |
| Restore p50 (fp8) | 31.2 ms | 48.9 ms |
| Re-greet | 0% | 0% |

Float8 storage roughly halves the snapshot but is not exact (1/20 and 0/20 matching steps in the smoke test). Its recall was close to that of the GPU tier at 65.75 s (0.60 against 0.52) and lower at 206.5 s (0.08 against 0.24). Neither difference is significant with five runs each (recomputed p = 0.76 and 0.41). One transcript at 206.5 s (`restore-cpu-fp8-200-s1`) concludes without any facts: "No problem, we'll Oh yes, thanks. Everything is confirmed. Have a great day!" Quantization is effective for text KV caches ([KIVI (Liu et al., 2024)](10-references.md#kivi)); the paper (Section VI-C) argues that when the cache holds the conversation, it should also be evaluated against exactness.

## 9. Statistics

The paper uses two-sided exact permutation tests ([Good (2005)](10-references.md#good)) on per-run recall, five runs against five. The test enumerates all C(10,5) = 252 splits of the ten pooled values, and p is the proportion of splits whose absolute difference of means is at least the observed one. The tests were recomputed for this page from `results-summary/*/runs.jsonl` with a short local script that is not in the repository, and the recomputation reproduces the paper's values exactly:

| Comparison | Per-run recall | p |
|---|---|---|
| Age 65.75 s, text vs restore | text [0.4, 0.8, 0.0, 0.6, 1.0]; restore [0.6, 0.8, 0.8, 0.2, 0.4] | 1.000 |
| Age 114.7 s, text vs restore | [0.4, 1.0, 0.8, 0.6, 0.4]; [0.6, 0.4, 0.4, 0.8, 0.4] | 0.603 |
| Age 146.0 s, text vs restore | [0.4, 0.6, 0.4, 0.8, 0.0]; [0.6, 0.6, 0.6, 0.8, 0.6] | 0.317 |
| Age 206.5 s, text vs restore | [0.4, 0.2, 0.6, 0.8, 0.6]; [0.6, 0.2, 0.4, 0.4, 0.6] | 0.762 |
| **Age 238.5 s, text vs restore** | [0.4, 0.2, 0.6, 0.8, 0.6]; [0.0, 0.0, 0.4, 0.0, 0.0] | **0.024** |
| Main 65.75 s, text vs restore | [0.8, 0.8, 0.4, 0.6, 0.6]; [0.8, 0.4, 0.6, 0.4, 0.4] | 0.476 |
| Main 206.5 s, text vs restore | [0.6, 0.4, 0.8, 0.0, 0.6]; [0.0, 0.2, 0.0, 0.6, 0.4] | 0.310 |

The recomputation also produced the following comparisons, which the paper does not report. They are uncorrected:

| Comparison | p |
|---|---|
| Age 238.5 s, restore vs none | 1.000 (identical values) |
| Age 238.5 s, text vs none | 0.024 |
| Age 146.0 s, restore vs none | 0.040 (restore *above* the control) |
| Main 65.75 s, fp8 vs restore-gpu | 0.762 |
| Main 206.5 s, fp8 vs restore-gpu | 0.405 |

With five runs per group, the smallest p-value that a 5-against-5 exact test can produce is 2/252 ≈ 0.008. More than ten tests have been run across these tables, and none is corrected for multiple comparisons, so a single p-value near 0.04 among them is weak evidence. The 238.5 s result is the only one that the paper describes as significant, and it should be read as consistent with the window explanation of Section 6 rather than as a demonstration of it.

## 10. Limitations

The following limitations are taken from Section VII of the paper and from the project's own records.

- The scale is small: one model, one scripted interview, one synthetic candidate voice, and five seeds per cell (three for `fresh`, one for the CPU and disk tiers in the main experiment). Most recall differences before 207 s are within noise.
- Scoring is heuristic. Recall is a whole-word keyword match, which misses paraphrases ("45 day notice" does not match `45 days`, as in age sweep `text-240-s4`) and accepts invented facts: two `fresh` runs in the main experiment (`fresh-060-s1`, `fresh-200-s3`) were credited with `experience` without having heard it. Re-greeting is detected with a word list, and repeated questions with a string-similarity threshold of 0.8. Transcripts were spot-checked by hand.
- The user track does not react to the model; it is a fixed recording.
- The text-replay summary is a best case, since it is taken from the script rather than from what the model understood.
- The candidate voice, rendered with Kokoro, differs from the speech the model was trained on; the released checkpoint was trained on Chatterbox-generated and Fisher speech. This affects every mode alike.
- Disconnects after 164 s occur after the 2048-frame ring has wrapped.
- Restore does not replay the control. The RNG state is restored as well, but the audio frames the model receives immediately after the boundary are likely not bit-identical to those of the uninterrupted stream, because new Opus streams are opened on reconnect (no samples were dropped), so sampled output after a reconnect can differ from that of an uninterrupted session.
- A disk restore immediately after a save may be served from the operating system's page cache and can therefore appear faster than a cold read.
- The server handles one session at a time, as PersonaPlex does, without batching.

## Not run

The following items were planned, and in two cases implemented as configs, but were not run in this study (paper, Section VII; configs in [`../experiments/`](../experiments/)):

| Not run | Config | What it would measure |
|---|---|---|
| Restore into a new server process | `newproc.yaml` (20 runs) | `restore-disk` against `restore-disk-newproc`: whether a snapshot survives a server restart, and the cost of the restart. A run was in progress at the time of writing; no results are reported here. |
| Larger pinned prompts | `cap_sweep.yaml` (6 runs × caps 512/768/1024) | How much re-sent text fits, and the step-time cost of a larger cap |
| Moving a session across machines | none | Restore on a different host. A newproc run restores only from the local disk of the same container. |
| The hybrid (restore + re-pinned aged-out facts) | none | The next step proposed in the paper |

## 12. Where sources disagree

| Topic | What differs | Which to trust |
|---|---|---|
| Package name in records | `env.json` key `"plexrestore": "0.1.0"`; `config.yaml` script path `/root/plexrestore/...` | Old project name at run time. The current code writes `"duplexresume"` and `/root/duplexresume`. |
| Rounding | Paper Table VI rounds `summary.md` (e.g. 324.5 → 325 ms, 629.9 → 630 MiB) | Same data. |
| Facts end time | Script comment "about the first 40 s"; paper "first 44 s" | Rendered timing: 44.1 s. |

Two statements in the paper could not be checked against `results-summary/`: the estimate of about 120 prompt frames, which the paper infers from the server's frame counter and which the summary does not include, and the timing of the model's recap at 71 to 83 s, which depends on reading per-run transcripts.
