# 06. Results

This page reports all results of the project: the smoke test (exactness, step time, snapshot size) and the seven experiments, 333 runs in total. The main experiment (50 runs) covers the storage tiers at an early and a late boundary. The age sweep (165 runs, ten seeds per boundary) measures recall as a function of the disconnect boundary, the hybrid experiment (30 runs) evaluates restore combined with a re-pinned fact summary, and the recap ablation (30 runs) tests why restore loses the facts when it does. The new-process and cross-machine experiments (20 runs each) restore disk snapshots in a replaced server process and on another machine, and the cap sweep (18 runs) varies the cap on the pinned prompt. For each result the page states what the measurement supports and where its interpretation is limited.

Restoring PersonaPlex's saved streaming state was exact on the GPU, pinned-CPU and disk tiers, and a disk snapshot restored in a new process or on another machine continued the session token for token. Restore reconnected in a median of 31 ms, compared with 677 ms for text replay, and no restored session re-greeted the user (0 of 154 runs), against 21 of 21 fresh sessions and 76 of 79 text-replay sessions. With ten seeds per boundary, recall of the five facts did not differ significantly between restore and text replay up to the 206.5 s boundary. At 238.5 s, recall after restore fell to 0.08, close to the uninterrupted session (0.10), while text replay retained 0.56 (p = 0.001, Holm-corrected p = 0.007). In a five-seed ablation, removing the model's own recap from the script made recall after restore fall already at 206.4 s (and, unpredicted, also at 145.9 s), and the hybrid's recall did not differ significantly from text replay after the ring had wrapped, without any re-greeting. All 333 runs completed with 0 errors.

The numbers on this page are taken only from [`../results-summary/`](../results-summary/) and the paper ([`../paper/duplexresume.pdf`](../paper/duplexresume.pdf), source [`../paper/duplexresume.tex`](../paper/duplexresume.tex)); where the two differ, the page says so. The computation of each metric is described in [05-experiments.md](05-experiments.md#9-metrics-exactly-as-computed).

**Contents**

1. [Setup at a glance](#1-setup-at-a-glance)
2. [Smoke test: exactness, step time, snapshot size](#2-smoke-test-exactness-step-time-snapshot-size)
3. [Main experiment (50 runs)](#3-main-experiment-50-runs)
4. [Age sweep (165 runs, ten seeds per boundary)](#4-age-sweep-165-runs-ten-seeds-per-boundary)
5. [Key findings](#5-key-findings)
6. [The crossover between 207 and 239 s](#6-the-crossover-between-207-and-239-s)
7. [Sensitivity to the recall protocol](#7-sensitivity-to-the-recall-protocol)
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
| GPU | `NVIDIA A100-SXM4-40GB`: smoke test, main, hybrid, new process, cross-machine, cap sweep. `NVIDIA A100-SXM4-80GB`: age sweep (all three files), recap ablation | paper, Section IV-E; `env.json` (see Section 12 for one exception) |
| Settings | `max_pinned_frames` 512 (the cap sweep also 768 and 1024), `gap_s` 5, `pace` 1.0 | `config.yaml` |
| Runs | main 50; age sweep 165 (90 + 45 + 30); hybrid 30; recap ablation 30; new process 20; cross-machine 20; cap sweep 18 (3 × 6). Total 333, 0 errors | `runs.jsonl`, `summary.md`; paper, Table II |
| Run dates (`env.json` `created`, UTC) | smoke 2026-11-30 14:49 and 15:15; main 15:29; age sweep 17:00; age sweep late and new process 22:45; cap sweep 2026-12-01 00:39; age sweep early 00:42; recap ablation 00:43; hybrid 01:03; cross-machine 01:12 | `env.json` |
| Compute | 21.0 GPU-hours of server-log time, including 1.4 hours of the second machine in the cross-machine experiment and excluding the smoke test and pilots | paper, Section IV-E |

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

The exact tiers reproduced all 20 steps with and without CUDA graphs after 50 frames. After the 2048-position ring KV cache wraps (2100 frames > 2048), only the CPU tiers were tested: the pinned-CPU tier was again exact; the GPU and disk tiers were not tested after the wrap. Float8 storage was not exact: 1 of 20 steps matched, and 0 of 20 after the wrap. Without CUDA graphs a step takes about 4× the 80 ms frame budget, so real-time operation requires them. The snapshot grows with the conversation until the ring is full, because before the wrap only the filled positions are saved: 218 MiB after 50 frames and 1183 MiB once the ring is full (see [04-snapshot-and-restore.md](04-snapshot-and-restore.md)).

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

Two notes apply to this table. First, `restore-cpu` and `restore-disk` ran one seed (seed 1), so their values of 0.80 and 0.00 are single runs rather than means. They restore the same bit-identical state as `restore-gpu`, and seed 1 of `restore-gpu` also scored 0.80 at 65.75 s and 0.00 at 206.5 s. Second, Table IX of the paper is this table rounded to whole milliseconds and MiB (for example, fresh 324.5 → "325").

## 4. Age sweep (165 runs, ten seeds per boundary)

Each run asks the same recall question immediately after the boundary ("Sorry, quick check before we go on: could you remind me what you know about me so far?") and scores only the following 18.1 s (6.1 s of question and a 12 s reply window). Seeds 1 to 5 are in `age_sweep.yaml`, and seeds 6 to 10 in `age_sweep_early.yaml` (65.75, 114.7 and 146.0 s) and `age_sweep_late.yaml` (206.5 and 238.5 s), which leave out `fresh` ([05-experiments.md](05-experiments.md#run-age_sweepyaml-age_sweep_earlyyaml-and-age_sweep_lateyaml)). All three ran on 80 GB A100 cards. The tables below reproduce the summary files without their final `$ per 1k reconnects` column; the `at (s)` column gives the targets, and the actual boundaries are 65.75, 114.725, 145.975, 206.5 and 238.5 s.

### Seeds 1 to 5

Source: [`../results-summary/age_sweep/summary.md`](../results-summary/age_sweep/summary.md).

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

### Seeds 6 to 10

Source: [`../results-summary/age_sweep_early/summary.md`](../results-summary/age_sweep_early/summary.md) and [`../results-summary/age_sweep_late/summary.md`](../results-summary/age_sweep_late/summary.md).

| mode | at (s) | n | recall (mean ± sd) | repeats | re-greet | restore ms p50 | reconnect ms p50 | first audio ms p50 | snapshot MiB | errors |
|---|---|---|---|---|---|---|---|---|---|---|
| none | 60 | 5 | 0.48 ± 0.18 | 0.0 | 0% | - | - | - | - | 0 |
| text | 60 | 5 | 0.72 ± 0.23 | 0.0 | 100% | - | 599.5 | 3.1 | - | 0 |
| restore-gpu | 60 | 5 | 0.40 ± 0.00 | 0.0 | 0% | 21.5 | 36.5 | 1.5 | 629.9 | 0 |
| none | 120 | 5 | 0.60 ± 0.14 | 0.2 | 0% | - | - | - | - | 0 |
| text | 120 | 5 | 0.76 ± 0.22 | 0.0 | 80% | - | 700.3 | 1.3 | - | 0 |
| restore-gpu | 120 | 5 | 0.36 ± 0.17 | 0.0 | 0% | 15.2 | 29.1 | 3.1 | 935.9 | 0 |
| none | 150 | 5 | 0.52 ± 0.18 | 0.2 | 0% | - | - | - | - | 0 |
| text | 150 | 5 | 0.52 ± 0.50 | 0.2 | 80% | - | 741.2 | 3.0 | - | 0 |
| restore-gpu | 150 | 5 | 0.44 ± 0.09 | 0.0 | 0% | 16.3 | 30.4 | 3.1 | 1131.4 | 0 |
| none | 200 | 5 | 0.40 ± 0.00 | 0.2 | 0% | - | - | - | - | 0 |
| text | 200 | 5 | 0.64 ± 0.22 | 0.0 | 80% | - | 754.7 | 1.3 | - | 0 |
| restore-gpu | 200 | 5 | 0.44 ± 0.09 | 0.6 | 0% | 14.1 | 28.3 | 3.1 | 1183.4 | 0 |
| none | 240 | 5 | 0.12 ± 0.18 | 0.4 | 0% | - | - | - | - | 0 |
| text | 240 | 5 | 0.60 ± 0.42 | 0.2 | 100% | - | 799.8 | 3.0 | - | 0 |
| restore-gpu | 240 | 5 | 0.08 ± 0.18 | 0.2 | 0% | 14.0 | 27.9 | 3.1 | 1183.4 | 0 |

The three text-replay sessions without a re-greeting (80% cells) are all seed 10, at 114.7, 146.0 and 206.5 s.

### Recall by boundary, ten seeds (the paper's Table V)

Mean recall ± s.d. over ten runs per cell (three for `fresh`, seeds 1 to 3). The hybrid column is from the hybrid experiment (Section 5). p: text replay against restore, two-sided exact permutation test, uncorrected, with the Holm-corrected value over the five boundaries in parentheses.

| Boundary (s) | none | fresh | text replay | restore (GPU) | hybrid (GPU) | p (Holm) |
|---|---|---|---|---|---|---|
| 65.75 | 0.38 ± 0.22 | 0.00 | 0.64 ± 0.31 | 0.48 ± 0.19 | 0.40 ± 0.19 | 0.24 (0.49) |
| 114.7 | 0.64 ± 0.13 | 0.00 | 0.70 ± 0.24 | 0.44 ± 0.18 | - | 0.025 (0.10) |
| 146.0 | 0.44 ± 0.18 | 0.00 | 0.48 ± 0.39 | 0.54 ± 0.13 | - | 0.76 (0.76) |
| 206.5 | 0.48 ± 0.10 | 0.00 | 0.58 ± 0.22 | 0.44 ± 0.13 | **0.74 ± 0.23** | 0.16 (0.48) |
| **238.5** | 0.10 ± 0.17 | 0.00 | **0.56 ± 0.32** | 0.08 ± 0.17 | **0.58 ± 0.24** | **0.001 (0.007)** |

Each ten-seed mean is the average of the two five-seed cells above (for example, text replay at 238.5 s: (0.52 + 0.60) / 2 = 0.56). At 65.75 s the ring has not wrapped and the hybrid reduces to a plain restore.

### Recall by fact

Computed from the `runs.jsonl` files of the three age-sweep folders and the hybrid folder. Each cell gives the number of runs (out of 10) in which the fact was matched.

| Boundary | Mode | name | experience | main language | last project | notice period |
|---|---|---|---|---|---|---|
| 65.75 | none | 1 | 4 | 6 | 1 | 7 |
| 65.75 | text | 8 | 8 | 7 | 7 | 2 |
| 65.75 | restore-gpu | 1 | 7 | 9 | 5 | 2 |
| 65.75 | hybrid-gpu | 1 | 5 | 10 | 2 | 2 |
| 206.5 | none | 0 | 10 | 9 | 5 | 0 |
| 206.5 | text | 8 | 8 | 8 | 4 | 1 |
| 206.5 | restore-gpu | 0 | 9 | 9 | 4 | 0 |
| 206.5 | hybrid-gpu | 3 | 10 | 10 | 8 | 6 |
| 238.5 | none | 1 | 2 | 2 | 0 | 0 |
| 238.5 | text | 7 | 8 | 7 | 4 | 2 |
| 238.5 | restore-gpu | 0 | 2 | 2 | 0 | 0 |
| 238.5 | hybrid-gpu | 3 | 6 | 10 | 8 | 2 |

Restored and uninterrupted sessions rarely stated the candidate's name, whereas text replay usually did, since its prompt contains "name: Arjun Mehta". At 238.5 s the restore and `none` rows differ only in one run: seed 6 of `none` named one fact that its restore counterpart did not. After the splice, the hybrid named the last project and the notice period far more often than restore did at the same boundaries.

## 5. Key findings

### Exact restore

GPU, pinned-CPU and disk restores reproduced the next 20 steps exactly, with CUDA graphs enabled and disabled; after the ring wraps, the pinned-CPU tier was tested and was exact (Section 2). In the main experiment, the age sweep, the hybrid experiment, the recap ablation and the same-process control of the new-process and cross-machine experiments, every restore was served from memory (`restore_source: memory`). The `restore-disk-newproc` and `restore-disk-remote` runs were all cold loads from disk (`disk-cold`), and they too continued the session exactly (below).

### Restore in a new process and on another machine

Sources: [`../results-summary/newproc/summary.md`](../results-summary/newproc/summary.md) and [`../results-summary/remote/summary.md`](../results-summary/remote/summary.md), reproduced without the cost column; paper, Section V-B. Both experiments ran seeds 1 to 5 at the 65.75 and 206.5 s boundaries on 40 GB A100 cards, and compare each run with a `restore-disk` run of the same seed in the same process.

| mode | at (s) | n | recall (mean ± sd) | repeats | re-greet | restore ms p50 | reconnect ms p50 | first audio ms p50 | snapshot MiB | errors |
|---|---|---|---|---|---|---|---|---|---|---|
| restore-disk | 60 | 5 | 0.60 ± 0.14 | 0.0 | 0% | 221.1 | 235.0 | 1.3 | 629.9 | 0 |
| restore-disk-newproc | 60 | 5 | 0.60 ± 0.14 | 0.0 | 0% | 241.6 | 257.4 | 2.2 | 629.9 | 0 |
| restore-disk | 200 | 5 | 0.20 ± 0.28 | 0.4 | 0% | 390.2 | 404.1 | 3.6 | 1183.4 | 0 |
| restore-disk-newproc | 200 | 5 | 0.20 ± 0.28 | 0.4 | 0% | 410.5 | 425.9 | 1.6 | 1183.4 | 0 |
| restore-disk (cross-machine experiment) | 60 | 5 | 0.60 ± 0.14 | 0.0 | 0% | 286.2 | 303.6 | 4.0 | 629.9 | 0 |
| restore-disk-remote | 60 | 5 | 0.60 ± 0.14 | 0.0 | 0% | 9022.9 | 10407.3 | 1.2 | 629.9 | 0 |
| restore-disk (cross-machine experiment) | 200 | 5 | 0.28 ± 0.27 | 0.6 | 0% | 494.9 | 583.7 | 3.8 | 1183.4 | 0 |
| restore-disk-remote | 200 | 5 | 0.28 ± 0.27 | 0.6 | 0% | 5008.6 | 6399.4 | 8.2 | 1183.4 | 0 |

- **Exactness.** In all ten seed pairs of each experiment, the model's text after the reconnect was identical token for token to that of the same-process disk restore (2232 and 2264 tokens in total, paper, Section V-B), and so were the scores, as the identical recall cells show.
- **New process.** The server was stopped after the save and a new process was started during the gap; the restart took a median of 24 s (`restart_ms`). Once the new process was running, a reconnect cost about 20 ms more than in the same process (257 against 235 ms, and 426 against 404 ms).
- **Other machine.** A standby server on a second GPU machine restored the snapshot from the Modal Volume. Making the snapshot visible on that machine (`relocate_ms`: a Volume commit, a reload on the standby and its acknowledgement) took a median of 7.2 and 12.0 s before the reconnect, and the reconnect, which includes the cold load (9.0 and 5.0 s, `restore_ms`), took 10.4 and 6.4 s. Per run, `relocate_ms` plus `reconnect_ms` had medians of 17.4 and 19.3 s (range 9.0 to 27.8 s), so the session was interrupted for about 18 s from disconnect to handshake (the relocation ran inside the 5 s gap). The smaller snapshot loaded more slowly, so snapshot size does not explain the load time; the cause was not identified. The reconnect also passed through a TLS tunnel. Moving a session through network storage therefore preserved it exactly but is too slow for a seamless reconnect; direct transfer between machines is left to future work (paper, Section VI-C).

In the cross-machine experiment the same-process `restore-disk` control also saved to and read from the Volume, which likely explains why its reconnect times (304 and 584 ms) are higher than those of the new-process experiment, which used container-local disk; the paper does not report these control times. No run re-greeted in either experiment.

### Hybrid restore

Source: [`../results-summary/hybrid/summary.md`](../results-summary/hybrid/summary.md), without the cost column; paper, Section V-G. Seeds 1 to 10 on 40 GB A100 cards, with the age-sweep probe; the controls are the age-sweep cells of Section 4.

| mode | at (s) | n | recall (mean ± sd) | repeats | re-greet | restore ms p50 | reconnect ms p50 | first audio ms p50 | snapshot MiB | errors |
|---|---|---|---|---|---|---|---|---|---|---|
| hybrid-gpu | 60 | 10 | 0.40 ± 0.19 | 0.0 | 0% | 17.8 | 35.5 | 1.4 | 629.9 | 0 |
| hybrid-gpu | 200 | 10 | 0.74 ± 0.23 | 0.1 | 0% | 30.1 | 537.6 | 1.6 | 1183.4 | 0 |
| hybrid-gpu | 240 | 10 | 0.58 ± 0.24 | 0.0 | 0% | 30.1 | 517.9 | 2.2 | 1183.4 | 0 |

- **Recall.** The hybrid recalled more than restore at 206.5 s (0.74 against 0.44, p = 0.005) and at 238.5 s (0.58 against 0.08, p = 0.0004), and did not differ significantly from text replay (0.58, p = 0.19; 0.56, p = 1.0).
- **Dialogue.** None of its 30 sessions greeted the user again.
- **Before the wrap.** At 65.75 s the splice did not apply (`hybrid_applied: false` in all ten runs), and recall (0.40) and reconnect time (36 ms) matched plain restore (0.48; recomputed p = 0.49).
- **Cost.** After the wrap, a reconnect took a median of 538 and 518 ms, of which the prefill of the new prompt and the splice (`hybrid_ms`) took 480 and 468 ms. The `restore_ms` column (30.1 ms) is the sum of the two restores. The pinned prefix grew from 121 to 158 frames in every wrapped run, so the splice discarded the oldest 37 frames (3.0 s) of context (`ring_dropped`).

The summary pinned by the hybrid contains all five facts at every boundary, because every boundary lies after the facts are stated, and it is taken from the script, so it represents the same best case as text replay.

### Reconnect latency

The following values are pooled over the main experiment and seeds 1 to 5 of the age sweep, recomputed from `runs.jsonl`, and match Figure 2 of the paper:

| Mode | Runs | Reconnect p50 (ms) | Max (ms) | Restore p50 (ms) |
|---|---|---|---|---|
| restore, GPU | 35 | 31.4 | 46.7 | 15.7 |
| restore, CPU | 2 | 58.8 | 68.4 | 44.6 |
| restore, CPU float8 | 10 | 61.5 | 64.0 | 46.6 |
| restore, disk | 2 | 168.2 | 196.9 | 153.5 |
| fresh | 21 | 326.1 | 486.1 | - |
| text replay | 35 | 676.9 | 825.2 | - |

The paper rounds these medians to 31, 59, 61, 168, 326 and 677 ms. Restores in a new process, on another machine and through the hybrid are reported above.

This pooled subset leaves out seeds 6 to 10 of the age sweep, the recap ablation and the other experiments. Over all runs:

| Mode | Runs | Reconnect p50 (ms) | Range or max (ms) |
|---|---|---|---|
| restore, GPU | 70 | 31.2 | max 503 (`recap_ablation` `restore-gpu-200-s5`, whose restore took 484 ms); 69 of 70 under 75 |
| restore, disk, same process (main, newproc, remote) | 22 | 331 | 139 to 605 |
| text replay | 79 | 707 | |

The 168 ms disk bar of Figure 2 therefore rests on two runs; the 22 same-process disk reconnects have a median of 331 ms.

The reconnect time of text replay increases with the boundary. Over the ten age-sweep seeds its median rises from 609 ms at 65.75 s to 774 ms at 238.5 s, because the replay prompt lists every question asked so far and its prefill therefore lengthens. In the recap ablation it reached 1472 and 1282 ms at 145.9 and 206.4 s; the records do not include the length of the replay prompt, so the cause is not established there. Fresh sessions remain between about 322 and 329 ms.

Restore time does not increase once the ring is full (a GPU restore takes 14 to 15 ms at 206.5 and 238.5 s in the age sweep). The median GPU restore was higher at 65.75 and 114.7 s in seeds 1 to 5 of the age sweep (29.2 and 28.4 ms) than in seeds 6 to 10 (21.5 and 15.2 ms) and in the main experiment at 65.75 s (15.1 ms). The data do not identify the cause.

`lock_wait_ms`, the time spent waiting for the previous connection's save, was below 0.03 ms in all 154 restore runs, so saving never delayed a reconnect. The cell medians of `first_audio_ms` were between 1 and 9 ms, so audio resumes almost immediately after the handshake.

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
| All restore runs (all tiers, new process, other machine, hybrid; all experiments) | **0 of 154** |
| `none` | 0 of 79 |
| `fresh` | 21 of 21 |
| `text` | **76 of 79** |

The three text-replay exceptions are all seed 10, at 114.7, 146.0 and 206.5 s. Text replay re-greeted the user in the other 76 runs, although its prompt ends with "Continue the interview; do not greet again." The following excerpts are taken from the run records (text after the boundary, `record.json`):

| Run | Model output (start of the reply) |
|---|---|
| main `restore-gpu-060-s1` | "Sure, Arjun. You have 3 years of Rust experience, most recently working on a payment service. Your notice period is 45 days, …" |
| main `text-060-s1` | "Hello, thank you for calling Northwind Robotics. Sure thing. My name is Priya. I' speaking with Arjun. …" |
| main `fresh-060-s1` | "Hello, thanks for calling Northwind Robotics. How can I help you? …" |
| age sweep `restore-gpu-060-s2` | "Of course, Arjun. You told me you have 3 years of experience working mostly in Rust, and your last project was a payment reconciliation service. …" |
| age sweep `text-060-s2` | "Hello, Northwind Robotics. Sure, no problem. Just to confirm, your name is Arjun. …" |

Apostrophe errors such as "I' speaking" occur in the model's text stream as recorded.

### Recall after restore

With ten seeds per boundary, restore and text replay did not differ significantly in recall up to 206.5 s after Holm correction (Holm-corrected p > 0.05; the smallest is 0.099 at 114.7 s). At 114.7 s restore recalled less than both text replay and the control (uncorrected p = 0.025 and 0.024); neither difference survives correction, and it cannot be distinguished from noise. At 238.5 s, recall after restore fell to 0.08, close to the uninterrupted session (0.10), while text replay retained 0.56 (p = 0.001, Holm-corrected p = 0.007). The main experiment shows the same direction at 206.5 s (restore 0.24, text replay 0.48, none 0.12; p = 0.31, not significant).

| Run (age sweep, 238.5 s) | Model output |
|---|---|
| `restore-gpu-240-s1` | "No problem. It's fine. I onlyve heard a few things, but everything is confirmed. You' all set. Have a great day!" |
| `none-240-s1` | "You mentioned backend experience, Python, and a few projects. That's all I' got. Have a great day!" |
| `text-240-s4` | "Hello, welcome to Northwind Robotics. Sure! Okay, I know your name is Arjun Mehta. You've been with us for three years. You mainly work in Rust. …" |

### Cap sweep

Sources: [`../results-summary/cap_sweep-512/summary.md`](../results-summary/cap_sweep-512/summary.md), [`cap_sweep-768`](../results-summary/cap_sweep-768/summary.md) and [`cap_sweep-1024`](../results-summary/cap_sweep-1024/summary.md); paper, Section V-J. `none` and `text` at 206.5 s, seeds 1 to 3, with the server started at each cap.

| Cap (frames) | `none` recall | `text` recall | `text` re-greet | `text` reconnect ms p50 |
|---|---|---|---|---|
| 512 | 0.20 ± 0.20 | 0.60 ± 0.20 | 100% | 720.1 |
| 768 | 0.20 ± 0.20 | 0.60 ± 0.20 | 100% | 727.2 |
| 1024 | 0.20 ± 0.20 | 0.60 ± 0.20 | 100% | 706.7 |

In all 18 runs the text and scores were identical across the three caps (paper, Section V-J). The text-replay prompt of this script therefore fits within 512 frames, and the cap does not affect the results. Because the replay prompt never reached the smallest cap, the sweep could not test longer prompts. Recall in this sweep uses the main experiment's window (the script's own question at turn 14), so it is not comparable with the age sweep.

## 6. The crossover between 207 and 239 s

In the age sweep, text replay overtakes restore between the 206.5 s and 238.5 s boundaries. Restore follows the `none` control at the late boundaries, and at 238.5 s the two are nearly identical (0.08 and 0.10, with the same per-fact matches in nine of ten seeds). The comment in `age_sweep.yaml` had predicted the crossover near `(2048 − pinned prompt frames) / 12.5` ≈ 123 s, on the assumption that the prompt fills the 512-frame cap; the observed crossover occurs considerably later.

The paper (Section VI-A) explains the crossover with the attention window, and the recap ablation tests that explanation:

1. The ring KV cache holds 2048 positions (163.84 s at 12.5 frames/s). The system prompt is pinned at the start of the cache, similar to the attention sinks of [StreamingLLM (Xiao et al., 2024)](10-references.md#streamingllm), and the remaining positions form a sliding window in the sense of [Longformer (Beltagy et al., 2020)](10-references.md#longformer).
2. The prompt occupied 121 frames, as the cache itself reports (`pinned_frames_before` in every run of [`../results-summary/hybrid/runs.jsonl`](../results-summary/hybrid/runs.jsonl)). This leaves a sliding window of (2048 − 121) / 12.5 ≈ 154 s of conversation, and the ring first wraps about 154 s into the conversation. The value is consistent with the 630 MiB snapshot "after 942 frames" at 65.75 s: 65.75 × 12.5 ≈ 822 frames + 121 ≈ 943.
3. The candidate's facts are stated between 0 and 44.1 s, so they leave the window between about 154 and 198 s. Recall at 206.5 s is nevertheless comparable to earlier boundaries for restore (0.44) and `none` (0.48).
4. After the recap request at 65.75 s, the model restates the facts itself at about 71 to 83 s. This recap keeps them within the window until roughly 225 to 237 s. By 238.5 s the recap has also been evicted, and recall drops for both restore and the control.

Restore can therefore recall only what the uninterrupted session still holds, whereas text replay does not depend on the model's memory, because the facts are placed in the pinned prompt. Every boundary after about 154 s (206.5 and 238.5 s) falls after the ring has wrapped, which affects every mode, which is why each mode is compared with the `none` control at the same boundary.

### Removing the model's recap

Source: [`../results-summary/recap_ablation/summary.md`](../results-summary/recap_ablation/summary.md); paper, Section V-F and Table VI. The ablated script replaces the candidate's recap request at 65.75 s with a question about the role ([05-experiments.md](05-experiments.md#the-recap-ablation-script)); the rest of the script, the probe and the settings are unchanged. Seeds 1 to 5, 80 GB A100 cards. "With recap" is seeds 1 to 5 of `age_sweep.yaml` at 145.975 and 206.5 s; "without" is the ablation at 145.875 and 206.4 s. p is the uncorrected two-sided exact permutation test.

| Mode | 145.9 s with recap | without | p | 206.4 s with recap | without | p |
|---|---|---|---|---|---|---|
| none | 0.36 ± 0.17 | 0.28 ± 0.11 | 0.68 | 0.56 ± 0.09 | **0.12 ± 0.18** | 0.016 |
| text replay | 0.44 ± 0.30 | 0.76 ± 0.17 | 0.11 | 0.52 ± 0.23 | 0.76 ± 0.22 | 0.20 |
| restore (GPU) | 0.64 ± 0.09 | **0.32 ± 0.11** | 0.008 | 0.44 ± 0.17 | **0.08 ± 0.11** | 0.024 |

Without the recap, recall at 206.4 s fell from 0.44 to 0.08 after restore and from 0.56 to 0.12 in the uninterrupted control, the level that the original script reaches only at 238.5 s. Text replay, which does not depend on the model's memory, did not fall. These drops at 206.4 s are consistent with the explanation above, that the recap sustains the recall restore retains at about 206 s (paper, Section VI-A). The config predicted before the run that recall at 145.9 s, where the facts themselves are still in the window, would not change. Recall after restore nevertheless fell there too (0.64 to 0.32, p = 0.008), while the control's did not change significantly (0.36 to 0.28). Each cell has five seeds and the p-values are uncorrected; after Holm correction over the six ablation comparisons only the 145.9 s drop stays below 0.05 (adjusted 0.048), while the 206.4 s drops do not (0.095 for restore, 0.079 for the control). The recap therefore matters for recall, but the ablation does not isolate eviction as the cause. Without the recap no restored or uninterrupted session re-greeted (0 of 10 each), and every text-replay session did (10 of 10).

### Combining restore and text replay

The two methods fail under complementary conditions: restore keeps the dialogue state but not facts that have left the window, and text replay keeps the facts but resets the dialogue. The hybrid combines them, as a combination of state restore with summary-based memory ([Wang et al., 2023](10-references.md#recsum); [MemGPT (Packer et al., 2023)](10-references.md#memgpt)) rather than a replacement of one by the other. Its recall after the wrap (0.74 and 0.58 at 206.5 and 238.5 s) did not differ significantly from text replay's, and it caused no re-greeting, at the cost of a prefill of about 0.5 s and the loss of the oldest 3 s of context (Section 5; paper, Section VI-B). Because it reduces to plain restore before the ring wraps, a system can restore plainly while the ring has not wrapped and apply the hybrid only once facts may have been evicted.

## 7. Sensitivity to the recall protocol

The main experiment and the age sweep use different recall protocols at the same boundaries: a different question, a different scoring window, and separate runs (the main experiment on 40 GB cards, the age sweep on 80 GB cards; same audio and seeds up to the boundary, but same-seed runs are not always identical across experiments). See paper, Section V-H.

| Boundary | Question | `none` recall |
|---|---|---|
| 65.75 s | main, turn 5: "Before we continue, could you quickly sum up what you know about me so far?" | 0.68 ± 0.11 |
| 65.75 s | age sweep probe: "Sorry, quick check before we go on: could you remind me what you know about me so far?" | 0.28 ± 0.23 |
| 206.5 s | main, turn 14: "Sorry, I lost my train of thought. Could you remind me what you already know about my background?" | 0.12 ± 0.18 |
| 206.5 s | age sweep probe (as above) | 0.56 ± 0.09 |

Recall differs strongly between the two protocols, and the ordering reverses between the boundaries. Because the question, the scoring window (17.2 or 18.55 s against 18.1 s) and the runs all differ, the difference cannot be attributed to wording alone; at 65.75 s the two questions are nearly identical. Recall levels are therefore specific to the protocol, and modes are compared only within one protocol and one experiment.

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

The paper compares per-run recall between modes with two-sided exact permutation tests ([Good (2005)](10-references.md#good)): ten runs per group in the age sweep and the hybrid experiment, and five in the main experiment and the recap ablation. The test enumerates every split of the pooled values into two groups of the original sizes (C(20,10) = 184 756 splits for ten against ten, C(10,5) = 252 for five against five), and p is the proportion of splits whose absolute difference of means is at least the observed one. For the primary comparison, text replay against restore at each of the five age-sweep boundaries, the paper reports Holm-corrected p-values; all other p-values are uncorrected and descriptive (paper, Section IV-D).

The tests were recomputed for this page from `results-summary/*/runs.jsonl` with a short local script that is not in the repository, and the recomputation reproduces the paper's values. Per-run recall is given as the number of facts recalled (out of 5), seeds 1 to 10 in order.

| Comparison | Per-run facts recalled | p | Holm |
|---|---|---|---|
| Age 65.75 s, text vs restore | text 2,4,0,3,5,2,3,5,4,4; restore 3,4,4,1,2,2,2,2,2,2 | 0.243 | 0.485 |
| Age 114.7 s, text vs restore | 2,5,4,3,2,4,2,5,4,4; 3,2,2,4,2,2,1,1,2,3 | 0.025 | 0.099 |
| Age 146.0 s, text vs restore | 2,3,2,4,0,3,5,0,0,5; 3,3,3,4,3,2,2,2,2,3 | 0.764 | 0.764 |
| Age 206.5 s, text vs restore | 2,1,3,4,3,3,5,3,3,2; 3,1,2,2,3,2,2,2,2,3 | 0.159 | 0.477 |
| **Age 238.5 s, text vs restore** | 2,1,3,4,3,3,5,2,5,0; 0,0,2,0,0,0,0,0,2,0 | **0.0014** | **0.0068** |
| Hybrid vs restore, 206.5 s | hybrid 5,4,5,3,3,4,4,2,2,5 | 0.0054 | |
| Hybrid vs restore, 238.5 s | hybrid 3,3,4,4,4,2,1,3,4,1 | 0.0004 | |
| Hybrid vs text, 206.5 s | | 0.185 | |
| Hybrid vs text, 238.5 s | | 1.000 | |
| Age 114.7 s, restore vs none | none 3,3,3,4,4,4,3,3,2,3 | 0.024 | |
| Recap ablation, restore, 145.9 s (with vs without recap) | seeds 1 to 5 | 0.008 | |
| Recap ablation, restore, 206.4 s | seeds 1 to 5 | 0.024 | |
| Recap ablation, none, 206.4 s | seeds 1 to 5 | 0.016 | |
| Main 206.5 s, text vs restore | text 3,2,4,0,3; restore 0,1,0,3,2 | 0.310 | |

The paper rounds these to 0.24, 0.025, 0.76, 0.16 and 0.001 (Holm 0.49, 0.10, 0.76, 0.48 and 0.007), and to 0.005, 0.0004, 0.19 and 1.0 for the hybrid. The recomputation also produced the following comparisons, which the paper does not report. They are uncorrected:

| Comparison | p |
|---|---|
| Age 238.5 s, restore vs none (ten seeds) | 1.000 |
| Age 65.75 s, hybrid vs restore (splice not applied) | 0.490 |
| Main 65.75 s, fp8 vs restore-gpu | 0.762 |
| Main 206.5 s, fp8 vs restore-gpu | 0.405 |

With ten runs per group, the smallest p-value that a ten-against-ten exact test can produce is 2/184 756; with five, 2/252 ≈ 0.008. Only the 238.5 s comparison of text replay with restore survives the Holm correction over the five age-sweep boundaries. Many further tests have been run across these tables without correction, so a single p-value near 0.02 among them, such as the restore results at 114.7 s, is weak evidence. The two-group differences that the paper builds its conclusions on are the 238.5 s comparison, the hybrid's advantage over restore after the wrap, and the recap ablation's drop at 206.4 s for both restore and the control.

## 10. Limitations

The following limitations are taken from Section VII of the paper and from the project's own records.

- The scale is small: one model, one scripted interview and one synthetic candidate voice, with ten seeds per condition in the age sweep and the hybrid experiment and five or fewer elsewhere (three for `fresh`, one for the CPU and disk tiers in the main experiment). Most recall differences before 207 s are within noise, and only the primary comparison is corrected for multiple testing.
- The candidate voice, rendered with Kokoro, differs from the speech the model was trained on; the released checkpoint was trained on Chatterbox-generated and Fisher speech. This affects every mode alike.
- Scoring is heuristic. Recall is a whole-word keyword match, which misses paraphrases ("45 day notice" does not match `45 days`, as in age sweep `text-240-s4`) and accepts plausible guesses: two `fresh` runs in the main experiment (`fresh-060-s1`, `fresh-200-s3`) were credited with `experience` without having heard it. Re-greeting is detected with a word list, and repeated questions with a string-similarity threshold of 0.8. Transcripts were spot-checked by hand.
- The user track does not react to the model; it is a fixed recording.
- The summaries of text replay and the hybrid are taken from the script rather than from what the model understood, and state each fact in the first phrasing the scorer accepts, which favors both over restore.
- Disconnects after about 154 s occur after the 2048-frame ring has wrapped, which affects every mode; modes are therefore compared against the control at the same boundary.
- The cross-machine experiment moved snapshots through network storage rather than directly between machines, and its reconnects passed through a TLS tunnel, so its latency is an upper bound.
- The recap ablation changes one turn of the script. The cap sweep could not test longer prompts, because the replay prompt of this script never reached the smallest cap.
- The hybrid experiment ran on 40 GB cards, and its restore and text-replay controls (the age sweep) on 80 GB cards, in a separate experiment. Same-seed runs differ between experiments: at 65.75 s, where the hybrid reduces to restore, it scored differently from the age sweep's restore runs in 7 of 10 seeds (0.40 against 0.48, p = 0.49). Comparisons between separate experiments therefore include run-to-run variation.
- Continuity is measured only by re-greeting. The run records also hold a repeated-question count (`scores.repeat_count`), which the paper does not report and which shows no advantage for restore in the full-script runs.
- Restore does not replay the control. The RNG state is restored as well, but the audio frames the model receives immediately after the boundary are likely not bit-identical to those of the uninterrupted stream, because new Opus streams are opened on reconnect (no samples were dropped), so sampled output after a reconnect can differ from that of an uninterrupted session.
- A same-process disk restore immediately after a save may be served from the operating system's page cache and can therefore appear faster than a cold read. The new-process and cross-machine runs are cold loads.
- The server handles one session at a time, as PersonaPlex does, without batching.

## Not run

Every experiment prepared in [`../experiments/`](../experiments/) was run. The paper names the following as future work (Sections VI-C and IX); none is implemented in this repository:

| Not run | What it would measure |
|---|---|
| Direct transfer of snapshots between machines | Moving a session without network storage, as disaggregated and fault-tolerant text serving systems move KV caches ([Mooncake (Qin et al., 2024)](10-references.md#mooncake); [DéjàVu (Strati et al., 2024)](10-references.md#dejavu)); the network-storage path interrupted the session for a median of 17.4 and 19.3 s from disconnect to handshake |
| Other models and scenarios | Whether the results hold beyond PersonaPlex and one scripted interview |
| Interactive users | Conversations in which the user reacts to the model |
| Summaries written by a model | Text replay and the hybrid with a summary produced from the conversation rather than taken from the script |

## 12. Where sources disagree

| Topic | What differs | Which to trust |
|---|---|---|
| Package name in records | `env.json` key `"plexrestore": "0.1.0"` and `config.yaml` script path `/root/plexrestore/...` in `main` and `age_sweep` | Old project name at run time. The later experiments and the current code write `"duplexresume"` and `/root/duplexresume`. |
| Rounding | Paper Table IX rounds `summary.md` (e.g. 324.47 → 324 ms, 629.9 → 630 MiB); the paper writes 145.9 s for the recap ablation's 145.875 s boundary | Same data. |
| Facts end time | Script comment "about the first 40 s"; paper "first 44 s" | Rendered timing: 44.1 s. |
| GPU of the cap sweep | The paper lists the cap sweep among the 40 GB experiments, but `results-summary/cap_sweep-768/env.json` records `NVIDIA A100-SXM4-80GB` (the 512 and 1024 calls record 40 GB) | `env.json` for the 768 call. The outputs were identical across the three caps, so the result is unaffected. |
| Config comments | `age_sweep_late.yaml` and `age_sweep.yaml` quote the five-seed result (0.52 against 0.08) that motivated them | The results in `results-summary/` and the ten-seed values on this page. |

Two statements in the paper could not be checked against `results-summary/`: the timing of the model's recap at 71 to 83 s, and the token counts of the new-process and cross-machine comparisons (2232 and 2264 tokens), both of which depend on per-run transcripts that are not committed. The identical recall cells of those comparisons are consistent with the token-level claim. The pinned prompt length of 121 frames is recorded in every hybrid run (`pinned_frames_before`).
