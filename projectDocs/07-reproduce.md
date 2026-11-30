# 07. Reproduce the experiments

This page takes you from a clean machine to the two result tables in [06-results.md](06-results.md). The steps: accept the model licence, set up a local environment with uv, render the candidate's voice with Kokoro, set up Modal, run the smoke test and the two experiments on one A100, download the results and summarise them. The originals cost **$20.17** of Modal GPU credit in total, covering 140 runs, a smoke test, a pilot and a short live session (paper §4.4). Read this page through once before you spend money. The troubleshooting section lists the traps this project already fell into. What each run does is explained in [05-experiments.md](05-experiments.md). The code is described in [02-architecture.md](02-architecture.md) and [08-code-tour.md](08-code-tour.md).

**Contents**

1. [Prerequisites](#1-prerequisites)
2. [Accept the model licence](#2-accept-the-model-licence)
3. [Local environment](#3-local-environment)
4. [Render the candidate voice with Kokoro](#4-render-the-candidate-voice-with-kokoro)
5. [Modal setup](#5-modal-setup)
6. [Run on Modal](#6-run-on-modal)
7. [Long runs: `modal deploy` + `spawn`, not `modal run --detach`](#7-long-runs-modal-deploy--spawn-not-modal-run---detach)
8. [Download and summarise results](#8-download-and-summarise-results)
9. [Cost and time](#9-cost-and-time)
10. [Live conversation in the browser (`talk`)](#10-live-conversation-in-the-browser-talk)
11. [Running without Modal](#11-running-without-modal)
12. [Troubleshooting](#12-troubleshooting)

---

## 1. Prerequisites

| Need | Why |
|---|---|
| [uv](https://docs.astral.sh/uv/) | Environments and the lockfile (`uv.lock`). The project requires Python `>=3.12,<3.13` (`pyproject.toml`). uv can fetch 3.12 for you. |
| git | PersonaPlex is a git dependency (`moshi-personaplex @ git+https://github.com/NVIDIA/personaplex@16419a2#subdirectory=moshi`) |
| A Hugging Face account and a read token | The weights are gated behind the NVIDIA Open Model License |
| A Modal account | The GPU runs. The project used Modal's monthly free credit with a $30 budget. |
| About 17 GB of space on the Modal Volume | The first server start downloads the weights into it (`modal_app.py`) |

No local GPU is needed. Everything except the model itself is tested on a laptop against fake modules (`tests/fakes.py`).

## 2. Accept the model licence

1. Sign in at Hugging Face and open `https://huggingface.co/nvidia/personaplex-7b-v1`.
2. Accept the **NVIDIA Open Model License** on the model page.
3. Create an access token (read scope) under your account settings. You need it in step 5.

The code downloads from the repo `nvidia/personaplex-7b-v1` (`DEFAULT_REPO` in [`../src/duplexresume/models.py`](../src/duplexresume/models.py)): `config.json`, the Mimi and LM weights, and `voices.tgz` for the voice prompts such as `NATF2.pt`. The weights are not redistributed by this repo.

## 3. Local environment

From the repository root:

```bash
uv sync --extra dev
```

This installs the exact versions in `uv.lock` (torch 2.4.x, PersonaPlex at `16419a2`, pytest). The README gives an equivalent older form: `uv venv --python 3.12 && uv pip install -e ".[dev]"`.

Run **one** test file at a time. Never the whole suite on a machine you are working on:

```bash
uv run pytest tests/test_score.py
uv run pytest tests/test_experiment.py
```

The test files are `test_client.py`, `test_experiment.py`, `test_fakes.py`, `test_prompt.py`, `test_score.py`, `test_script.py`, `test_server.py`, `test_session_store.py`, `test_snapshot.py` and `test_tts.py`.

The Modal CLI is an optional extra. Run it through uv so it uses the locked version:

```bash
uv run --extra modal modal --version
```

Every `modal ...` command below can be written as `uv run --extra modal modal ...`.

## 4. Render the candidate voice with Kokoro

The experiments do not read `scripts/interview_v1.yaml` directly. They read the **timed** script, `results/audio/interview_v1.timed.yaml`, and its wav, which this step creates. `results/` is git-ignored, so every fresh clone must render it.

Kokoro needs newer `huggingface-hub` and `safetensors` than PersonaPlex pins, so it runs in a throwaway environment, never in the project one:

```bash
PYTHONPATH=src uv run --isolated --no-project --python 3.12 --with kokoro --with "torch>=2.6" --with pyyaml \
    python scripts/render_tts.py scripts/interview_v1.yaml
```

It writes:

| File | Content |
|---|---|
| `results/audio/interview_v1.wav` | All 18 candidate turns, each followed by its silent reply window, 24 kHz mono (267.4 s in the original render) |
| `results/audio/interview_v1.probe.wav` | The age-sweep recall question + 12 s of silence |
| `results/audio/interview_v1.timed.yaml` | The script with `start_s`/`end_s` per turn and `probe_end_s` |

It then prints each target and its boundary and **exits with code 1** if a probe turn does not follow the boundary nearest 60 s and 200 s, or if an age-sweep point has no turn boundary within 10 s. With the original render, the boundaries were 65.75, 114.725, 145.975, 206.5 and 238.5 s ([05-experiments.md](05-experiments.md#4-disconnect-boundaries)). A different Kokoro version may give slightly different times. Compare your `timed.yaml` with the table in 05 before you spend GPU time.

Render **before** any `modal run` or `modal deploy`. The Modal image copies `results/audio/` into the container only if it exists locally when the image is built (`modal_app.py`).

## 5. Modal setup

```bash
uv run --extra modal modal setup                                          # log in, links this machine to your account
uv run --extra modal modal secret create huggingface-secret HF_TOKEN=<your token>
```

- The secret **must** be called `huggingface-secret` and hold `HF_TOKEN` (`SECRET_NAME` in `modal_app.py`).
- The Volume `duplexresume-data` is created on first use (`create_if_missing=True`). It is mounted at `/data` and holds the Hugging Face cache (`HF_HOME=/data/hf`) and all results (`/data/results/<name>`).
- **Set a spend limit of $0** in your Modal workspace's billing settings. The monthly free credit then acts as a hard cap: work stops when it runs out instead of billing your card.

What `modal_app.py` defines:

| Name | Kind | GPU | Timeout | Retries | Does |
|---|---|---|---|---|---|
| `smoke` | function | A100-40GB | 3 h | none | Exactness per tier with and without CUDA graphs, then the pace check |
| `experiment` | function | A100-40GB | 10 h | 3 | One experiment config. Resumes in `/data/results/<name>`. |
| `cap_sweep` | function | A100-40GB | 3 h | 3 | One pinned-prompt cap |
| `sweep` | local entrypoint | | | | Calls `cap_sweep.map` over caps `512,768,1024` |
| `talk` | function | A100-40GB | 45 min | none | NVIDIA's own live demo server behind a temporary HTTPS link |

The image is Debian slim with Python 3.12 and the project installed with `uv_sync(frozen=True)` from `uv.lock`. It copies in `src/`, `scripts/`, `experiments/` and, if present, `results/audio/`. In each experiment container the server (`duplexresume-server`) and the client run together over `ws://localhost:8998/api/chat`. Snapshots go to container-local `/tmp/snapshots`, not to the network Volume.

## 6. Run on Modal

These are the commands from the `modal_app.py` docstring, in the order the project used them. Prefix each with `uv run --extra modal`.

```bash
# 1. Smoke test: equality per tier (CUDA graphs on and off), snapshot size,
#    step-time p95, peak memory, then the pace check (restore-gpu session at pace 1 and 0.5).
modal run modal_app.py::smoke

# 2. Main experiment (experiments/main.yaml, 50 runs). The project used pace 1.
modal run modal_app.py::experiment --pace 1

# 3. Age sweep (90 runs).
modal run modal_app.py::experiment --config experiments/age_sweep.yaml --pace 1

# Not run in this project (budget):
modal run modal_app.py::sweep                                          # cap sweep, one call per cap
modal run modal_app.py::experiment --config experiments/newproc.yaml   # restore into a new process

# Live chat in the browser (link in the logs), see section 10:
modal run modal_app.py::talk --minutes 20

# Pull results to your machine (see section 8 for the per-experiment form):
modal volume get duplexresume-data results ./results-modal
```

About `--pace`: the docstring says to use a pace under 1 only if the smoke test prints `pace_check (...): same`. The original smoke test printed `DIFFERENT ['restore-gpu-060-s1']: keep pace 1` ([`../results-summary/smoke/pace_check.txt`](../results-summary/smoke/pace_check.txt)), so both experiments ran at pace 1. That is also the default in both configs, so `--pace 1` can be left out. The pace is saved in the results directory's `config.yaml`. A resume at a different pace fails with `ConfigMismatch`.

Smoke output goes to `/data/results/smoke-<YYYYmmdd-HHMM>/` (`graphs.json`, `no-graphs.json`, `session/`, `session-fast/`, `pace_check.txt`). If the timed script is missing, the smoke test still runs the exactness cases on a synthetic tone and skips the session test.

## 7. Long runs: `modal deploy` + `spawn`, not `modal run --detach`

`modal run` ties the GPU job to your terminal's connection to Modal. That is fine for the smoke test. For the multi-hour experiments, this project had `modal run --detach` die twice with "Connection lost" during a slow upload. A dropped client connection is exactly the failure this project studies, so the jobs were started in a way that does not depend on the client at all:

```bash
# Deploy the app once (re-deploy after any code or config change).
uv run --extra modal modal deploy modal_app.py

# Start the experiment as a server-side call; the command returns immediately.
uv run --extra modal python -c "
import modal
f = modal.Function.from_name('duplexresume', 'experiment')
call = f.spawn(config='experiments/age_sweep.yaml', pace=1.0)
print(call.object_id)
"
```

Why this survives: after `modal deploy`, the app and its image live on Modal. `Function.from_name(...).spawn()` only asks Modal to start a call and returns its ID. No local process stays attached, so laptop sleep, network changes or a closed terminal cannot cancel the job. Follow it in the Modal dashboard or with `uv run --extra modal modal app logs duplexresume`. Preemption is still handled by the function's own `retries=3` and the resumable runner ([05-experiments.md](05-experiments.md#10-resuming-after-preemption-and-configmismatch)).

Two consequences of deploying:

- The deployed image contains `results/audio/` from the moment you deployed. Render first, then deploy.
- A deployed app keeps no GPU running while idle. You pay only for calls.

## 8. Download and summarise results

Each experiment writes to `/data/results/<name>` on the Volume (`main`, `age_sweep`; smoke to `smoke-<stamp>`). Download one experiment into your local `results/`:

```bash
uv run --extra modal modal volume get duplexresume-data results/main results/
uv run --extra modal modal volume get duplexresume-data results/age_sweep results/
```

Then print the table:

```bash
uv run duplexresume-exp summarize results/main
uv run duplexresume-exp summarize results/age_sweep
```

A results directory contains:

| File | Content |
|---|---|
| `config.yaml` | The exact config of the run, including pace and `mode_seeds` |
| `env.json` | Python, torch, CUDA, GPU name, PersonaPlex commit, created time |
| `runs.jsonl` | One line per finished run: timings, errors and `scores` (text lists removed) |
| `server.jsonl` | The server's metrics log (`saved` and `session_end` lines) |
| `<run_id>/record.json` | The full record, including `text_before`/`text_after` as `[time, text]` lists |
| `<run_id>/model.wav` | The model's audio across both connections |

The committed [`../results-summary/`](../results-summary/) holds `config.yaml`, `env.json`, `runs.jsonl` and `summary.md` for both experiments, plus the smoke JSON and pace check. Running `summarize` on your download should give a table of the same shape. Recall values will differ in detail if your rendered audio or GPU differs.

### Starting over on the same Volume

`experiment` always writes to `/data/results/<name>`. If that directory already holds a finished run of the same config, a new call skips every run and only prints the table. If anything in the config differs, including the absolute script path, which changed when the project was renamed, it fails with `ConfigMismatch`. To start fresh, move the old directory aside or delete it first, either in the Modal dashboard or with the Modal CLI's `modal volume` commands (`modal volume --help` lists them).

## 9. Cost and time

| Item | Estimate or actual | Source |
|---|---|---|
| GPU price used for the cost column | $2.10/h (`gpu_usd_per_s: 0.000583`) | config comments ("check before reporting") |
| Main, 50 runs | about **4.5 A100 hours** at pace 1 (estimate) | `main.yaml` comment |
| Age sweep, 90 runs | about **4.5 A100 hours** at pace 1 (estimate; probe runs end 18 s after the boundary, so they are shorter) | `age_sweep.yaml` comment |
| Smoke | about 2 h A100 40GB (estimate) | `modal_app.py` docstring |
| newproc, 20 runs (not run) | about 1 to 1.5 A100 hours (estimate) | `newproc.yaml` comment |
| **Actual total** | **$20.17** for all 140 runs plus a smoke test, a pilot and a short live session | paper §4.4 |
| Budget | $30 (Modal free credit) | paper §7 |
| Pre-run estimate | $25 to $40 | project plan (written before the runs) |

Wall time per main run is roughly the 267 s script plus the 5 s gap plus reconnect overhead, because the client runs in real time. The first-ever server start also downloads about 17 GB of weights. `_wait_for_port` allows up to 45 minutes for the server to come up.

## 10. Live conversation in the browser (`talk`)

```bash
uv run --extra modal modal run modal_app.py::talk --minutes 20
```

- This runs NVIDIA's own PersonaPlex server and web page (`python -m moshi.server`, not duplexresume) on the A100.
- It exposes them through a temporary HTTPS link (`modal.forward`). Browsers only allow the microphone over HTTPS.
- When the model has loaded, the logs print `TALK_URL https://...  (open in Chrome; stops in 20 min)`.
- The function **stops itself** after `--minutes` (clamped to 1 to 30). It prints `TALK_ENDED` and terminates the server, so a forgotten tab cannot keep the GPU billing. The function timeout is 30 + 15 minutes as a backstop.
- Save/restore is not involved. This is only for hearing the model.

## 11. Running without Modal

On any machine with a suitable CUDA GPU and the weights licence accepted, the same code runs as two processes. This path was not used for the published results.

```bash
# terminal 1: the server (downloads weights on first start)
uv run duplexresume-server --port 8998 --max-pinned-frames 512 \
    --snapshot-dir /tmp/snapshots --metrics-log logs/server.jsonl

# terminal 2: the client and runner
uv run duplexresume-exp run experiments/main.yaml --url ws://localhost:8998/api/chat
```

- Results go to `results/<YYYYmmdd-HHMMSS>-main/`. Resume with `--results-dir <that dir>`. `--pace` and `--max-pinned-frames` override the config. The cap override renames the results to `<name>-<cap>`.
- `newproc.yaml` cannot run this way. The CLI passes no restart hook, so `restore-disk-newproc` fails at once with `ValueError`.

## 12. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| A process parses odd arguments or starts a server when you only imported something | **Never `import moshi.server`.** It calls `main()` at import time, parses `sys.argv` and starts a server. The project keeps its own copy of `wrap_with_system_tags` (`prompt.py`) and its own chat handler (`server.py`) for this reason. Running it as a separate process (`python -m moshi.server`, as `talk` does) is fine. |
| Unexpected Modal bill | Set the workspace spend limit to **$0** so the free credit is a hard cap. Prefer deployed + spawned jobs over attached runs (section 7). `talk` stops itself. |
| First run sits for many minutes before anything happens | The first server start downloads **about 17 GB** of weights into the Volume (`/data/hf`). Later starts reuse them. The server may take up to 45 minutes before `_wait_for_port` gives up. |
| Steps of about 300 ms, many over 80 ms, outputs fall behind | **CUDA graphs are off.** With graphs, a step is 57.6 ms p50 and 62.2 ms p95. Without them (`NO_CUDA_GRAPH=1`) it is 318 ms and 373 ms, with 4520 steps over budget in the smoke test. Real time needs graphs. Only the smoke test sets `NO_CUDA_GRAPH`, on purpose, for its second pass. |
| `pace_check (...): DIFFERENT ... keep pace 1` | Expected on an A100. A step does not fit in half a frame. Run at pace 1. |
| `ConfigMismatch: ... holds results for a different config` | You resumed with a different config, pace, cap or code root. Resume with identical settings, or move the old results directory aside (section 8). |
| `ServerUnavailable` and the call retries | An infrastructure error (`connect_failed`, `handshake_timeout`, `closed`, `server_closed`). The run is not recorded and the retry redoes it. Check the server log if it repeats. |
| `the script has no rendered audio` or `turn times are missing` | Render the voice first (section 4), then rebuild the image (re-run or re-deploy). |
| `modal run --detach` ends with "Connection lost" | Use `modal deploy` + `Function.from_name(...).spawn()` (section 7). |
| A `text` run recorded with error `prompt_too_long` | The resume prompt does not fit `max_pinned_frames`. This is a recorded result, not a crash. It did not happen at cap 512 in the published runs. |
| `restore` fails with `session_not_found` or `prompt_mismatch` | The session expired (default TTL 900 s, at most 4 sessions in the store), or the reconnect sent a different text prompt, voice prompt or cap than the original. See [04-snapshot-and-restore.md](04-snapshot-and-restore.md) and [03-protocol.md](03-protocol.md). |
| Kokoro install breaks the project environment | Kokoro must only run in the `--isolated --no-project` command from section 4. Never add it to `pyproject.toml`. |

More questions and terms: [09-faq-and-glossary.md](09-faq-and-glossary.md).
