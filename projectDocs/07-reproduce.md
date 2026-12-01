# 07. Reproduce the experiments

This page describes how to reproduce the two result tables in [06-results.md](06-results.md), starting from a clean machine. The procedure is to accept the model license, set up a local environment with uv, render the candidate voice with Kokoro, configure Modal, run the smoke test and the two experiments on A100 GPUs, and download and summarize the results. The complete original study's two experiments took 8.3 GPU-hours of server time, excluding the smoke test and a pilot (paper, Section IV-E). Read the page once before starting any GPU jobs; Section 12 lists problems that occurred during the original runs. What each run does is explained in [05-experiments.md](05-experiments.md), and the code is described in [02-architecture.md](02-architecture.md) and [08-code-tour.md](08-code-tour.md).

**Contents**

1. [Prerequisites](#1-prerequisites)
2. [Accept the model license](#2-accept-the-model-license)
3. [Local environment](#3-local-environment)
4. [Render the candidate voice with Kokoro](#4-render-the-candidate-voice-with-kokoro)
5. [Modal setup](#5-modal-setup)
6. [Run on Modal](#6-run-on-modal)
7. [Long runs: `modal deploy` + `spawn`, not `modal run --detach`](#7-long-runs-modal-deploy--spawn-not-modal-run---detach)
8. [Download and summarize results](#8-download-and-summarize-results)
9. [Compute time](#9-compute-time)
10. [Live conversation in the browser (`talk`)](#10-live-conversation-in-the-browser-talk)
11. [Running without Modal](#11-running-without-modal)
12. [Troubleshooting](#12-troubleshooting)

---

## 1. Prerequisites

| Need | Why |
|---|---|
| [uv](https://docs.astral.sh/uv/) | Environments and the lockfile (`uv.lock`). The project requires Python `>=3.12,<3.13` (`pyproject.toml`); uv can fetch 3.12 if it is not installed. |
| git | PersonaPlex is a git dependency (`moshi-personaplex @ git+https://github.com/NVIDIA/personaplex@16419a2#subdirectory=moshi`) |
| A Hugging Face account and a read token | The weights are gated behind the NVIDIA Open Model License |
| A Modal account | Runs the GPU jobs |
| About 17 GB of space on the Modal Volume | The first server start downloads the weights into it (`modal_app.py`) |

No local GPU is needed. Everything except the model itself is tested on a laptop against fake modules (`tests/fakes.py`).

## 2. Accept the model license

1. Sign in to Hugging Face and open `https://huggingface.co/nvidia/personaplex-7b-v1`.
2. Accept the NVIDIA Open Model License on the model page.
3. Create an access token with read scope in your account settings. It is needed in step 5.

The code downloads from the repository `nvidia/personaplex-7b-v1` (`DEFAULT_REPO` in [`../src/duplexresume/models.py`](../src/duplexresume/models.py)): `config.json`, the Mimi and language-model weights, and `voices.tgz`, which contains the voice prompts such as `NATF2.pt`. This repository does not redistribute the weights.

## 3. Local environment

From the repository root, run:

```bash
uv sync --extra dev
```

This installs the exact versions in `uv.lock` (torch 2.4.x, PersonaPlex at `16419a2`, pytest). The README gives an equivalent older form: `uv venv --python 3.12 && uv pip install -e ".[dev]"`.

Run one test file at a time rather than the whole suite on a workstation:

```bash
uv run pytest tests/test_score.py
uv run pytest tests/test_experiment.py
```

The test files are `test_client.py`, `test_experiment.py`, `test_fakes.py`, `test_prompt.py`, `test_score.py`, `test_script.py`, `test_server.py`, `test_session_store.py`, `test_snapshot.py` and `test_tts.py`.

The Modal CLI is an optional extra. Run it through uv so that the locked version is used:

```bash
uv run --extra modal modal --version
```

Every `modal ...` command below can be written as `uv run --extra modal modal ...`.

## 4. Render the candidate voice with Kokoro

The experiments do not read `scripts/interview_v1.yaml` directly. They read the timed script, `results/audio/interview_v1.timed.yaml`, and its WAV file, both of which this step creates. Because `results/` is git-ignored, every fresh clone must render them.

Kokoro requires newer versions of `huggingface-hub` and `safetensors` than PersonaPlex pins, so it must run in a separate, temporary environment and never in the project environment:

```bash
PYTHONPATH=src uv run --isolated --no-project --python 3.12 --with kokoro --with "torch>=2.6" --with pyyaml \
    python scripts/render_tts.py scripts/interview_v1.yaml
```

The command writes:

| File | Content |
|---|---|
| `results/audio/interview_v1.wav` | All 18 candidate turns, each followed by its silent reply window, 24 kHz mono (267.4 s in the original render) |
| `results/audio/interview_v1.probe.wav` | The age-sweep recall question followed by 12 s of silence |
| `results/audio/interview_v1.timed.yaml` | The script with `start_s`/`end_s` per turn and `probe_end_s` |

The script then prints each target and its boundary, and exits with code 1 if a probe turn does not follow the boundary nearest 60 s and 200 s, or if an age-sweep point has no turn boundary within 10 s. In the original render the boundaries were 65.75, 114.725, 145.975, 206.5 and 238.5 s ([05-experiments.md](05-experiments.md#4-disconnect-boundaries)). A different Kokoro version may produce slightly different times, so compare your `timed.yaml` with the table in 05 before starting GPU jobs.

Render before any `modal run` or `modal deploy`. The Modal image copies `results/audio/` into the container only if the directory exists locally when the image is built (`modal_app.py`).

## 5. Modal setup

```bash
uv run --extra modal modal setup                                          # log in, links this machine to your account
uv run --extra modal modal secret create huggingface-secret HF_TOKEN=<your token>
```

- The secret must be named `huggingface-secret` and hold `HF_TOKEN` (`SECRET_NAME` in `modal_app.py`).
- The Volume `duplexresume-data` is created on first use (`create_if_missing=True`). It is mounted at `/data` and holds the Hugging Face cache (`HF_HOME=/data/hf`) and all results (`/data/results/<name>`).
- Set a spend limit in the billing settings of your Modal workspace before starting the experiments, so that jobs stop at the limit rather than continuing to incur charges.

`modal_app.py` defines the following:

| Name | Kind | GPU | Timeout | Retries | Does |
|---|---|---|---|---|---|
| `smoke` | function | A100-40GB | 3 h | none | Exactness per tier with and without CUDA graphs, then the pace check |
| `experiment` | function | A100-40GB | 10 h | 3 | One experiment config. Resumes in `/data/results/<name>`. |
| `cap_sweep` | function | A100-40GB | 3 h | 3 | One pinned-prompt cap |
| `sweep` | local entrypoint | | | | Calls `cap_sweep.map` over caps `512,768,1024` |
| `talk` | function | A100-40GB | 45 min | none | NVIDIA's own live demo server behind a temporary HTTPS link |

The image is Debian slim with Python 3.12, and the project is installed with `uv_sync(frozen=True)` from `uv.lock`. The image contains `src/`, `scripts/`, `experiments/` and, if present, `results/audio/`. In each experiment container the server (`duplexresume-server`) and the client run together over `ws://localhost:8998/api/chat`. Snapshots are written to container-local `/tmp/snapshots`, not to the network Volume.

## 6. Run on Modal

The following commands are taken from the `modal_app.py` docstring, in the order in which the original study used them. Prefix each with `uv run --extra modal`.

```bash
# 1. Smoke test: equality per tier (CUDA graphs on and off), snapshot size,
#    step-time p95, peak memory, then the pace check (restore-gpu session at pace 1 and 0.5).
modal run modal_app.py::smoke

# 2. Main experiment (experiments/main.yaml, 50 runs). The project used pace 1.
modal run modal_app.py::experiment --pace 1

# 3. Age sweep (90 runs).
modal run modal_app.py::experiment --config experiments/age_sweep.yaml --pace 1

# Not run in this study:
modal run modal_app.py::sweep                                          # cap sweep, one call per cap
modal run modal_app.py::experiment --config experiments/newproc.yaml   # restore into a new process

# Live chat in the browser (link in the logs), see section 10:
modal run modal_app.py::talk --minutes 20

# Pull results to your machine (see section 8 for the per-experiment form):
modal volume get duplexresume-data results ./results-modal
```

The docstring advises using a pace below 1 only if the smoke test prints `pace_check (...): same`. The original smoke test printed `DIFFERENT ['restore-gpu-060-s1']: keep pace 1` ([`../results-summary/smoke/pace_check.txt`](../results-summary/smoke/pace_check.txt)), so both experiments were run at pace 1. Pace 1 is also the default in both configs, so `--pace 1` may be omitted. The pace is saved in the `config.yaml` of the results directory, and a resume at a different pace fails with `ConfigMismatch`.

Smoke-test output is written to `/data/results/smoke-<YYYYmmdd-HHMM>/` (`graphs.json`, `no-graphs.json`, `session/`, `session-fast/`, `pace_check.txt`). If the timed script is missing, the smoke test still runs the exactness cases on a synthetic tone and skips the session test.

## 7. Long runs: `modal deploy` + `spawn`, not `modal run --detach`

`modal run` ties the GPU job to the terminal's connection to Modal, which is acceptable for the smoke test. For the multi-hour experiments, `modal run --detach` failed twice during the original study with "Connection lost" during a slow upload. The experiments were therefore started in a way that does not depend on the local client:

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

After `modal deploy`, the app and its image reside on Modal. `Function.from_name(...).spawn()` only asks Modal to start a call and returns its ID; no local process remains attached, so laptop sleep, network changes or a closed terminal cannot cancel the job. Follow the job in the Modal dashboard or with `uv run --extra modal modal app logs duplexresume`. Preemption is still handled by the function's own `retries=3` and the resumable runner ([05-experiments.md](05-experiments.md#10-resuming-after-preemption-and-configmismatch)).

Deploying has two consequences:

- The deployed image contains `results/audio/` as it was at deployment time. Render first, then deploy.
- A deployed app keeps no GPU running while idle and is billed only for calls.

## 8. Download and summarize results

Each experiment writes to `/data/results/<name>` on the Volume (`main`, `age_sweep`; the smoke test to `smoke-<stamp>`). Download one experiment into your local `results/`:

```bash
uv run --extra modal modal volume get duplexresume-data results/main results/
uv run --extra modal modal volume get duplexresume-data results/age_sweep results/
```

Then print the summary table:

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

The committed [`../results-summary/`](../results-summary/) directory holds `config.yaml`, `env.json`, `runs.jsonl` and `summary.md` for both experiments, together with the smoke-test JSON and the pace check. Running `summarize` on your download should produce a table of the same shape. Recall values will differ in detail if your rendered audio or GPU differs.

### Starting over on the same Volume

`experiment` always writes to `/data/results/<name>`. If that directory already holds a finished run of the same config, a new call skips every run and only prints the table. If anything in the config differs, including the absolute script path, which changed when the project was renamed, the call fails with `ConfigMismatch`. To start afresh, move the old directory aside or delete it first, either in the Modal dashboard or with the Modal CLI's `modal volume` commands (`modal volume --help` lists them).

## 9. Compute time

| Item | Estimate or actual | Source |
|---|---|---|
| Main, 50 runs | about 4.5 A100 hours at pace 1 (estimate) | `main.yaml` comment |
| Age sweep, 90 runs | about 4.5 A100 hours at pace 1 (estimate; probe runs end 18 s after the boundary and are therefore shorter) | `age_sweep.yaml` comment |
| Smoke | about 2 h on an A100 40GB (estimate) | `modal_app.py` docstring |
| newproc, 20 runs (not run) | about 1 to 1.5 A100 hours (estimate) | `newproc.yaml` comment |
| Two experiments (actual) | 8.3 GPU-hours of server time (3.7 main, 4.5 age sweep), excluding the smoke test and a pilot | paper, Section IV-E |

Because the client runs in real time, the wall time of a main run is roughly the 267 s script plus the 5 s gap plus the reconnect overhead. The first server start also downloads about 17 GB of weights, and `_wait_for_port` allows up to 45 minutes for the server to come up.

## 10. Live conversation in the browser (`talk`)

```bash
uv run --extra modal modal run modal_app.py::talk --minutes 20
```

- This runs NVIDIA's own PersonaPlex server and web page (`python -m moshi.server`, not duplexresume) on the A100.
- The server is exposed through a temporary HTTPS link (`modal.forward`), because browsers allow microphone access only over HTTPS.
- When the model has loaded, the logs print `TALK_URL https://...  (open in Chrome; stops in 20 min)`.
- The function stops itself after `--minutes` (clamped to 1 to 30). It prints `TALK_ENDED` and terminates the server, so that a forgotten browser tab does not keep the GPU allocated. The function timeout of 30 + 15 minutes serves as a backstop.
- Save and restore are not involved; this function exists only for listening to the model.

## 11. Running without Modal

On any machine with a suitable CUDA GPU and the weights license accepted, the same code runs as two processes. This path was not used for the published results.

```bash
# terminal 1: the server (downloads weights on first start)
uv run duplexresume-server --port 8998 --max-pinned-frames 512 \
    --snapshot-dir /tmp/snapshots --metrics-log logs/server.jsonl

# terminal 2: the client and runner
uv run duplexresume-exp run experiments/main.yaml --url ws://localhost:8998/api/chat
```

- Results are written to `results/<YYYYmmdd-HHMMSS>-main/`. Resume with `--results-dir <that dir>`. `--pace` and `--max-pinned-frames` override the config; the cap override renames the results directory to `<name>-<cap>`.
- `newproc.yaml` cannot be run this way. The CLI passes no restart hook, so `restore-disk-newproc` fails immediately with `ValueError`.

## 12. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| A process parses unexpected arguments or starts a server when a module was only imported | Do not `import moshi.server`. It calls `main()` at import time, parses `sys.argv` and starts a server. The project therefore keeps its own copy of `wrap_with_system_tags` (`prompt.py`) and its own chat handler (`server.py`). Running it as a separate process (`python -m moshi.server`, as `talk` does) is safe. |
| Unexpected Modal charges | Set a workspace spend limit (section 5). Prefer deployed and spawned jobs over attached runs (section 7). `talk` stops itself. |
| The first run waits for many minutes before anything happens | The first server start downloads about 17 GB of weights into the Volume (`/data/hf`); later starts reuse them. The server may take up to 45 minutes before `_wait_for_port` gives up. |
| Steps take about 300 ms, many exceed 80 ms, and output falls behind | CUDA graphs are disabled. With graphs, a step takes 57.6 ms at p50 and 62.2 ms at p95; without them (`NO_CUDA_GRAPH=1`) it takes 318 ms and 373 ms, with 4520 steps over budget in the smoke test. Real-time operation requires graphs. Only the smoke test sets `NO_CUDA_GRAPH`, deliberately, for its second pass. |
| `pace_check (...): DIFFERENT ... keep pace 1` | Expected on an A100, because a step does not fit within half a frame. Run at pace 1. |
| `ConfigMismatch: ... holds results for a different config` | The resume used a different config, pace, cap or code root. Resume with identical settings, or move the old results directory aside (section 8). |
| `ServerUnavailable` and the call retries | An infrastructure error occurred (`connect_failed`, `handshake_timeout`, `closed`, `server_closed`). The run is not recorded, and the retry repeats it. Check the server log if the error recurs. |
| `the script has no rendered audio` or `turn times are missing` | Render the voice first (section 4), then rebuild the image (re-run or re-deploy). |
| `modal run --detach` ends with "Connection lost" | Use `modal deploy` with `Function.from_name(...).spawn()` (section 7). |
| A `text` run recorded with error `prompt_too_long` | The resume prompt does not fit in `max_pinned_frames`. This is a recorded result, not a crash. It did not occur at cap 512 in the published runs. |
| `restore` fails with `session_not_found` or `prompt_mismatch` | The session expired (default TTL 900 s, at most 4 sessions in the store), or the reconnect sent a different text prompt, voice prompt or cap than the original connection. See [04-snapshot-and-restore.md](04-snapshot-and-restore.md) and [03-protocol.md](03-protocol.md). |
| Installing Kokoro breaks the project environment | Run Kokoro only through the `--isolated --no-project` command in section 4, and never add it to `pyproject.toml`. |

Further questions and definitions of terms are collected in [09-faq-and-glossary.md](09-faq-and-glossary.md).
