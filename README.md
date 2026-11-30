# duplexresume

Keep a full-duplex voice session alive across a dropped connection, and measure what that
costs and buys.

Realtime voice models that listen and speak at the same time keep the whole conversation
in their own memory: a KV cache over a sliding window of audio frames. When the
connection drops, a hosted service usually ends the session and that memory is gone. The
usual workaround is to start a new session and re-send a text summary of what was said.

This project rebuilds that situation on an open model, NVIDIA
[PersonaPlex 7B](https://huggingface.co/nvidia/personaplex-7b-v1) (built on Kyutai
[Moshi](https://github.com/kyutai-labs/moshi)), and compares, at two points in a scripted
interview:

| Mode | What happens on reconnect |
|---|---|
| `none` | No disconnect (control) |
| `fresh` | New session with the original system prompt |
| `text` | New session whose prompt re-sends the questions already asked and a summary of the facts so far (a best case: the summary comes from the script) |
| `restore-gpu` / `restore-cpu` / `restore-disk` | The model's saved state is written back into the running server from GPU memory, pinned CPU memory or local disk |
| `restore-cpu-fp8` | As `restore-cpu`, with the KV caches stored as float8 (half the bytes, lossy) |
| `restore-disk-newproc` | The server process is restarted during the gap; the new process finds the session only through its snapshot files |

**Hypothesis:** restoring the state wins when the disconnect comes early (about 60 s: the
facts are still inside the model's ~2.5 minute memory), and re-sending text wins when it
comes late (about 200 s: the facts have already slid out). Neither alone is enough.

## Results

TBD after the December runs. Every number will state the GPU, versions and settings.

## How it works

- `src/duplexresume/server.py`: an aiohttp server based on PersonaPlex's own chat handler
  (same wire protocol: `0x00` handshake, `0x01` Opus audio, `0x02` text), plus session IDs,
  a `0x03` JSON event channel, and a save of the model's streaming state when a client
  disconnects. One session at a time, as in PersonaPlex.
- `src/duplexresume/snapshot.py`: capture and restore through PersonaPlex's own
  streaming-state API. Restore copies *into* the existing tensors, because CUDA graphs
  captured those exact buffers. Only the filled slots of each ring KV cache are saved
  before the ring wraps; the CPU tier uses pinned memory and non-blocking copies.
- `src/duplexresume/client.py`: plays a fixed interview (`scripts/interview_v1.yaml`, a
  fictional candidate) in real time, drops the connection at a turn boundary, waits, and
  reconnects in one of the modes above. The model's clock is paused during the gap: no
  audio is sent, so the model takes no steps.
- `src/duplexresume/experiment.py`: runs the matrix and writes each run as soon as it ends,
  so a preempted cloud run resumes where it stopped.
- `modal_app.py`: runs the server and the client in one Modal container over localhost.

Everything except the model itself is tested on a laptop against fake modules built on
PersonaPlex's `StreamingModule` (`tests/fakes.py`), so the real save and restore code paths
run without a GPU.

## Experiments

1. **Main** (`experiments/main.yaml`): 7 modes x 2 disconnect points (~60 s, ~200 s) x 5
   seeds = 70 runs. Measures snapshot size, save and restore time per tier, reconnect to
   first model audio, recall of 5 facts after the reconnect, re-greeting, repeated
   questions, and per-step time against the 80 ms frame budget.
2. **Recall against fact age** (`experiments/age_sweep.yaml`): disconnects at 60, 120, 150,
   180, 200 and 240 s, the same recall question right after each one, for `none`, `fresh`,
   `text` and `restore-gpu` (120 runs). Where re-sent text starts to beat restored state,
   against the prediction (2048 - pinned prompt frames) / 12.5 s.
3. **New process** (`experiments/newproc.yaml`): `restore-disk` against
   `restore-disk-newproc` (20 runs), and the GPU cost of a reconnect in dollars per
   thousand.
4. **Cap sweep** (`experiments/cap_sweep.yaml`): the pinned system-prompt cap
   (`--max-pinned-frames`) at 512, 768 and 1024. How much re-sent text fits, and what a
   larger cap costs in step time.
5. **Smoke test** (`scripts/smoke.py`): restore must reproduce the model's output token for
   token on each exact tier, with CUDA graphs on and off.

## Hardware and versions

- GPU: NVIDIA A100 40GB on [Modal](https://modal.com) (one container per run).
- PersonaPlex `moshi-personaplex` at commit `16419a2`, torch 2.4.1, Python 3.12; exact
  versions in `uv.lock`. Each results folder has an `env.json`.

## Setup

1. Accept the NVIDIA Open Model License for `nvidia/personaplex-7b-v1` on Hugging Face.
2. `uv venv --python 3.12 && uv pip install -e ".[dev]"`, then `uv run pytest tests/test_x.py`
   for one test file.
3. Render the candidate's voice with [Kokoro](https://huggingface.co/hexgrad/Kokoro-82M) in a
   throwaway environment (its pins conflict with PersonaPlex's):
   `PYTHONPATH=src uv run --isolated --no-project --python 3.12 --with kokoro --with "torch>=2.6" --with pyyaml python scripts/render_tts.py scripts/interview_v1.yaml`
4. Modal: `modal setup`, then `modal secret create huggingface-secret HF_TOKEN=<token>`.

## Running

```
modal run modal_app.py::smoke          # equality, snapshot size, step time, memory
modal run modal_app.py::experiment     # the main experiment (resumes if preempted)
modal run modal_app.py::experiment --config experiments/age_sweep.yaml
modal run modal_app.py::experiment --config experiments/newproc.yaml
modal run modal_app.py::sweep          # the cap sweep, one call per cap
modal volume get duplexresume-data results ./results-modal
uv run duplexresume-exp summarize ./results-modal/results/main
```

## Limits

- **Scoring is heuristic.** Recall is a whole-word match of accepted phrasings in the
  model's text stream; repeats use a string-similarity threshold; re-greeting is a word
  list. Transcripts are spot-checked by hand.
- **The user track does not react.** It is a fixed recording, so the conversation cannot
  adapt to what the model says.
- **The text summary is a best case.** It comes from the script, not from what the model
  understood.
- **One machine.** A new process restores from the same container's local disk; moving a
  session to another machine is not measured.
- **Disk restore right after a save** may read from the operating system's page cache,
  so it can look faster than a cold read.
- **The last ~2 Opus frames** before a disconnect are not flushed; they fall in a silent
  reply window.
- **One session at a time**, as in PersonaPlex; no batching.
- **Past the training length.** PersonaPlex was trained on sequences of at most 2048
  frames (163.84 s; paper, Section 4). Disconnect points after that (180, 200 and 240 s)
  also test the model beyond what it was trained on, so a late drop in recall can come
  from length alone. Each mode is therefore compared with the `none` control (same
  conversation, no disconnect) at the same point, not on its own.
- **A voice the model has not heard.** The scripted user is rendered with Kokoro. The
  released checkpoint was trained on Chatterbox-generated and Fisher speech, so the user
  voice is out of distribution; this affects every mode alike.

## Related work (to read and verify before citing)

- PersonaPlex (Roy et al., 2026, arXiv 2602.06053) and Moshi (Défossez et al., 2024, arXiv
  2410.00037): the model and its pinned-prompt plus sliding-window memory. The paper
  reports strong recall of details given in the text prompt (Service-Duplex-Bench), which
  is why the `text` mode is a serious baseline here.
- Full-Duplex-Bench (Lin et al., 2025, arXiv 2503.04721) and PersonaPlex's
  Service-Duplex-Bench evaluate turn-taking, interruptions, naturalness and role
  adherence within one session. Neither measures what a model remembers across a
  dropped connection, which is what this project measures.
- Work on bounding the KV cache of real-time speech models with sink tokens, and on memory
  across sessions, found in the November 2026 literature search (Metronome, arXiv
  2607.02640; PERSIST, arXiv 2610.07725). Citations still to check.
- KV-cache reuse and offloading in text serving: vLLM prefix caching and KV offloading,
  LMCache.

## Cost

Estimated $25 to $40 of Modal credit in total (A100 40GB at about $2.10/h plus CPU and
memory). The actual cost will be read from Modal's usage page.

## Licences

Code: MIT. The PersonaPlex weights are under the NVIDIA Open Model License; they are
downloaded at run time and not redistributed here.
