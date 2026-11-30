# duplexresume

Keep a full-duplex voice conversation alive across a dropped connection, by saving the
speech model's exact state and writing it back on reconnect, and measure what that buys
against re-sending a text summary.

**Paper:** [Keeping a Full-Duplex Speech Model's Conversation Alive Across a Dropped
Connection: Exact State Restore versus Text Replay](paper/duplexresume.pdf) (preprint,
December 2026). **Docs:** [projectDocs/](projectDocs/README.md).

## The problem

Full-duplex speech models such as NVIDIA
[PersonaPlex 7B](https://huggingface.co/nvidia/personaplex-7b-v1) (built on Kyutai
[Moshi](https://github.com/kyutai-labs/moshi)) listen and speak at the same time. Their
whole memory of the conversation is the transformer's KV cache over a sliding window of
80 ms audio frames. When the connection drops, a serving stack usually throws that cache
away, starts a new session and re-sends a text summary in the prompt. The model then
greets the user again and the conversation restarts.

duplexresume saves the model's streaming state when the client disconnects (in GPU memory,
pinned CPU memory or on disk) and copies it back into the running model when the same
session reconnects.

## Results

140 scripted interview sessions on NVIDIA A100 GPUs (Modal; 40GB, and 80GB for the age sweep), 0 errors, $20.17 of GPU credit in
total. Full tables and analysis: [projectDocs/06-results.md](projectDocs/06-results.md).

| | Restore (GPU) | Text replay | Fresh session |
|---|---|---|---|
| Output after restore matches the original | 20 of 20 steps (also CPU, disk; float8 does not) | n/a | n/a |
| Median reconnect time | **31 ms** | 677 ms | 326 ms |
| Greeted the user again | **0 of 49 runs** (all tiers) | 35 of 35 | 21 of 21 |
| Recall of 5 early facts, drop at ~66 to 207 s | within noise of text replay | within noise of restore | 0 |
| Recall of 5 early facts, drop at 239 s | 0.08 (same as no drop) | **0.52** (p = 0.024) | 0 |
| Full-ring snapshot | 1183 MiB (648 MiB in float8) | n/a | n/a |

What it means:

- **Restore removes the restart.** It is exact, about 20 times faster than text replay, and
  the model continues mid-conversation instead of saying hello again, even though the
  replay prompt tells the model not to greet again.
- **Restore cannot bring back what the model itself forgot.** The ring cache holds about
  154 s of conversation after the pinned prompt. By the 239 s drop the early facts, and the
  model's own recap of them, have left the window, and an uninterrupted session forgets them
  too. Text replay re-sends them, so it wins there.
- **The two fail in opposite places,** which points to a hybrid: restore the state, and pin
  only the facts that have aged out of the window.

## How it works

```
client ──ws──▶ server (aiohttp, PersonaPlex handler + session IDs)
                 │  on disconnect: capture streaming state ──▶ GPU | pinned CPU | disk
                 │  on reconnect:  copy state back in place (CUDA graphs keep their buffers)
                 ▼
            PersonaPlex 7B (Mimi codec, 12.5 frames/s, 2048-position ring KV cache)
```

- [`src/duplexresume/server.py`](src/duplexresume/server.py): the chat server, based on
  PersonaPlex's own handler, plus session IDs, a JSON event channel and save-on-disconnect.
- [`src/duplexresume/snapshot.py`](src/duplexresume/snapshot.py): capture and in-place
  restore through PersonaPlex's streaming-state API, with GPU, CPU, disk and float8 tiers.
- [`src/duplexresume/client.py`](src/duplexresume/client.py): plays a fixed, fictional
  interview in real time, drops the connection at a turn boundary and reconnects in one of
  the modes.
- [`src/duplexresume/experiment.py`](src/duplexresume/experiment.py): runs the experiment
  matrix, scores each run and resumes after preemption.
- [`modal_app.py`](modal_app.py): runs the server and client in one Modal GPU container.

Everything except the model runs in the test suite on a laptop, against fake modules built
on PersonaPlex's `StreamingModule` ([`tests/fakes.py`](tests/fakes.py)).

## Documentation

| Doc | What it covers |
|---|---|
| [01 Concepts](projectDocs/01-concepts.md) | Full-duplex models, Mimi frames, KV cache, ring window, CUDA graphs |
| [02 Architecture](projectDocs/02-architecture.md) | Components, data flow, the drop and reconnect sequence |
| [03 Protocol](projectDocs/03-protocol.md) | WebSocket messages, session IDs, events |
| [04 Snapshot and restore](projectDocs/04-snapshot-and-restore.md) | What is saved, tiers, exactness, sizes |
| [05 Experiments](projectDocs/05-experiments.md) | Script, modes, disconnect schedule, metrics |
| [06 Results](projectDocs/06-results.md) | All tables, statistics, limits |
| [07 Reproduce](projectDocs/07-reproduce.md) | Setup, Modal, commands, cost, troubleshooting |
| [08 Code tour](projectDocs/08-code-tour.md) | Every module and test, where to change what |
| [09 FAQ and glossary](projectDocs/09-faq-and-glossary.md) | Common questions and every term |

## Quick start

```bash
uv sync --extra dev                       # Python 3.12
uv run pytest tests/test_snapshot.py      # one test file; no GPU needed
```

Running the model needs the NVIDIA Open Model License accepted on Hugging Face, a Modal
account and the rendered interview audio. See [07 Reproduce](projectDocs/07-reproduce.md).

```bash
modal run modal_app.py::smoke                                            # exactness, timing
modal run modal_app.py::experiment --pace 1                              # main, 50 runs
modal run modal_app.py::experiment --config experiments/age_sweep.yaml --pace 1   # 90 runs
modal run modal_app.py::talk --minutes 20                                # live chat in a browser
```

Raw run records are in [`results-summary/`](results-summary/) (`runs.jsonl` per experiment,
smoke-test JSON). Audio and full transcripts stay out of the repo.

## Limits

One model, one scripted interview, one synthetic user voice and five seeds per cell, so most
recall differences before 207 s are noise. Recall and re-greeting are scored by keyword
match, and recall depends strongly on how the question is worded. Disconnects past 164 s
also run the model past its training length. Moving a session to another machine,
restarting the server process during the gap and larger pinned prompts were planned but not
run within the budget. Details: [06 Results](projectDocs/06-results.md#10-limitations).

## Citation

```bibtex
@misc{sharma2026duplexresume,
  title  = {Keeping a Full-Duplex Speech Model's Conversation Alive Across a Dropped
            Connection: Exact State Restore versus Text Replay},
  author = {Sharma, Satyam},
  year   = {2026},
  note   = {Preprint},
  url    = {https://github.com/SatyamDev803/duplexresume}
}
```

## Licences

Code: [MIT](LICENSE). Parts of the server and prompt code are adapted from NVIDIA
PersonaPlex (MIT); see [NOTICE](NOTICE). The PersonaPlex weights are under the
[NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/);
they are downloaded at run time and never redistributed here.
