# duplexresume

duplexresume saves the streaming state of a full-duplex speech model when a client
disconnects and restores it exactly when the same session reconnects. This repository
contains the implementation, the experiments that compare restore with text replay, and
the accompanying paper.

**Paper:** [Keeping a Full-Duplex Speech Model's Conversation Alive Across a Dropped
Connection: Exact State Restore versus Text Replay](paper/duplexresume.pdf) (preprint,
December 2026). **Docs:** [projectDocs/](projectDocs/README.md).

## The problem

Full-duplex speech models listen and speak simultaneously. NVIDIA PersonaPlex 7B
([PersonaPlex (Roy et al., 2026)](projectDocs/10-references.md#personaplex);
[weights](https://huggingface.co/nvidia/personaplex-7b-v1)), a fine-tuned
[Moshi (Défossez et al., 2024)](projectDocs/10-references.md#moshi) model, holds the
conversation in the KV cache of a transformer over a sliding window of 80 ms audio frames.
When a connection is interrupted, serving systems typically discard this cache, open a new
session, and place a text summary of the conversation in its prompt, in the manner of
summary-based dialogue memory ([Wang et al., 2023](projectDocs/10-references.md#recsum);
[MemGPT (Packer et al., 2023)](projectDocs/10-references.md#memgpt)). This resets the
model's dialogue state.

duplexresume instead saves the streaming state at the disconnect (in GPU memory, pinned host
memory or on disk) and copies it back into the running model when the same session
reconnects.

## Results

The evaluation comprises 140 scripted interview sessions on NVIDIA A100 GPUs (Modal; 40 GB
cards, and 80 GB cards for the age sweep), all completed with 0 errors. The server logs of the two
experiments span 8.3 GPU-hours, excluding the smoke test and a pilot. Full tables and analysis are in
[projectDocs/06-results.md](projectDocs/06-results.md).

| | Restore (GPU) | Text replay | Fresh session |
|---|---|---|---|
| Output after restore matches the original | 20 of 20 steps (also CPU, disk; float8 does not) | n/a | n/a |
| Median reconnect time | **31 ms** | 677 ms | 326 ms |
| Greeted the user again | **0 of 49 runs** (all tiers) | 35 of 35 | 21 of 21 |
| Recall of 5 early facts, drop at ~66 to 207 s | no measurable difference from text replay | no measurable difference from restore | 0 |
| Recall of 5 early facts, drop at 239 s | 0.08 (same as no drop) | **0.52** (p = 0.024) | 0 |
| Full-ring snapshot | 1183 MiB (648 MiB in float8) | n/a | n/a |

Findings:

- The streaming state can be saved and restored exactly under CUDA graph execution, from GPU,
  pinned host memory and disk. Restore reconnects about an order of magnitude faster than
  text replay, and no restored session greeted the user again, whereas every text-replay and
  fresh session did, despite an explicit instruction not to.
- Restore cannot recover information that the model itself has forgotten. Recall after
  restore did not differ measurably from text replay for disconnects up to 207 s, but at
  239 s it fell to the level of an uninterrupted session. This is consistent with the facts,
  and the model's own recap of them, having left the sliding window of about 154 s; the
  explanation has not been tested directly.
- The two methods therefore fail under different conditions, which motivates a hybrid that
  restores the exact state and adds to the pinned prompt only the facts that have left the
  window. The hybrid has not yet been evaluated.

## How it works

```
client ──ws──▶ server (aiohttp, PersonaPlex handler + session IDs)
                 │  on disconnect: capture streaming state ──▶ GPU | pinned CPU | disk
                 │  on reconnect:  copy state back in place (CUDA graphs keep their buffers)
                 ▼
            PersonaPlex 7B (Mimi codec, 12.5 frames/s, 2048-position ring KV cache)
```

- [`src/duplexresume/server.py`](src/duplexresume/server.py): the chat server, based on
  PersonaPlex's own handler, with session IDs, a JSON event channel and save-on-disconnect.
- [`src/duplexresume/snapshot.py`](src/duplexresume/snapshot.py): capture and in-place
  restore through PersonaPlex's streaming-state API, with GPU, CPU, disk and float8 tiers.
- [`src/duplexresume/client.py`](src/duplexresume/client.py): plays a fixed, fictional
  interview in real time, disconnects at a turn boundary and reconnects in one of the modes.
- [`src/duplexresume/experiment.py`](src/duplexresume/experiment.py): runs the experiment
  matrix, scores each run and resumes after preemption.
- [`modal_app.py`](modal_app.py): runs the server and client in one Modal GPU container.

Everything except the model runs in the test suite on a laptop, against fake modules built
on PersonaPlex's `StreamingModule` ([`tests/fakes.py`](tests/fakes.py)).

## Documentation

| Doc | What it covers |
|---|---|
| [01 Concepts](projectDocs/01-concepts.md) | Full-duplex models, Mimi frames, KV cache, ring window, CUDA graphs |
| [02 Architecture](projectDocs/02-architecture.md) | Components, data flow, the disconnect and reconnect sequence |
| [03 Protocol](projectDocs/03-protocol.md) | WebSocket messages, session IDs, events |
| [04 Snapshot and restore](projectDocs/04-snapshot-and-restore.md) | What is saved, tiers, exactness, sizes |
| [05 Experiments](projectDocs/05-experiments.md) | Script, modes, disconnect schedule, metrics |
| [06 Results](projectDocs/06-results.md) | All tables, statistics, limitations |
| [07 Reproduce](projectDocs/07-reproduce.md) | Setup, Modal, commands, compute time, troubleshooting |
| [08 Code tour](projectDocs/08-code-tour.md) | Every module and test, where to change what |
| [09 FAQ and glossary](projectDocs/09-faq-and-glossary.md) | Common questions and every term |
| [10 References](projectDocs/10-references.md) | The works cited in the paper, with links |

## Quick start

```bash
uv sync --extra dev                       # Python 3.12
uv run pytest tests/test_snapshot.py      # one test file; no GPU needed
```

Running the model requires the NVIDIA Open Model License to be accepted on Hugging Face, a
Modal account and the rendered interview audio. See [07 Reproduce](projectDocs/07-reproduce.md).

```bash
modal run modal_app.py::smoke                                            # exactness, timing
modal run modal_app.py::experiment --pace 1                              # main, 50 runs
modal run modal_app.py::experiment --config experiments/age_sweep.yaml --pace 1   # 90 runs
modal run modal_app.py::talk --minutes 20                                # live chat in a browser
```

Raw run records are in [`results-summary/`](results-summary/) (`runs.jsonl` per experiment,
smoke-test JSON). Audio and full transcripts are not included in the repository.

## Limitations

The study covers one model, one scripted interview, one synthetic user voice and five seeds
per condition, so most recall differences before 207 s are within noise. Recall and
re-greeting are scored by keyword matching, and recall depends strongly on the wording of
the question. Disconnects after 164 s occur after the ring KV cache has wrapped. Moving a
session to another machine, restarting the server process during the gap, and larger pinned
prompts were not measured in this study. Details:
[06 Results](projectDocs/06-results.md#10-limitations).

## Related work

Section VIII of the paper relates this work to full-duplex spoken dialogue models, KV cache
management, fault tolerance and migration in language-model serving, and long-context and
dialogue memory. The cited works are listed with links in
[projectDocs/10-references.md](projectDocs/10-references.md).

## Timeline

This line of work began in October 2026 in an LLM inference benchmarking project whose roadmap
combined KV cache measurement with real-time voice, and it is ongoing.

| Period | Milestone |
|---|---|
| October 2026 | Start of the inference benchmarking project from which this question arose |
| November 2026 | duplexresume designed and implemented; main experiment run |
| December 2026 | Age sweep completed; preprint draft and public repository |
| Ongoing | Additional seeds at the late boundaries, restore into a new server process, and the hybrid of restore and text replay |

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

## Licenses

Code: [MIT](LICENSE). Parts of the server and prompt code are adapted from NVIDIA
PersonaPlex (MIT); see [NOTICE](NOTICE). The PersonaPlex weights are under the
[NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/);
they are downloaded at run time and are not redistributed here.
