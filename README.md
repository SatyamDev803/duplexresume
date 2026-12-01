# duplexresume

[![tests](https://github.com/SatyamDev803/duplexresume/actions/workflows/tests.yml/badge.svg)](https://github.com/SatyamDev803/duplexresume/actions/workflows/tests.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24713103.svg)](https://doi.org/10.5281/zenodo.24713103)

duplexresume saves the streaming state of a full-duplex speech model when a client
disconnects and restores it exactly when the same session reconnects. This repository
contains the implementation, the experiments that compare restore with text replay, and
the accompanying paper.

**Paper:** [Resuming a Full-Duplex Speech Language Model After a Dropped Connection: Exact
KV-Cache Restore, Text Replay, and a Hybrid](paper/duplexresume.pdf) (preprint,
December 2026). **Docs:** [projectDocs/](projectDocs/README.md).

## The problem

Full-duplex speech models listen and speak simultaneously. NVIDIA PersonaPlex 7B
([PersonaPlex (Roy et al., 2026)](projectDocs/10-references.md#personaplex);
[weights](https://huggingface.co/nvidia/personaplex-7b-v1)), a fine-tuned
[Moshi (Défossez et al., 2024)](projectDocs/10-references.md#moshi) model, holds the
conversation in the KV cache of a transformer over a sliding window of 80 ms audio frames.
When a connection is interrupted, a serving system that ties the session to the connection
loses this cache, and a simple recovery is to open a new session and place a text summary of the conversation in its prompt, in the manner of
summary-based dialogue memory ([Wang et al., 2023](projectDocs/10-references.md#recsum);
[MemGPT (Packer et al., 2023)](projectDocs/10-references.md#memgpt)). This resets the
model's dialogue state.

duplexresume instead saves the streaming state at the disconnect (in GPU memory, pinned host
memory or on disk) and copies it back into the running model when the same session
reconnects. A hybrid mode additionally splices a summary of the facts stated so far into the
restored cache's pinned prompt, so that facts that have left the attention window are kept.

## Results

The evaluation comprises 333 scripted interview sessions in seven experiments on NVIDIA A100
GPUs (Modal), all completed with 0 errors. The smoke test and the main, hybrid, new-process,
cross-machine and cap-sweep experiments ran on 40 GB cards, and the age sweep and the recap
ablation on 80 GB cards. The server logs span 21.0 GPU-hours, including 1.4 hours of the second
machine in the cross-machine experiment and excluding the smoke test and pilots. Full tables and
analysis are in [projectDocs/06-results.md](projectDocs/06-results.md).

| | Restore (GPU) | Text replay | Fresh session | Hybrid (GPU) |
|---|---|---|---|---|
| Output after restore matches the original | 20 of 20 steps (also CPU, disk; after the ring wraps, tested on pinned CPU only; float8 does not) | n/a | n/a | n/a |
| Disk restore in a new process or on another machine | token for token identical to a same-process disk restore (10 of 10 seed pairs each) | n/a | n/a | n/a |
| Median reconnect time | **31 ms** | 677 ms | 326 ms | 36 ms at 66 s (plain restore); 538 and 518 ms at 207 and 239 s |
| Greeted the user again | **0 of 154 runs** (all tiers, processes, machines and the hybrid) | 76 of 79 | 21 of 21 | **0 of 30** (included in the 154) |
| Recall of 5 early facts, drop at 66 to 207 s (10 seeds) | not significantly different from text replay (Holm-corrected p > 0.05) | not significantly different from restore | 0 | 0.40 at 66 s, **0.74** at 207 s |
| Recall of 5 early facts, drop at 239 s (10 seeds) | 0.08 (no drop: 0.10) | **0.56** (Holm-corrected p = 0.007 against restore) | 0 | **0.58** |
| Full-ring snapshot | 1183 MiB (648 MiB in float8) | n/a | n/a | 1183 MiB |

Findings:

- The streaming state can be saved and restored exactly under CUDA graph execution, from GPU,
  pinned host memory and disk. Restore reconnects about an order of magnitude faster than
  text replay. No restored session greeted the user again (0 of 154), whereas every fresh
  session and 76 of 79 text-replay sessions did, despite an explicit instruction not to.
- A disk snapshot survives the server process and can be restored on another machine. In a new
  process and on a second GPU machine, the model's text after the reconnect was identical token
  for token to that of a same-process disk restore of the same seed. A new process added about
  20 ms to the reconnect (257 and 426 ms against 235 and 404 ms). Moving the snapshot through
  shared network storage to another machine interrupted the session for a median of 17.4 and
  19.3 s from disconnect to handshake (the relocation ran inside the 5 s gap) at the two boundaries (66 and 207 s): 7.2 and 12.0 s to make the
  snapshot visible on the second machine, then a reconnect of 10.4 and 6.4 s. That is too slow
  for a seamless reconnect.
- Restore cannot recover information that the model itself has forgotten. With ten seeds per
  boundary, recall after restore did not differ significantly from text replay for disconnects
  up to 207 s, but at 239 s it fell to 0.08, close to an uninterrupted session (0.10), while
  text replay kept 0.56 (p = 0.001, Holm-corrected p = 0.007). In a five-seed ablation, removing
  the model's own recap of the facts from the script lowered recall after restore at 207 s from
  0.44 to 0.08 (uncorrected p = 0.024), which is consistent with the recap keeping the facts
  available. Against our stated prediction, recall after restore also fell at 146 s (0.64 to
  0.32), where the facts are still in the window, so the ablation does not isolate eviction as
  the cause.
- The two methods fail under complementary conditions, and the hybrid combines them. It restores
  the exact state and splices a summary of all facts stated so far into the pinned prompt. It
  recalled 0.74 at 207 s and 0.58 at 239 s, not significantly different from text replay, with
  no re-greeting in 30 sessions and a reconnect time of about 0.5 s.

## How it works

```
client ──ws──▶ server (aiohttp, PersonaPlex handler + session IDs)
                 │  on disconnect: capture streaming state ──▶ GPU | pinned CPU | disk
                 │  on reconnect:  copy state back in place (CUDA graphs keep their buffers)
                 │  hybrid:        also prefill a role + facts prompt and splice its prefix in
                 ▼
            PersonaPlex 7B (Mimi codec, 12.5 frames/s, 2048-position ring KV cache)
```

- [`src/duplexresume/server.py`](src/duplexresume/server.py): the chat server, based on
  PersonaPlex's own handler, with session IDs, a JSON event channel and save-on-disconnect.
- [`src/duplexresume/snapshot.py`](src/duplexresume/snapshot.py): capture and in-place
  restore through PersonaPlex's streaming-state API, with GPU, CPU, disk and float8 tiers.
- [`src/duplexresume/hybrid.py`](src/duplexresume/hybrid.py): the hybrid splice, which
  replaces the pinned prefix of a restored, wrapped ring KV cache with a new prompt's prefix.
- [`src/duplexresume/client.py`](src/duplexresume/client.py): plays a fixed, fictional
  interview in real time, disconnects at a turn boundary and reconnects in one of ten modes.
- [`src/duplexresume/experiment.py`](src/duplexresume/experiment.py): runs the experiment
  matrix, scores each run and resumes after preemption.
- [`src/duplexresume/standby.py`](src/duplexresume/standby.py): the request loop of the
  standby server on a second machine in the cross-machine experiment.
- [`modal_app.py`](modal_app.py): runs the server and client in one Modal GPU container, and a
  standby server in a second container for the cross-machine experiment.

Everything except the model runs in the test suite on a laptop, against fake modules built
on PersonaPlex's `StreamingModule` ([`tests/fakes.py`](tests/fakes.py)).

## Documentation

| Doc | What it covers |
|---|---|
| [01 Concepts](projectDocs/01-concepts.md) | Full-duplex models, Mimi frames, KV cache, ring window, CUDA graphs |
| [02 Architecture](projectDocs/02-architecture.md) | Components, data flow, the disconnect and reconnect sequence |
| [03 Protocol](projectDocs/03-protocol.md) | WebSocket messages, session IDs, events |
| [04 Snapshot and restore](projectDocs/04-snapshot-and-restore.md) | What is saved, tiers, exactness, sizes, the hybrid splice |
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
modal run modal_app.py::experiment --config experiments/hybrid.yaml --pace 1      # 30 runs
modal run modal_app.py::sweep                                            # cap sweep, 18 runs
modal run modal_app.py::talk --minutes 20                                # live chat in a browser
```

The other configurations in [`experiments/`](experiments/) (the remaining age-sweep seeds, the
recap ablation, the new-process and the cross-machine experiments) run the same way; see
[07 Reproduce](projectDocs/07-reproduce.md#6-run-on-modal).

Raw run records are in [`results-summary/`](results-summary/) (`runs.jsonl` per experiment,
smoke-test JSON). Audio and full transcripts are not included in the repository.

## Limitations

The study covers one model, one scripted interview and one synthetic user voice, which differs
from the speech the model was trained on, with ten seeds per condition in the age sweep and the
hybrid experiment and five or fewer elsewhere. Most recall differences before 207 s are within
noise, and only the primary comparison (text replay against restore at the five age-sweep
boundaries) is corrected for multiple testing. Recall is scored by keyword matching, which admits
false positives, and re-greeting is detected with a word list. The user track does not react to
the model, and the summaries used by text replay and the hybrid are taken from the script, which
favors both. Disconnects after about 154 s occur after the ring KV cache has wrapped, which
affects every mode, so modes are compared against the uninterrupted control at the same boundary.
The cross-machine experiment moved snapshots through network storage rather than directly between
machines, and its reconnects passed through a TLS tunnel, so its latency is an upper bound. The
hybrid ran in a separate experiment (40 GB cards) from the age-sweep modes it is compared with
(80 GB cards), and same-seed runs differ between experiments, so those comparisons include
run-to-run variation. Continuity is measured only by re-greeting. The recap ablation changes one
turn of the script, and the cap sweep could not test longer prompts, because the replay prompt of
this script never reached the smallest cap. Details:
[06 Results](projectDocs/06-results.md#10-limitations).

## Related work

Section VIII of the paper relates this work to full-duplex spoken dialogue models, KV cache
management, fault tolerance and migration in language-model serving, and long-context and
dialogue memory. The cited works are listed with links in
[projectDocs/10-references.md](projectDocs/10-references.md).

## Timeline

This line of work began in October 2026 in an LLM inference benchmarking project whose roadmap
combined KV cache measurement with real-time voice.

| Period | Milestone |
|---|---|
| October 2026 | Start of the inference benchmarking project from which this question arose |
| November 2026 | duplexresume designed and implemented; main experiment run |
| December 2026 | Age sweep; ten seeds per boundary; hybrid, recap ablation, new-process and cross-machine experiments; preprint draft and public repository |
| Future work | Direct snapshot transfer between machines, other models and scenarios, interactive users, and summaries written by a model rather than taken from the script |

## Citation

Author: Satyam Sharma, [ORCID 0009-0007-3603-2978](https://orcid.org/0009-0007-3603-2978).

```bibtex
@misc{sharma2026duplexresume,
  title  = {Resuming a Full-Duplex Speech Language Model After a Dropped Connection: Exact
            KV-Cache Restore, Text Replay, and a Hybrid},
  author = {Sharma, Satyam},
  year   = {2026},
  note   = {Preprint},
  doi    = {10.5281/zenodo.24713103},
  url    = {https://github.com/SatyamDev803/duplexresume}
}
```

## Licenses

Code: [MIT](LICENSE). Parts of the server and prompt code are adapted from NVIDIA
PersonaPlex (MIT); see [NOTICE](NOTICE). The PersonaPlex weights are under the
[NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/);
they are downloaded at run time and are not redistributed here.
