# duplexresume documentation

These pages explain the project from first principles to the last line of code. Read them in
order if you are new to full-duplex speech models; jump to the one you need otherwise.

| # | Page | Read it to learn |
|---|---|---|
| 1 | [Concepts](01-concepts.md) | What a full-duplex speech model is, how PersonaPlex and Moshi work, Mimi frames, the KV cache as conversation memory, the ring window and pinned prompt, and why CUDA graphs matter |
| 2 | [Architecture](02-architecture.md) | The components, how data flows between them, and the drop, gap and reconnect sequence |
| 3 | [Protocol](03-protocol.md) | The WebSocket messages, query parameters, session IDs and JSON events, with examples |
| 4 | [Snapshot and restore](04-snapshot-and-restore.md) | Exactly what state is saved, the GPU, CPU, disk and float8 tiers, in-place restore, sizes and timings |
| 5 | [Experiments](05-experiments.md) | The interview script, the reconnect modes, the disconnect schedule and every metric |
| 6 | [Results](06-results.md) | All result tables, the statistics, the crossover, and the limitations |
| 7 | [Reproduce](07-reproduce.md) | Setup, Modal, every command, cost, and troubleshooting |
| 8 | [Code tour](08-code-tour.md) | Every module and test, and where to change what |
| 9 | [FAQ and glossary](09-faq-and-glossary.md) | Common questions with precise answers, and every term the project uses |

The paper is [`../paper/duplexresume.pdf`](../paper/duplexresume.pdf); its LaTeX source is next
to it. Run records are in [`../results-summary/`](../results-summary/).

## Reading paths

- **"What did you find?"** README, then [6 Results](06-results.md).
- **"How does the restore work?"** [1 Concepts](01-concepts.md), [4 Snapshot and restore](04-snapshot-and-restore.md).
- **"I want to run it."** [7 Reproduce](07-reproduce.md), then [5 Experiments](05-experiments.md).
- **"I want to change the code."** [2 Architecture](02-architecture.md), [8 Code tour](08-code-tour.md), [3 Protocol](03-protocol.md).
