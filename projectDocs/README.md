# duplexresume documentation

These pages document the project, from the underlying concepts to the code. Readers new to
full-duplex speech models should read them in order; others can go directly to the relevant page.

| # | Page | Contents |
|---|---|---|
| 1 | [Concepts](01-concepts.md) | Full-duplex speech models, PersonaPlex and Moshi, Mimi frames, the KV cache as conversation memory, the ring KV cache and pinned prompt, and the role of CUDA graphs |
| 2 | [Architecture](02-architecture.md) | The components, the data flow between them, and the sequence of disconnect, gap and reconnect |
| 3 | [Protocol](03-protocol.md) | The WebSocket messages, query parameters, session IDs and JSON events, with examples |
| 4 | [Snapshot and restore](04-snapshot-and-restore.md) | The saved state, the GPU, CPU, disk and float8 tiers, in-place restore, snapshot sizes and timings |
| 5 | [Experiments](05-experiments.md) | The interview script, the reconnect modes, the disconnect schedule and the measures |
| 6 | [Results](06-results.md) | The result tables, the statistical analysis, the crossover between restore and text replay, and the limitations |
| 7 | [Reproduce](07-reproduce.md) | Setup, Modal, the commands for each experiment, and troubleshooting |
| 8 | [Code tour](08-code-tour.md) | Each module and test file, and where to make common changes |
| 9 | [FAQ and glossary](09-faq-and-glossary.md) | Answers to common questions, and definitions of the terms the project uses |
| 10 | [References](10-references.md) | The works cited in the paper |

The paper is [`../paper/duplexresume.pdf`](../paper/duplexresume.pdf), with its LaTeX source in the
same directory. Run records are in [`../results-summary/`](../results-summary/).

## Reading paths

- For the findings: the repository [README](../README.md), then [6 Results](06-results.md).
- For how restore works: [1 Concepts](01-concepts.md), then [4 Snapshot and restore](04-snapshot-and-restore.md).
- For running the experiments: [7 Reproduce](07-reproduce.md), then [5 Experiments](05-experiments.md).
- For changing the code: [2 Architecture](02-architecture.md), [8 Code tour](08-code-tour.md) and [3 Protocol](03-protocol.md).
- For related work: [10 References](10-references.md), which lists the literature cited throughout.
