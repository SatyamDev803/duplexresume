# 01. Concepts

duplexresume preserves a spoken conversation with NVIDIA PersonaPlex 7B across an interruption
of the client's network connection. This page introduces the background needed to read the
code and the paper: full-duplex dialogue models, the Mimi codec and the token streams it
produces, the two transformers of PersonaPlex, the KV cache that holds the model's memory of the
conversation, the ring KV cache with its pinned prompt and sliding window, and the constraint
that CUDA graphs place on restoring state. Numbers are taken from the installed PersonaPlex
source (`.venv/lib/python3.12/site-packages/moshi/`), from this repository's code, from the smoke
test results and from the paper ([`../paper/duplexresume.pdf`](../paper/duplexresume.pdf)).
Works from the literature are cited by author and year and listed in
[10-references.md](10-references.md). A glossary closes the page.

**Contents**

1. [Turn-based pipelines and full-duplex models](#1-turn-based-pipelines-and-full-duplex-models)
2. [Moshi and PersonaPlex](#2-moshi-and-personaplex)
3. [The Mimi codec: audio as 12.5 Hz frames](#3-the-mimi-codec-audio-as-125-hz-frames)
4. [Streams: text, the model's audio, the user's audio](#4-streams-text-the-models-audio-the-users-audio)
5. [The main transformer and the depth transformer](#5-the-main-transformer-and-the-depth-transformer)
6. [The KV cache as conversation memory](#6-the-kv-cache-as-conversation-memory)
7. [The 2048-position ring, the pinned prompt and the wrap](#7-the-2048-position-ring-the-pinned-prompt-and-the-wrap)
8. [CUDA graphs and why restore must be in place](#8-cuda-graphs-and-why-restore-must-be-in-place)
9. [Dropped connections and text replay](#9-dropped-connections-and-text-replay)
10. [Glossary](#10-glossary)

---

## 1. Turn-based pipelines and full-duplex models

Spoken dialogue systems have traditionally been built as a turn-based pipeline of three
components that operate in sequence:

1. speech recognition converts the user's completed utterance into text;
2. a text language model generates a reply;
3. speech synthesis renders the reply as audio.

An explicit turn-taking policy decides when the user has finished and the system may respond
([Skantze, 2021](10-references.md#skantze)). The pipeline's record of the conversation is a text
transcript held by the application, which survives a dropped connection and can be handed to a
new session.

A full-duplex model listens and speaks simultaneously, as participants in a telephone call do.
The protocol has no turns. At every frame the model consumes a segment of the user's audio and
emits a segment of its own, whether or not either party is speaking, so overlap, backchannels and
interruptions are modeled directly rather than scheduled. [dGSLM (Nguyen et al., 2023)](10-references.md#dgslm) modeled two-channel spoken dialogue
directly from audio; [Moshi (Défossez et al., 2024)](10-references.md#moshi),
[SyncLLM (Veluri et al., 2024)](10-references.md#syncllm),
[LSLM (Ma et al., 2024)](10-references.md#lslm) and
[PersonaPlex (Roy et al., 2026)](10-references.md#personaplex) are more recent examples, and
[Full-Duplex-Bench (Lin et al., 2025)](10-references.md#fdbench) evaluates their turn-taking
behavior. In Moshi and PersonaPlex the model advances one step per 80 ms codec frame, and its
memory of the conversation is the KV cache of a transformer over a bounded window of past frames
(paper, Section I).

The consequence for this project is that the state of a full-duplex conversation is not a
transcript held by the application but a large set of GPU tensors inside the model. Section 6
describes these tensors.

## 2. Moshi and PersonaPlex

Moshi, from Kyutai, introduced the full-duplex architecture used here together with the Mimi
audio codec ([Défossez et al., 2024](10-references.md#moshi)). PersonaPlex 7B (NVIDIA; Hugging Face
repository `nvidia/personaplex-7b-v1`) fine-tunes Moshi to follow a role specified by a text
prompt and a voice specified by a voice prompt
([Roy et al., 2026](10-references.md#personaplex); paper, Section II-A).

This repository pins PersonaPlex's Python package (`moshi-personaplex`) at commit `16419a2`
(`../pyproject.toml`). The package is still imported as `moshi`, and all statements below about
model internals refer to that installed source.

In the scripted experiment, the role prompt describes a fictional interviewer:

> You are Priya, a friendly technical interviewer at Northwind Robotics. You are interviewing
> a candidate for a backend engineer role. Ask one question at a time, keep each reply short,
> and build on what the candidate has already told you.

The voice prompt is NVIDIA's `NATF2.pt` (`../scripts/interview_v1.yaml`). The candidate, Arjun
Mehta, is also fictional.

## 3. The Mimi codec: audio as 12.5 Hz frames

A language model operates on discrete tokens rather than waveforms. Mimi is a neural audio codec
that converts audio to tokens and back; it is a residual vector-quantized codec in the line of
[SoundStream (Zeghidour et al., 2022)](10-references.md#soundstream).

| Property | Value | Where it comes from |
|---|---|---|
| Sample rate | 24 000 Hz | `SAMPLE_RATE` in `moshi/models/loaders.py` |
| Frame rate | 12.5 frames per second | `FRAME_RATE` in `loaders.py` |
| Frame length | 80 ms = 1920 samples | `ModelBundle.frame_size` in `../src/duplexresume/bundle.py` |
| Codebooks used per frame | 8 | `model.set_num_codebooks(8)` in `get_mimi` |
| Values per codebook | 2048 | `bins` in `_quantizer_kwargs` |

Each 80 ms of audio is therefore represented by 8 integers between 0 and 2047. The first
codebook is quantized separately from the other seven (Mimi uses a
`SplitResidualVectorQuantizer`), which is also why it receives a different delay in the language
model (Section 4).

Mimi is itself a streaming model. Its encoder and decoder are causal convolution stacks (SEANet)
combined with small transformers (8 layers, 8 heads, model width 512, attention context 250
steps; `_transformer_kwargs` in `loaders.py`). The convolution layers retain leftover samples
between calls, and the small transformers hold their own KV caches. Mimi therefore has streaming
state of its own, which a snapshot must include alongside the language model's state. Section 2
of [04-snapshot-and-restore.md](04-snapshot-and-restore.md) lists what is saved.

The server holds two Mimi instances, `mimi` and `other_mimi`, and passes every frame through both
(`../src/duplexresume/server.py`, `_step`). A code comment states that this mirrors PersonaPlex's
own server; the repository does not document what PersonaPlex uses the second instance for. Both
are saved and restored.

## 4. Streams: text, the model's audio, the user's audio

At every frame the language model reads and predicts 17 parallel token streams (`delays` in
`loaders.py` has 17 entries; `LMModel.num_codebooks` is `n_q + 1` with `n_q = 16`):

| Index | Stream | Produced by |
|---|---|---|
| 0 | Text | The model (its "inner monologue", the words it is speaking) |
| 1 to 8 | The model's own audio, 8 Mimi codebooks | The model |
| 9 to 16 | The user's audio, 8 Mimi codebooks | Mimi, from the microphone |

The layout is visible in the server: after a step, `tokens[:, 1:9]` is decoded by Mimi into the
model's voice, and `tokens[0, 0, 0]` is the text token (`server.py`, `_step`). The user's codes
enter as `input_tokens` (`lm_gen.step(codes)`), and `LMGen.prepare_step_input` writes them into
stream indexes `8 + 1 + q`.

Two further details are used later in the documentation. The text vocabulary is a 32 000-entry
SentencePiece model (`tokenizer_spm_32k_3.model`). Most frames carry a padding token, because
speech is slower than text, and the server forwards a text piece to the client only when the token
is not 0 or 3 (`server.py`, `_step`; id 3 is `existing_text_padding_id` in `loaders.py`). This text
stream is what the experiments score (see [05-experiments.md](05-experiments.md)).

The streams are also offset in time. The `delays` list is `[0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1, ...]`:
the text stream and the first codebook of each audio stream are not delayed, and the other seven
codebooks are delayed by one frame. LMGen keeps a small token buffer for this purpose
(`_LMGenState.cache`, shape `[batch, 17, max_delay + 3]`), and that buffer is part of the saved
state.

## 5. The main transformer and the depth transformer

PersonaPlex predicts the 17 tokens of a frame with two stacked transformers.

The main (temporal) transformer runs once per frame. It reads the previous frame's 17 tokens,
embedded and summed, and attends over the history of frames. Its configuration (`_lm_kwargs` in
`loaders.py`) is 32 layers, 32 attention heads, width 4096, RoPE positions, an attention context
of 2048 frames, and weights in bfloat16. Its output also provides the logits of the text token.

The depth transformer (depformer) runs within a single frame. Given the main transformer's output
and the text token, it produces the audio codebooks one after another in 16 sub-steps, one per
audio codebook (`dep_q` is set to 16 in `get_moshi_lm`). It is small: 6 layers, width 1024, 16
heads, with separate weights per sub-step. For the user's codebooks, the real tokens from the
microphone replace the depformer's predictions (`depformer_step` uses
`torch.where(audio_provided, audio_tokens, next_token)`).

The depformer keeps no state between frames, which matters for snapshots. `depformer_step` opens
`lm_model.depformer.streaming(B)` at the start of each frame and closes it at the end, and the
depformer is excluded from the parent's streaming state
(`self.depformer.set_streaming_propagate(False)` in `LMModel.__init__`). There is consequently
nothing of the depformer to save, as the paper also states (Section III-A).

Tokens are sampled rather than chosen greedily. LMGen's defaults, which this repository does not
change (`../src/duplexresume/models.py`), are temperature 0.8 and top-k 250 for audio, and
temperature 0.7 and top-k 25 for text. Sampling draws from PyTorch's random number generator,
which is why the snapshot also records the RNG state (see
[04-snapshot-and-restore.md](04-snapshot-and-restore.md#7-rng-state)).

## 6. The KV cache as conversation memory

A transformer layer computes a key and a value vector for each position. To produce the next
output, the layer compares the query of the new position against the keys of all earlier
positions and forms a weighted sum of their values. An autoregressive model that generates one
position at a time would otherwise recompute the keys and values of the whole history at every
step, so it stores them in a KV cache. In text language models this cache dominates the memory
footprint of inference ([Pope et al., 2023](10-references.md#pope)), and serving systems manage
it explicitly, for example in fixed-size blocks
([PagedAttention / vLLM (Kwon et al., 2023)](10-references.md#vllm)).

In a full-duplex model each position is one 80 ms frame. At every frame the main transformer
appends one key and one value per layer and head, and attends over everything cached. In
PersonaPlex each attention layer's cache is a single tensor:

```
cache: [2, batch, heads, capacity, head_dim]   # 2 = keys and values
       [2, 1,     32,    2048,     128     ]   # main transformer, bfloat16
```

(`RingKVCache` and `PinnedRingKVCache` in `moshi/modules/transformer.py`; head_dim is
4096 / 32.)

The model keeps no other record of the conversation. There is no transcript; what the candidate
said 40 seconds earlier exists only as keys and values in these caches. If the caches are
discarded, the model retains nothing of the conversation, and if they are kept, it can continue
from the frame at which it stopped. This differs from text serving, where a lost cache can be
recomputed from the text history at some cost in time. The state of a full-duplex model depends
on the complete audio history and on the model's own sampled outputs, so a text history cannot
reconstruct it (paper, Section VIII-B).

Saving a conversation therefore means saving between a few hundred megabytes and about a
gigabyte of GPU tensors. An estimate from the shapes above (derived from the configuration, not
measured): one frame adds 2 × 32 heads × 128 × 2 bytes = 16 KiB per layer, or 512 KiB across 32
layers, so a full 2048-frame cache occupies 1 GiB. The smoke test measured the complete streaming
state of all three modules at 1183 MiB (`full_state_mib` in
`../results-summary/smoke/graphs.json`), which is consistent with that 1 GiB plus the pinned-key
copy (Section 7) and Mimi's state.

## 7. The 2048-position ring, the pinned prompt and the wrap

### A fixed-capacity ring

The main transformer's cache has a fixed capacity of 2048 frames (`context: 2048`), or
2048 × 80 ms = 163.84 s (paper, Section II-A).

The cache does not grow. It is a ring buffer in which frame *i* is written to slot
*i mod capacity*, and a counter, `end_offset`, records how many frames have been written. Before
the ring is full, slots at or after `end_offset` hold no data and are masked out of attention
(their position is set to -1). Once the ring is full, each new frame overwrites the oldest one.
Memory and compute per step therefore remain constant, and the oldest content is lost.

### The pinned system prompt

Before the conversation begins, PersonaPlex feeds the model its system prompt as ordinary
frames:

1. the voice prompt (a few seconds of the target voice, or precomputed embeddings from a `.pt`
   file such as `NATF2.pt`);
2. half a second of silence (6 frames: `audio_silence_frame_cnt = int(0.5 * 12.5)` in
   `models.py`);
3. the text prompt (the role), one text token per frame, wrapped as `<system> ... <system>`
   (`wrap_with_system_tags` in `../src/duplexresume/prompt.py`);
4. another 6 frames of silence.

This repository computes the prompt length as `round(12.5 × voice seconds) + text tokens + 11`
frames (`prompt_frames` in `prompt.py`, "PersonaPlex README formula"). In the experiments the
prompt occupied 121 frames, as reported by the cache itself (`pinned_frames_before` in the hybrid
run records; paper, Section II-A).

In a plain ring, the system prompt would be overwritten after 2048 frames and the model would
lose its role. PersonaPlex prevents this with a pinned ring, `PinnedRingKVCache`, which this
repository enables with `pin_system_prompt=True` and `prefill_system_prompt=True` in `models.py`.
Retaining the first positions of the cache in this way is similar to the attention sinks of
[StreamingLLM (Xiao et al., 2024)](10-references.md#streamingllm), and the remaining positions
form a sliding window in the sense of
[Longformer (Beltagy et al., 2020)](10-references.md#longformer). The mechanism works as follows.

- After the prompt has been written, `pin(n)` marks the first *n* slots as pinned and keeps a copy
  of their keys (`pinned_keys`).
- Slots `[0, n)` are never overwritten. Slots `[n, 2048)` form a smaller ring of `2048 - n` slots
  that slides: the entry for absolute position *p* ≥ *n* is stored in slot
  *n* + (*p* − *n*) mod (2048 − *n*) (paper, Section III-C, equation (3)).
- Once the ring has wrapped, the pinned keys are re-encoded at every step with a RoPE rotation so
  that the prompt always sits immediately before the oldest remaining frame. Every pinned key thus
  stays within 2047 positions of the newest query, inside the range seen in training (docstring of
  `PinnedRingKVCache`).
- The pinned prefix has a hard cap, `max_pinned_frames` (default 512; CLI flag
  `--max-pinned-frames`). The per-step cost of the re-encoding scales with this cap rather than
  with the actual prompt length, because CUDA graphs require static shapes. A prompt longer than
  the cap fails with an error that the server reports as `prompt_too_long`
  ([03-protocol.md](03-protocol.md#6-error-cases)).

The sliding window is therefore `2048 - n` frames. With 121 pinned frames it spans
(2048 − 121) / 12.5 ≈ 154 s, the most recent 154 s of conversation (paper, Section II-A).

### The wrap

The ring wraps when the total number of frames written, prompt included, reaches the capacity and
the next frame must overwrite an existing slot. Before the wrap, the cache holds the whole
conversation so far, and only slots `[0, end_offset)` contain data, so a snapshot need store only
those slots ([04-snapshot-and-restore.md](04-snapshot-and-restore.md#3-saving-only-the-filled-slots)).
After the wrap, the oldest conversation frames are gone, both from the model and from any snapshot
taken later, and every slot contains data, so a snapshot has its full size.

The timeline below applies to the experiment's interview with 121 pinned frames, so the ring
first wraps about 154 s into the conversation:

```
conversation time (s)   0 ........ 44 .............. 154 ......... ~198 ......... 239
frames in ring          121 ...... ~670 ............ 2048 (wrap) ...............
what is in memory       prompt + everything said     prompt + last ~154 s only
                                                      the candidate's facts (said by 44 s)
                                                      have left by about 198 s
```

The estimate of about 198 s follows from equation (1) of the paper,
t_evict(τ) = τ + (W − P)/f, and is discussed in Section VI-A and shown in Fig. 3. Because restore
reproduces the state of the uninterrupted session, a restored session can recall only what that
session still holds. In the original script the model restates the facts itself at about 71 to
83 s, which keeps them attendable until about 225 to 237 s, and recall after restore falls only at
the 238.5 s boundary. A recap ablation, in which the candidate no longer asks for that recap,
tested this explanation: recall after restore at 206.4 s then fell from 0.44 to 0.08 (five
seeds, uncorrected p = 0.024; paper, Section V-F), which is consistent with it. Against the
prediction made before the run, recall after restore also fell at 145.9 s (0.64 to 0.32), where
the facts are still in the window, so the ablation does not isolate eviction as the cause. What a
restored session remembers seems to depend on what the conversation most recently restated, not
only on when the facts were first stated. The results are summarized in [06-results.md](06-results.md).

### Replacing the pinned prompt of a restored cache

The hybrid mode uses the pinned prefix to carry facts that have left the window. On reconnect it
prefills a new system prompt (the role followed by a summary of the facts stated so far), copies
each layer's new pinned prefix, restores the snapshot and splices the new prefix into the
restored cache in place. A longer prefix of *n'* > *n* frames drops the oldest *n'* − *n* ring
entries and moves every remaining entry to the slot that the new pinned length expects. In the
experiments the prefix grew from 121 to 158 frames, so 37 frames (3.0 s) of the oldest context
were discarded. Before the ring has wrapped nothing has been evicted, and the hybrid reduces to a
plain restore (paper, Section III-C). The mechanism is described in
[04-snapshot-and-restore.md](04-snapshot-and-restore.md#hybrid-restore-splicing-a-new-pinned-prefix).

## 8. CUDA graphs and why restore must be in place

A model step launches hundreds of small GPU kernels, and launching them individually from Python
costs CPU time on every call. A CUDA graph records the sequence of kernel launches once, together
with the memory addresses each kernel reads and writes, and then replays the sequence with a
single call.

PersonaPlex wraps its frequently executed paths in `CUDAGraphed` (`moshi/utils/compile.py`).
`LMGen` graphs the main transformer step, the embeddings step and the depformer step, and Mimi
graphs its encoder and decoder transformers. On the first call or calls the function runs
normally; the graph is then captured, and every later call copies its inputs into fixed buffers
and replays. Setting `NO_CUDA_GRAPH=1` disables this.

Whether the model keeps pace with real time depends on these graphs. Each frame represents 80 ms
of audio, so a step must complete in less than 80 ms. The smoke test measured the following on
the A100 40GB (`../results-summary/smoke/graphs.json` and `no-graphs.json`):

| | Step p50 | Step p95 | Steps over 80 ms |
|---|---|---|---|
| CUDA graphs on | 57.6 ms | 62.2 ms | 3 |
| CUDA graphs off | 318.0 ms | 373.0 ms | 4520 |

Real-time operation therefore requires CUDA graphs, and graphs impose a constraint on restore. A
replayed graph reads and writes the memory with which it was recorded; the KV caches, offsets and
token buffers live at fixed GPU addresses captured in the graph. If a restore created new tensors
and pointed the model at them (`set_streaming_state`), the graph would continue to read the old
addresses and the model would proceed from stale state without any error. The restore must instead
copy the saved values into the existing tensors (`tensor.copy_(saved)`). PersonaPlex provides this
as `StreamingModule.set_streaming_state_inplace`, which this repository uses
(`../src/duplexresume/snapshot.py`, `restore`). The paper states the same constraint in Section
II-B.

## 9. Dropped connections and text replay

A voice session runs over a long-lived network connection, here a WebSocket. Such connections
are interrupted in ordinary use, for example when a mobile client changes networks, a laptop
suspends, or a load balancer recycles a worker (paper, Section I).

A serving system that couples the session to the connection loses the model's state when the
connection ends. The prevailing remedy, described in the README and the paper, is to start a new
session with a fresh model state and to insert a text summary of the earlier conversation into its
system prompt. This is a form of summary-based dialogue memory, as in recursive summarization
([Wang et al., 2023](10-references.md#recsum)) and
[MemGPT (Packer et al., 2023)](10-references.md#memgpt). It is inexpensive and survives any
failure, including a move to a different machine, but it resets the model's dialogue state. In
this project's runs every fresh session (21 of 21) and 76 of 79 text-replay sessions greeted the
user again, although the replay prompt contains the instruction "Continue the interview; do not
greet again." No restored session did (0 of 154) (paper, Section V-D; prompt text from
`build_resume_prompt` in `prompt.py`).

duplexresume implements the alternative: it saves the exact streaming state when the connection
drops and writes it back when the same session reconnects. Text-serving systems already retain,
reload and transfer KV caches, to reuse prompts across requests
([Kwon et al., 2023](10-references.md#vllm); [SGLang (Zheng et al., 2024)](10-references.md#sglang);
[Prompt Cache (Gim et al., 2024)](10-references.md#promptcache);
[CachedAttention (Gao et al., 2024)](10-references.md#cachedattention)), to move requests between
instances ([Llumnix (Sun et al., 2024)](10-references.md#llumnix);
[DistServe (Zhong et al., 2024)](10-references.md#distserve);
[Mooncake (Qin et al., 2024)](10-references.md#mooncake)), and to recover from failures
([DéjàVu (Strati et al., 2024)](10-references.md#dejavu)). In those systems the cache is an
optimization; here it is the only record of the dialogue.

The two recoveries fail under complementary conditions. Restore keeps the dialogue state but
cannot recover facts that have left the attention window; text replay keeps the facts but resets
the dialogue. The hybrid combines them: it restores the exact state and splices a fact summary
into the pinned prompt (Section 7). In the experiments its recall did not differ significantly from text replay after
the window had wrapped, without any re-greeting, at a reconnect cost of about 0.5 s (paper,
Sections V-G and VI-B).

In this repository, text replay is the `text` mode, restore is the set of `restore-*` modes, and
the hybrid is the `hybrid-gpu` mode ([05-experiments.md](05-experiments.md)). The server's implementation is described in
[02-architecture.md](02-architecture.md), the wire protocol in [03-protocol.md](03-protocol.md),
and the snapshot in [04-snapshot-and-restore.md](04-snapshot-and-restore.md).

## 10. Glossary

| Term | Meaning in this project |
|---|---|
| **Full-duplex** | The model listens and speaks simultaneously, one 80 ms frame at a time, with no turns. |
| **Turn-based pipeline** | Speech recognition, a text model and speech synthesis operating in sequence. Its record of the conversation is a transcript. |
| **Moshi** | Kyutai's full-duplex speech-text model and the base of PersonaPlex. |
| **PersonaPlex 7B** | NVIDIA's fine-tune of Moshi that follows a text role and a voice prompt. Package `moshi-personaplex` at commit `16419a2`. |
| **Mimi** | The neural audio codec: 24 kHz audio to 8 tokens per 80 ms frame and back. It is a streaming model and has state. |
| **Frame** | 80 ms of audio, 1920 samples at 24 kHz. The model takes one step per frame, 12.5 per second. |
| **Codebook** | One of Mimi's 8 token positions per frame; values 0 to 2047. |
| **Text stream** | Stream 0: the words the model is speaking, mostly padding. Forwarded to clients as kind `0x02`. |
| **Main transformer** | 32-layer, width-4096 transformer that steps once per frame and attends over up to 2048 frames. |
| **Depth transformer (depformer)** | Small 6-layer transformer that produces the 16 audio codebooks within one frame. No state between frames. |
| **KV cache** | Stored keys and values of past frames, per layer. For this model it is the only memory of the conversation. |
| **Ring KV cache** | A fixed-capacity KV cache written at slot `frame mod capacity`. Unwritten slots are masked. |
| **Capacity / context** | 2048 frames = 163.84 s for the main transformer; 250 steps for Mimi's transformers. |
| **System prompt** | Voice prompt, silence, text role and silence, fed as frames before the conversation. 121 frames in the experiments. |
| **Pinned prompt** | The system prompt's slots, retained for the whole session by `PinnedRingKVCache`; capped by `--max-pinned-frames` (default 512). |
| **Sliding window** | The non-pinned part of the ring, `2048 - n` frames (about 154 s with 121 pinned frames). |
| **Wrap** | The point at which the ring is full and new frames begin to overwrite the oldest. After it, the oldest conversation is gone. |
| **`end_offset`** | A ring cache's count of frames written; slots `[0, end_offset)` are valid before the wrap. |
| **Streaming state** | Everything a `StreamingModule` keeps between steps: KV caches, offsets, convolution leftovers, token buffers. |
| **CUDA graph** | A recorded sequence of GPU kernels replayed in one call, reading and writing fixed memory addresses. |
| **In-place restore** | Copying saved values into the existing state tensors, so that CUDA graphs see them. |
| **Sampling / RNG** | Tokens are drawn at random (temperature, top-k), so outputs depend on the state of the random number generator. |
| **Fresh session** | A new session started with the original system prompt and no information from the earlier one. The `fresh` mode. |
| **Text replay** | A new session whose prompt adds a summary of the earlier conversation. The `text` mode. |
| **Restore** | Saving the streaming state on disconnect and writing it back on reconnect. The `restore-*` modes. |
| **Hybrid** | Restore followed by splicing a new pinned prefix, built from the role and a summary of all facts stated so far, into the restored cache. Applies only after the ring has wrapped. The `hybrid-gpu` mode. |
