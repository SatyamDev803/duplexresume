# 01. Concepts: what you need to know before reading the code

duplexresume keeps a voice conversation with NVIDIA PersonaPlex 7B alive when the client's
network connection drops. To see why that is hard, and why the project does it the way it
does, you need a handful of ideas from speech models and GPU serving: what a full-duplex
model is, how PersonaPlex turns audio into tokens 12.5 times a second, why its KV cache *is*
its memory of the conversation, how that cache is a fixed-size ring with a pinned system
prompt, and why CUDA graphs force any restore to copy data into existing GPU buffers. This
document explains each idea from first principles, with numbers taken from the installed
PersonaPlex code (`.venv/lib/python3.12/site-packages/moshi/`), this repo's code, the smoke
test results and the paper. A glossary recap closes the document.

**Contents**

1. [Turn-based pipelines and full-duplex models](#1-turn-based-pipelines-and-full-duplex-models)
2. [Moshi and PersonaPlex](#2-moshi-and-personaplex)
3. [The Mimi codec: audio as 12.5 Hz frames](#3-the-mimi-codec-audio-as-125-hz-frames)
4. [Streams: text, the model's audio, the user's audio](#4-streams-text-the-models-audio-the-users-audio)
5. [The main transformer and the depth transformer](#5-the-main-transformer-and-the-depth-transformer)
6. [The KV cache is the conversation memory](#6-the-kv-cache-is-the-conversation-memory)
7. [The 2048-position ring, the pinned prompt and the wrap](#7-the-2048-position-ring-the-pinned-prompt-and-the-wrap)
8. [CUDA graphs and why restore must be in place](#8-cuda-graphs-and-why-restore-must-be-in-place)
9. [Why connections drop, and what services usually do](#9-why-connections-drop-and-what-services-usually-do)
10. [Glossary recap](#10-glossary-recap)

---

## 1. Turn-based pipelines and full-duplex models

Most voice assistants are built as a **turn-based pipeline**. Three separate systems take
turns:

1. speech recognition turns the user's finished utterance into text;
2. a text language model writes a reply;
3. text-to-speech reads the reply aloud.

The pipeline waits for the user to stop talking before it starts. Its "memory" of the
conversation is a text transcript, which the application owns and can store anywhere. If the
connection drops, the transcript is still there, and a new session can pick it up.

A **full-duplex** model works differently. It listens and speaks *at the same time*, the way
people do on a phone call. There are no turns in the protocol. Every 80 ms the model takes in
a slice of the user's audio and puts out a slice of its own audio, whether anyone is talking
or not. It can interrupt, back-channel ("mm-hm") or stay silent, all decided frame by frame.
The paper puts it this way: such models "consume and produce audio frames continuously, 12.5
per second, and their memory of the conversation is the KV cache of a transformer over a
window of those frames" ([paper](../paper/duplexresume.pdf), Section 1).

That last clause is the whole reason this project exists. In a full-duplex model the
conversation's state is not a transcript the application holds. It is a large set of GPU
tensors inside the model. Section 6 explains why.

## 2. Moshi and PersonaPlex

**Moshi** (Kyutai, arXiv 2410.00037) introduced the full-duplex architecture used here and
the **Mimi** audio codec it runs on. **PersonaPlex 7B** (NVIDIA, Hugging Face repo
`nvidia/personaplex-7b-v1`) fine-tunes Moshi so that it follows a **role** given as a text
prompt and speaks in a **voice** given as a voice prompt (paper, Section 2.1).

This repo pins PersonaPlex's Python package (`moshi-personaplex`) at commit `16419a2`
(`../pyproject.toml`). The package is still imported as `moshi`. Everything below about model
internals comes from that installed source.

In this project's scripted experiment, the role prompt is a fictional interviewer:

> You are Priya, a friendly technical interviewer at Northwind Robotics. You are interviewing
> a candidate for a backend engineer role. Ask one question at a time, keep each reply short,
> and build on what the candidate has already told you.

and the voice prompt is NVIDIA's `NATF2.pt` (`../scripts/interview_v1.yaml`). The candidate,
Arjun Mehta, is also fictional.

## 3. The Mimi codec: audio as 12.5 Hz frames

A language model works on tokens, not waveforms. **Mimi** is a neural audio codec that turns
audio into tokens and back.

| Property | Value | Where it comes from |
|---|---|---|
| Sample rate | 24 000 Hz | `SAMPLE_RATE` in `moshi/models/loaders.py` |
| Frame rate | 12.5 frames per second | `FRAME_RATE` in `loaders.py` |
| Frame length | 80 ms = 1920 samples | `ModelBundle.frame_size` in `../src/duplexresume/bundle.py` |
| Codebooks used per frame | 8 | `model.set_num_codebooks(8)` in `get_mimi` |
| Values per codebook | 2048 | `bins` in `_quantizer_kwargs` |

So each 80 ms of audio becomes **8 integers**, each between 0 and 2047. The first codebook
is quantized separately from the other seven (Mimi uses a `SplitResidualVectorQuantizer`),
which is also why it gets a different delay in the language model (Section 4).

Mimi is itself a **streaming** model. Its encoder and decoder are causal convolution stacks
(SEANet) plus small transformers (8 layers, 8 heads, model width 512, attention context 250
steps; `_transformer_kwargs` in `loaders.py`). The convolution layers keep a little leftover
audio between calls, and the small transformers keep their own KV caches. That means Mimi
has state too, and a snapshot must save it along with the language model's state. Section
2 of [04-snapshot-and-restore.md](04-snapshot-and-restore.md) lists what is saved.

The server holds **two** Mimi instances, `mimi` and `other_mimi`, and runs every frame
through both (`../src/duplexresume/server.py`, `_step`). The code comment says this mirrors
PersonaPlex's own server; the repo does not document what PersonaPlex uses the second copy
for. Both are saved and restored.

## 4. Streams: text, the model's audio, the user's audio

At every frame the language model sees and predicts **17 parallel token streams**
(`delays` in `loaders.py` has 17 entries; `LMModel.num_codebooks` is `n_q + 1` with
`n_q = 16`):

| Index | Stream | Who produces it |
|---|---|---|
| 0 | Text | The model (its "inner monologue": the words it is saying) |
| 1 to 8 | The model's own audio, 8 Mimi codebooks | The model |
| 9 to 16 | The user's audio, 8 Mimi codebooks | Mimi, from the microphone |

You can see this layout in the server: after a step, `tokens[:, 1:9]` is decoded by Mimi
into the model's voice, and `tokens[0, 0, 0]` is the text token
(`server.py`, `_step`). The user's codes go in as `input_tokens` (`lm_gen.step(codes)`), and
`LMGen.prepare_step_input` writes them into stream indexes `8 + 1 + q`.

Two details matter later:

- **Text tokens.** The text vocabulary is a 32 000-entry SentencePiece model
  (`tokenizer_spm_32k_3.model`). Most frames carry a padding token, because speech is slower
  than text. The server forwards a text piece to the client only when the token is not 0 or
  3 (`server.py`, `_step`; id 3 is `existing_text_padding_id` in `loaders.py`). The text
  stream is how this project scores what the model said (see
  [05-experiments.md](05-experiments.md)).
- **Delays.** The `delays` list is `[0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1, ...]`: the text stream and
  the first codebook of each audio stream are not delayed, the other seven codebooks are
  delayed by one frame. LMGen keeps a small token buffer to handle this
  (`_LMGenState.cache`, shape `[batch, 17, max_delay + 3]`). That buffer is part of the
  saved state.

## 5. The main transformer and the depth transformer

PersonaPlex predicts 17 tokens per frame with two transformers stacked on top of each other.

**The main ("temporal") transformer** runs once per frame. It reads the previous frame's 17
tokens (embedded and summed) and attends over the history of frames. Its configuration
(`_lm_kwargs` in `loaders.py`): 32 layers, 32 attention heads, width 4096, RoPE positions,
**attention context 2048 frames**, weights in bfloat16. Its output also gives the text
token's logits.

**The depth transformer ("depformer")** runs *inside* one frame. Given the main transformer's
output and the text token, it produces the audio codebooks one after another: 16 sub-steps,
one per audio codebook (`dep_q` is set to 16 in `get_moshi_lm`). It is small: 6 layers, width
1024, 16 heads, separate weights per sub-step. For the user's codebooks the real tokens from
the microphone replace the depformer's guesses (`depformer_step` uses
`torch.where(audio_provided, audio_tokens, next_token)`).

One fact about the depformer matters for snapshots: **it keeps no state between frames.**
`depformer_step` opens `lm_model.depformer.streaming(B)` at the start of each frame and closes
it at the end, and the depformer is excluded from the parent's streaming state
(`self.depformer.set_streaming_propagate(False)` in `LMModel.__init__`). So there is nothing
of the depformer to save. (The paper's Section 3.1 lists "the state of the depth transformer"
among the captured state; the code shows that state is empty between frames.)

Tokens are **sampled**, not chosen greedily. LMGen's defaults, which this repo does not
change (`../src/duplexresume/models.py`), are temperature 0.8 and top-k 250 for audio, and
temperature 0.7 and top-k 25 for text. Sampling draws from PyTorch's random number
generator, which is why the snapshot also records RNG state (see
[04-snapshot-and-restore.md](04-snapshot-and-restore.md#7-rng-state)).

## 6. The KV cache is the conversation memory

A transformer layer computes, for each position, a **key** and a **value** vector. To produce
the next output, the layer compares the new position's **query** against the keys of all
earlier positions and mixes their values. A text model generating one token at a time would
waste a lot of work recomputing old keys and values, so it caches them: the **KV cache**.

In a full-duplex model, each "position" is one 80 ms frame. Every frame, the main
transformer appends one new key and value per layer and per head, and attends over everything
cached. Concretely, in PersonaPlex each attention layer's cache is one tensor:

```
cache: [2, batch, heads, capacity, head_dim]   # 2 = keys and values
       [2, 1,     32,    2048,     128     ]   # main transformer, bfloat16
```

(`RingKVCache` and `PinnedRingKVCache` in `moshi/modules/transformer.py`; head_dim is
4096 / 32.)

Here is the key point. **The model has no other memory of the conversation.** It does not keep
a transcript. What the candidate said 40 seconds ago exists only as keys and values in these
caches. Drop the caches and the model has, quite literally, never heard the conversation.
Keep them, and the model can carry on mid-sentence.

That is why "save the conversation" here means "save a few hundred megabytes to about a
gigabyte of GPU tensors", not "save some text". A back-of-envelope from the shapes above
(derived here from the config, not measured): one frame adds 2 × 32 heads × 128 × 2 bytes =
16 KiB per layer, or 512 KiB across 32 layers. A full 2048-frame cache is then 1 GiB. The
smoke test measured the complete streaming state of all three modules at 1183 MiB
(`full_state_mib` in `../results-summary/smoke/graphs.json`), which is consistent with that
1 GiB plus the pinned-key copy (Section 7) and Mimi's state.

## 7. The 2048-position ring, the pinned prompt and the wrap

### A ring, not a growing list

The main transformer's cache has a fixed **capacity of 2048 frames** (`context: 2048`), or
2048 × 80 ms = **163.84 s**. The paper notes this is also PersonaPlex's training length
(Section 2.1; README "Limits").

The cache never grows. It is a **ring buffer**: frame *i* is written into slot *i mod
capacity*. A counter, `end_offset`, records how many frames have been written. Before the ring
is full, slots at or after `end_offset` hold nothing useful and attention **masks** them out
(their position is set to -1). After the ring is full, each new frame overwrites the oldest
one. This keeps memory and compute per step constant, at the cost of forgetting.

### The pinned system prompt

Before the user says anything, PersonaPlex feeds the model its **system prompt** as ordinary
frames:

1. the **voice prompt** (a few seconds of the target voice, or precomputed embeddings from a
   `.pt` file such as `NATF2.pt`);
2. half a second of silence (6 frames: `audio_silence_frame_cnt = int(0.5 * 12.5)` in
   `models.py`);
3. the **text prompt** (the role), one text token per frame, wrapped as
   `<system> ... <system>` (`wrap_with_system_tags` in `../src/duplexresume/prompt.py`);
4. another 6 frames of silence.

This repo counts the prompt's length as
`round(12.5 × voice seconds) + text tokens + 11` frames (`prompt_frames` in `prompt.py`,
"PersonaPlex README formula"). In the experiments the prompt took **about 120 frames**,
inferred from the server's frame counter (paper, Section 2.1).

With a plain ring, the system prompt would be overwritten after 2048 frames and the model would
forget its role. PersonaPlex avoids that with a **pinned ring**, `PinnedRingKVCache`
(this repo turns it on with `pin_system_prompt=True` and `prefill_system_prompt=True` in
`models.py`):

- After the prompt has been written, `pin(n)` marks the first *n* slots as pinned and keeps a
  copy of their keys (`pinned_keys`).
- Slots `[0, n)` are never overwritten. Slots `[n, 2048)` form a smaller ring of `2048 - n`
  slots that slides.
- Once the ring has wrapped, the pinned keys are **re-encoded every step** with a RoPE
  rotation so the prompt always sits just before the oldest remaining frame. This keeps every
  pinned key within 2047 positions of the newest query, inside the range seen in training
  (docstring of `PinnedRingKVCache`).
- The pinned prefix has a hard cap, `max_pinned_frames` (default 512; CLI flag
  `--max-pinned-frames`). The per-step cost of the re-encoding scales with this cap, not with
  the actual prompt length, because CUDA graphs need static shapes. A prompt longer than the
  cap fails with an error that the server turns into `prompt_too_long`
  ([03-protocol.md](03-protocol.md#6-error-cases)).

The **sliding window** is therefore `2048 - n` frames. With about 120 pinned frames that is
roughly the most recent **154 s** of conversation (paper, Section 2.1).

### What "wrap" means

The ring **wraps** when the total number of frames written (prompt included) reaches the
capacity and the next frame must overwrite an old slot. Before the wrap:

- the cache holds the whole conversation so far;
- only slots `[0, end_offset)` hold data, so a snapshot can save just those
  ([04-snapshot-and-restore.md](04-snapshot-and-restore.md#3-saving-only-the-filled-slots));

After the wrap:

- the oldest conversation frames are gone, from the model and from any snapshot taken later;
- every slot holds data, so a snapshot is the full size.

A timeline for the experiment's interview, with about 120 pinned frames:

```
conversation time (s)   0 ........ 44 .............. 154 ......... ~198 ......... 239
frames in ring          120 ...... ~670 ............ 2048 (wrap) ...............
what is in memory       prompt + everything said     prompt + last ~154 s only
                                                      the candidate's facts (said by 44 s)
                                                      have left by about 198 s
```

The ~198 s estimate is from the paper (Sections 6.1 and Figure 2). The paper's main finding
follows directly: a restored session can only remember what an uninterrupted session would
still remember, so restore stops helping once the facts have slid out of the window. Results
are in [06-results.md](06-results.md).

## 8. CUDA graphs and why restore must be in place

A model step launches hundreds of small GPU kernels. Launching them one by one from Python
costs CPU time on every call. A **CUDA graph** records the whole sequence of kernel launches
once, with the exact memory addresses each kernel reads and writes, and then **replays** it
with a single call.

PersonaPlex wraps its hot paths in `CUDAGraphed` (`moshi/utils/compile.py`):
`LMGen` graphs the main transformer step, the embeddings step and the depformer step, and Mimi
graphs its encoder and decoder transformers. On the first call(s) the function runs normally;
then the graph is captured and every later call copies its inputs into fixed buffers and
replays. Setting `NO_CUDA_GRAPH=1` turns this off.

The speed difference decides whether the model can keep up with real time. Each frame is 80 ms
of audio, so a step must finish in under 80 ms. Measured on the A100 40GB by the smoke test
(`../results-summary/smoke/graphs.json` and `no-graphs.json`):

| | Step p50 | Step p95 | Steps over 80 ms |
|---|---|---|---|
| CUDA graphs on | 57.6 ms | 62.2 ms | 3 |
| CUDA graphs off | 318.0 ms | 373.0 ms | 4520 |

So graphs are not optional. And graphs impose a rule: **a replayed graph reads and writes the
memory it was recorded with.** The KV caches, offsets and token buffers live at fixed GPU
addresses baked into the graph. If a restore built new tensors and pointed the model at them
(`set_streaming_state`), the graph would keep reading the old addresses: the model would carry
on from whatever stale state was there, silently. The restore must instead **copy the saved
values into the existing tensors** (`tensor.copy_(saved)`). PersonaPlex provides that as
`StreamingModule.set_streaming_state_inplace`, and this repo uses it
(`../src/duplexresume/snapshot.py`, `restore`). The paper states the same constraint in
Section 2.2.

## 9. Why connections drop, and what services usually do

A voice session runs over a long-lived network connection (here a WebSocket). Such
connections drop for ordinary reasons. The paper lists a phone changing cells, a laptop going
to sleep, and a load balancer recycling a worker (Section 1).

A serving stack that ties the session to the connection loses the model's state when the
connection ends. The usual workaround, as described in the README and the paper, is:

1. start a **new session** with a fresh model state;
2. put a **text summary** of what happened into the new session's system prompt.

This is cheap and survives anything, even a different machine. But it restarts the model's
dialogue state. In this project's runs, every fresh and text-replay session greeted the user
again (56 of 56), even though the replay prompt says "Continue the interview; do not greet
again." (paper, Section 5.3; prompt text from `build_resume_prompt` in `prompt.py`).

duplexresume tries the other option: **save the exact streaming state when the connection drops
and write it back when the same session reconnects.** In this repo the text-summary workaround
is the `text` mode and the saved-state option is the `restore-*` modes
([05-experiments.md](05-experiments.md)). How the server does it is in
[02-architecture.md](02-architecture.md); the wire protocol is in
[03-protocol.md](03-protocol.md); the snapshot itself is in
[04-snapshot-and-restore.md](04-snapshot-and-restore.md).

## 10. Glossary recap

| Term | Meaning in this project |
|---|---|
| **Full-duplex** | The model listens and speaks at the same time, one 80 ms frame at a time, with no turns. |
| **Turn-based pipeline** | Speech recognition, then a text model, then text-to-speech, taking turns. Its memory is a transcript. |
| **Moshi** | Kyutai's full-duplex speech-text model and the base of PersonaPlex. |
| **PersonaPlex 7B** | NVIDIA's fine-tune of Moshi that follows a text role and a voice prompt. Package `moshi-personaplex` at commit `16419a2`. |
| **Mimi** | The neural audio codec: 24 kHz audio to 8 tokens per 80 ms frame and back. Streaming, so it has state. |
| **Frame** | 80 ms of audio, 1920 samples at 24 kHz. The model takes one step per frame, 12.5 per second. |
| **Codebook** | One of Mimi's 8 token positions per frame; values 0 to 2047. |
| **Text stream** | Stream 0: the words the model is saying, mostly padding. Forwarded to clients as kind `0x02`. |
| **Main transformer** | 32-layer, width-4096 transformer that steps once per frame and attends over up to 2048 frames. |
| **Depth transformer (depformer)** | Small 6-layer transformer that produces the 16 audio codebooks within one frame. No state between frames. |
| **KV cache** | Stored keys and values of past frames, per layer. For this model it is the only memory of the conversation. |
| **Ring KV cache** | A fixed-capacity KV cache written at slot `frame mod capacity`. Unwritten slots are masked. |
| **Capacity / context** | 2048 frames = 163.84 s for the main transformer; 250 steps for Mimi's transformers. |
| **System prompt** | Voice prompt + silence + text role + silence, fed as frames before the conversation. About 120 frames in the experiments. |
| **Pinned prompt** | The system prompt's slots, kept for the whole session by `PinnedRingKVCache`; capped by `--max-pinned-frames` (default 512). |
| **Sliding window** | The non-pinned part of the ring, `2048 - n` frames (about 154 s with ~120 pinned frames). |
| **Wrap** | The moment the ring is full and new frames start overwriting the oldest. After it, the oldest conversation is gone. |
| **`end_offset`** | A ring cache's count of frames written; slots `[0, end_offset)` are valid before the wrap. |
| **Streaming state** | Everything a `StreamingModule` keeps between steps: KV caches, offsets, conv leftovers, token buffers. |
| **CUDA graph** | A recorded sequence of GPU kernels replayed in one call, reading and writing fixed memory addresses. |
| **In-place restore** | Copying saved values into the existing state tensors, so CUDA graphs see them. |
| **Sampling / RNG** | Tokens are drawn at random (temperature, top-k), so outputs depend on the random number generator's state. |
| **Text replay** | The usual workaround: a new session whose prompt carries a summary of the old one. The `text` mode here. |
| **Restore** | This project's approach: save the streaming state on disconnect and write it back on reconnect. The `restore-*` modes. |
