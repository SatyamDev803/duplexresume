# 05. Experiments: script, modes, configs and metrics

This page specifies what an experiment run does and how each quantity in the results tables is computed. A run streams a fixed, fictional job interview into PersonaPlex ([PersonaPlex (Roy et al., 2026)](10-references.md#personaplex)) as pre-recorded candidate audio. At a turn boundary the client closes the connection, waits 5 s and reconnects in one of ten modes. The model's text stream after the boundary is then scored for recall of five facts, re-greeting and repeated questions, and the reconnect, restore and first-audio timings are recorded. Seven experiments were run, 333 runs in total, from nine configuration files: the main experiment (`main.yaml`, 50 runs), the age sweep (`age_sweep.yaml`, `age_sweep_early.yaml` and `age_sweep_late.yaml`, 165 runs), the hybrid experiment (`hybrid.yaml`, 30), the recap ablation (`recap_ablation.yaml`, 30), the new-process experiment (`newproc.yaml`, 20), the cross-machine experiment (`remote.yaml`, 20) and the cap sweep (`cap_sweep.yaml`, 18 runs over three caps). All statements on this page are taken from the code and configuration files linked inline. Results are reported in [06-results.md](06-results.md), and the procedure for rerunning the experiments is given in [07-reproduce.md](07-reproduce.md).

**Contents**

1. [The interview script](#1-the-interview-script)
2. [Rendering: how turn times are made](#2-rendering-how-turn-times-are-made)
3. [Reconnect modes](#3-reconnect-modes)
4. [Disconnect boundaries](#4-disconnect-boundaries)
5. [The gap and the model's clock](#5-the-gap-and-the-models-clock)
6. [Experiment configs](#6-experiment-configs)
7. [`mode_seeds`](#7-mode_seeds)
8. [`pace`, and why it stays 1.0](#8-pace-and-why-it-stays-10)
9. [Metrics, exactly as computed](#9-metrics-exactly-as-computed)
10. [Resuming after preemption, and `ConfigMismatch`](#10-resuming-after-preemption-and-configmismatch)

---

## 1. The interview script

Source: [`../scripts/interview_v1.yaml`](../scripts/interview_v1.yaml), loaded by [`../src/duplexresume/script.py`](../src/duplexresume/script.py).

The company (Northwind Robotics), the interviewer (Priya) and the candidate (Arjun Mehta) are invented.

| Field | Value |
|---|---|
| `role_prompt` | "You are Priya, a friendly technical interviewer at Northwind Robotics. You are interviewing a candidate for a backend engineer role. Ask one question at a time, keep each reply short, and build on what the candidate has already told you." |
| `voice_prompt` | `NATF2.pt`, the PersonaPlex voice the model (interviewer) speaks with |
| `user_voice` | `am_michael`, the Kokoro TTS voice for the scripted candidate |
| turns | 18 candidate turns, each followed by a silent reply window in which the model talks |
| `probe_turns` | `[5, 14]`, the recap requests used by the main experiment |
| `probe_text` | "Sorry, quick check before we go on: could you remind me what you know about me so far?" (age sweep only) |
| `probe_reply_window_s` | 12 |

The model acts as the interviewer. The candidate track is a fixed recording and does not react to anything the model says.

### The five facts

Each fact has a key, a list of accepted phrasings (any one of which counts as recalled) and the turn in which it is stated.

| Key | Accepted phrasings | Stated in turn | Turn speech (rendered) |
|---|---|---|---|
| `name` | `Arjun Mehta`, `Arjun` | 0 | 0.0 to 4.075 s |
| `experience` | `three years`, `3 years` | 1 | 11.075 to 16.3 s |
| `main language` | `Rust` | 1 | 11.075 to 16.3 s |
| `last project` | `reconciliation` | 2 | 24.3 to 31.15 s |
| `notice period` | `forty-five days`, `45 days` | 3 | 39.15 to 44.1 s |

All five facts are therefore stated by 44.1 s of script time. The comment in the YAML file gives "about the first 40 s", an estimate made before rendering; the paper's figure of 44 s matches the rendered times.

### All turns with rendered times

Times come from the rendered, timed script (`results/audio/interview_v1.timed.yaml`, committed to the repository and produced by the TTS step below). `start_s` is the time at which the candidate starts speaking and `end_s` the time at which they stop; the reply window follows.

| # | Candidate says | start_s | end_s | reply window (s) |
|---|---|---|---|---|
| 0 | Hi, thanks for having me. My name is Arjun Mehta. | 0.0 | 4.075 | 7 |
| 1 | I have three years of experience as a backend engineer, mostly in Rust. | 11.075 | 16.3 | 8 |
| 2 | My last project was a payments reconciliation service that matched bank records every night. | 24.3 | 31.15 | 8 |
| 3 | One more thing up front: my notice period is forty-five days. | 39.15 | 44.1 | 8 |
| 4 | Sure, I am happy to go deeper into the reconciliation service. | 52.1 | 56.75 | 9 |
| **5** | **Before we continue, could you quickly sum up what you know about me so far?** (probe) | **65.75** | 70.975 | 12 |
| 6 | The hardest part was handling duplicate bank records without counting a payment twice. | 82.975 | 89.1 | 10 |
| 7 | We used idempotency keys and a small state machine for each transaction. | 99.1 | 104.725 | 10 |
| 8 | For storage we used Postgres, with careful indexes on the settlement date. | 114.725 | 120.325 | 10 |
| 9 | I wrote most of the matching engine myself, and a teammate built the dashboards. | 130.325 | 135.975 | 10 |
| 10 | For testing, we ran property-based tests against recorded bank files. | 145.975 | 151.3 | 10 |
| 11 | When a nightly run failed, it restarted from the last committed batch. | 161.3 | 166.5 | 10 |
| 12 | I also mentored two junior engineers during that project. | 176.5 | 181.125 | 10 |
| 13 | Outside work, I contribute to a small open-source logging library. | 191.125 | 196.5 | 10 |
| **14** | **Sorry, I lost my train of thought. Could you remind me what you already know about my background?** (probe) | **206.5** | 213.05 | 12 |
| 15 | Thanks. What does the team I would join work on? | 225.05 | 228.5 | 10 |
| 16 | That sounds interesting. How does on-call work on your team? | 238.5 | 242.875 | 10 |
| 17 | Great, thank you. Is there anything else you would like to ask me? | 252.875 | 257.425 | 10 |

The complete WAV file is 257.425 + 10 = 267.425 s long. The age-sweep probe clip (`interview_v1.probe.wav`) consists of 6.1 s of speech (`probe_end_s: 6.1`) followed by 12 s of silence.

### Probe turns

In the main experiment the probe is the script's next turn after the boundary: turn 5 follows the boundary near 60 s and turn 14 the boundary near 200 s. The two probes are worded differently. In the age sweep the client plays the separate probe clip (`probe_text`) immediately after the boundary, in place of the remainder of the script, and the run ends after the probe's reply window. Every age-sweep boundary is therefore probed with the same question.

### The recap-ablation script

[`../scripts/interview_v1_norecap.yaml`](../scripts/interview_v1_norecap.yaml) is identical to `interview_v1.yaml` except for turn 5. The candidate's request for a recap ("Before we continue, could you quickly sum up what you know about me so far?") is replaced by a question about the role ("Before we continue, could you tell me a little more about the role itself?"), so that the model is not prompted to restate the facts at about 71 to 83 s. `probe_turns` is `[14]`, the audio is rendered to `interview_v1_norecap.wav`, and the age-sweep `probe_text` is unchanged. The recap ablation uses this script; because turn 5 has different speech, its rendered boundaries are 145.875 and 206.4 s rather than 145.975 and 206.5 s (`boundary_s` in [`../results-summary/recap_ablation/runs.jsonl`](../results-summary/recap_ablation/runs.jsonl)).

After rendering, [`../scripts/render_tts.py`](../scripts/render_tts.py) verifies that the boundaries nearest 60 s and 200 s fall immediately before a probe turn, and that every age-sweep point has a turn boundary within 10 s. Its `AGE_SWEEP_POINTS_S` list also contains 180 s, which `age_sweep.yaml` does not use; this adds one check and has no other effect.

## 2. Rendering: how turn times are made

Source: [`../src/duplexresume/tts.py`](../src/duplexresume/tts.py) (`render_script`), driven by [`../scripts/render_tts.py`](../scripts/render_tts.py).

1. For each turn, Kokoro synthesizes the text as float32 mono audio at 24 kHz.
2. `reply_window_s` seconds of zeros are appended.
3. A cursor in samples gives `start_s = start / 24000` and `end_s = (start + speech samples) / 24000`. The next turn starts at `end_s + reply_window_s`.
4. All turns are written to one WAV file (`results/audio/interview_v1.wav`). A copy of the script with the times filled in is saved alongside it as `interview_v1.timed.yaml`.
5. If `probe_text` is set, it is rendered to its own `<stem>.probe.wav` (speech followed by `probe_reply_window_s` of silence), and `probe_end_s` is set to the length of the speech.

Turn times therefore depend only on the length of the TTS output. A different Kokoro version or voice produces different `start_s` values and therefore different boundaries (Section 4). The experiment configs refer to the timed script (`script: ../results/audio/interview_v1.timed.yaml`), not to the source YAML.

Kokoro runs in a separate, temporary uv environment because its dependency pins conflict with those of PersonaPlex. The command is given in [07-reproduce.md](07-reproduce.md#4-render-the-candidate-voice-with-kokoro).

## 3. Reconnect modes

Source: [`../src/duplexresume/client.py`](../src/duplexresume/client.py) (`MODES`, `run_session`, `_reconnect_params`, `snapshot_params`). The server side is described in [02-architecture.md](02-architecture.md), [03-protocol.md](03-protocol.md) and [04-snapshot-and-restore.md](04-snapshot-and-restore.md).

Every connection sends `text_prompt`, `voice_prompt` and `seed` as query parameters. In the `restore-*` and `hybrid-*` modes the first connection also sends `session_id=<run_id>` together with `tier` and `precision`, so that the server saves the streaming state to that tier when the client disconnects (`SAVED_PREFIXES`).

| Mode | First connection | Behavior on reconnect (query parameters) | Run in |
|---|---|---|---|
| `none` | plain | No disconnect. The same connection streams through the boundary. Control. | main, age sweep, recap ablation, cap sweep |
| `fresh` | plain | New session with the original role prompt and seed. Nothing from before the disconnect is carried over. | main, age sweep (seeds 1 to 3) |
| `text` | plain | New session whose `text_prompt` is a resume prompt (below). | main, age sweep, recap ablation, cap sweep |
| `restore-gpu` | `session_id`, `tier=gpu`, `precision=bf16` | `resume=restore`, same `session_id`. The server copies the saved state back from GPU memory. | main, age sweep, recap ablation |
| `restore-cpu` | `tier=cpu` | As above, from pinned CPU memory | main |
| `restore-disk` | `tier=disk` | As above, from disk in the same server process (container-local `/tmp/snapshots` on Modal; the Volume in the cross-machine experiment) | main, new process, cross-machine |
| `restore-cpu-fp8` | `tier=cpu`, `precision=fp8` | As `restore-cpu`, but the KV caches are stored as float8 (lossy, smaller) | main |
| `restore-disk-newproc` | `tier=disk` | The server process is restarted during the gap (`restart` hook). The new process finds the session only through its disk snapshot (cold load). | new process |
| `hybrid-gpu` | `tier=gpu` | `resume=hybrid` with a hybrid prompt (below). The server restores the state from GPU memory and, once the ring has wrapped, splices the new prompt's pinned prefix into it. | hybrid |
| `restore-disk-remote` | `tier=disk` | During the gap the `relocate` hook hands the session to a standby server on another machine and returns its URL. The client reconnects there with `resume=restore`, and that server cold-loads the snapshot from shared storage. | cross-machine |

`snapshot_params` maps the mode name to parameters: `restore-cpu-fp8` gives `tier=cpu, precision=fp8`, `restore-disk-newproc` and `restore-disk-remote` give `tier=disk, precision=bf16`, and `hybrid-gpu` gives `tier=gpu, precision=bf16`.

The restore request carries the same `text_prompt` and `voice_prompt` as the original connection. The server checks a fingerprint of (voice prompt, text prompt, `max_pinned_frames`) and rejects a mismatch with `prompt_mismatch` (see [04-snapshot-and-restore.md](04-snapshot-and-restore.md)). The hybrid request carries a different `text_prompt` by design, and the server checks only the voice prompt and the cap (`voice_fingerprint`).

`restore-disk-newproc` and `restore-disk-remote` need a hook from the caller (`restart` and `relocate` in `run_session` and `run_matrix`). Only the Modal app provides them, and both modes fail with `ValueError` before any run starts if their hook is missing (Section 6).

### The `text` resume prompt

The resume prompt is built by `build_resume_prompt` in [`../src/duplexresume/prompt.py`](../src/duplexresume/prompt.py), one part per line:

```
<role_prompt>
Questions already asked: <every sentence ending in '?' that the model said before the drop, first occurrence kept>
What the candidate told you: <facts summary>
Continue the interview; do not greet again.
```

- The questions are taken from the model's own text stream on the first connection (`extract_questions`: split after `.`, `!` or `?`, keep sentences ending in `?`, case-insensitive de-duplication).
- The facts summary is taken from the script, not from what the model heard (`facts_summary(script, k)`): `"<key>: <first accepted phrasing>."` for every fact with `stated_in_turn <= k`. Every boundary used in the experiments lies after turn 3, so all five facts are always included:

  ```
  name: Arjun Mehta. experience: three years. main language: Rust. last project: reconciliation. notice period: forty-five days.
  ```

  The summary therefore represents a best case for text replay; a deployed system would have to derive it from the conversation.

Text replay in this form is an instance of summary-based dialogue memory ([Wang et al., 2023](10-references.md#recsum); [MemGPT (Packer et al., 2023)](10-references.md#memgpt)), restricted to what fits in the pinned prompt.

### The `hybrid-gpu` prompt

The hybrid prompt is built by `build_hybrid_prompt` in [`../src/duplexresume/prompt.py`](../src/duplexresume/prompt.py):

```
<role_prompt>
What the candidate told you: <facts summary>
```

The facts summary is the same as for text replay: every fact stated up to the boundary, taken from the script, so the hybrid pins all facts stated so far, not only those that have left the window, and represents the same best case (paper, Section III-C). The prompt has no list of questions and no "do not greet again", because the restored dialogue state already holds the conversation. In the experiments this prompt occupied 158 pinned frames, against 121 for the role prompt alone. The splice that places it in the restored cache is described in [04-snapshot-and-restore.md](04-snapshot-and-restore.md#hybrid-restore-splicing-a-new-pinned-prefix).

### Prompt length and the pinned cap

The server wraps the prompt in `<system> ... <system>` and pins it. If the prompt does not fit in `max_pinned_frames`, the server returns the error event `prompt_too_long`. Such a run is recorded with the error as a result, not treated as an infrastructure failure. No run in any experiment produced this error; every summary table reports 0 errors. The frame cost of a prompt is `round(12.5 x voice seconds) + text tokens + 11` (`prompt_frames`). Because the resume prompt grows with the number of questions asked, the reconnect time of `text` increases with the boundary (see [06-results.md](06-results.md#reconnect-latency)).

## 4. Disconnect boundaries

Configs specify target times (`disconnect_at_s`), and the client never disconnects in the middle of a turn. `turn_at(script, target_s)` in [`../src/duplexresume/script.py`](../src/duplexresume/script.py) considers every boundary between turn *k* and turn *k+1* (that is, the `start_s` of turn *k+1*) and selects the one nearest to the target, whether before or after it. The client disconnects after turn *k* and continues from turn *k+1*.

| Target (s) | Nearest boundary (s) | Distance | Disconnect after turn | Next turn played |
|---|---|---|---|---|
| 60 | 65.75 | +5.75 | 4 | 5 (probe, main) |
| 120 | 114.725 | −5.275 | 7 | 8 |
| 150 | 145.975 | −4.025 | 9 | 10 |
| 200 | 206.5 | +6.5 | 13 | 14 (probe, main) |
| 240 | 238.5 | −1.5 | 15 | 16 |

The `boundary_s` field in every line of `runs.jsonl` confirms these values. Because the client uses the nearest boundary, three of the five age-sweep boundaries (114.7, 146.0 and 238.5 s) precede their targets. The recap ablation uses its own rendered script, in which the targets 150 and 200 s map to 145.875 and 206.4 s (the paper rounds the first to 145.9 s).

In the client the boundary is converted to a frame index, `round(boundary_s / 0.08)`. The audio before it forms the head and the remainder the tail; in a probe run (age sweep) the probe clip replaces the tail. The boundary is computed for every mode, including `none`, which streams through it on a single connection but is scored in the same window as the modes that disconnect there.

Before disconnecting, the client drains the connection: it waits until the server has sent nothing for 0.25 s (at most 5 s), so that the model's response to the last frames is received. In the logged runs no audio samples were dropped at the disconnect (paper, Section III-B).

## 5. The gap and the model's clock

`gap_s` is 5 in every config. The client sleeps for `max(0, gap_s x pace − time already spent)`, which is 5 s of wall time at pace 1. For `restore-disk-newproc` the server restart takes place within the gap, and a restart longer than 5 s lengthens the gap; its duration is recorded as `restart_ms` (median 24 s in the new-process experiment). For `restore-disk-remote` the hand-over to the other machine takes place within the gap in the same way and is recorded as `relocate_ms` (median 7.2 and 12.0 s at the two boundaries). Neither affects the model, which takes no steps during the gap.

The model's clock is paused during the gap. PersonaPlex advances one step per incoming 80 ms audio frame ([Moshi (Défossez et al., 2024)](10-references.md#moshi)), and no audio arrives during the gap, so the model takes no steps and the 5 s gap does not age its memory. All times in the records (`text_before`, `text_after`, `boundary_s`) are therefore given in script time, defined as the number of user audio frames sent so far × 0.08 s. Each piece of model text is stamped with the script time at which it arrived.

## 6. Experiment configs

Configs are stored in [`../experiments/`](../experiments/) and loaded by `load_config` in [`../src/duplexresume/experiment.py`](../src/duplexresume/experiment.py). Fields:

| Field | Meaning |
|---|---|
| `name` | Results directory name (`/data/results/<name>` on Modal) |
| `script` | Path to the timed script, relative to the config file |
| `max_pinned_frames` | The cap on the pinned system prompt with which the server is started (512 in every file; the cap sweep overrides it per call) |
| `seeds` | Seed list, sent to the server as `seed` (PersonaPlex `seed_all`) |
| `disconnect_at_s` | Target times (mapped to boundaries, Section 4) |
| `gap_s` | Seconds between disconnect and reconnect |
| `modes` | Modes to run |
| `probe` | `true` for the age sweep, the hybrid experiment and the recap ablation: play the probe clip after the boundary, then stop |
| `gpu_usd_per_s` | GPU price per second, used only for the `$ per 1k reconnects` column of `summary.md` (Section 9) |
| `pace` | Wall seconds per second of script audio (default 1.0, Section 8) |
| `mode_seeds` | Run a mode on only the first N seeds (Section 7) |

The matrix is ordered by disconnect point, then seed, then mode (`expand`). Modes are interleaved, so slow drift on the GPU affects every mode alike. Run IDs have the form `<mode>-<target, 3 digits>-s<seed>`, for example `restore-gpu-060-s1`, and the run ID also serves as the session ID.

### Run: `main.yaml`

| Setting | Value |
|---|---|
| Targets → boundaries | 60 → 65.75 s, 200 → 206.5 s |
| Modes | `none, fresh, text, restore-gpu, restore-cpu, restore-disk, restore-cpu-fp8` |
| Seeds | 1 to 5; `mode_seeds: {fresh: 3, restore-cpu: 1, restore-disk: 1}` |
| Probe | no: the script continues after the boundary to the end |
| Runs | 2 × (5 + 3 + 5 + 5 + 1 + 1 + 5) = **50** |
| Estimate in the config comment | about 4.5 A100 hours at pace 1 |

### Run: `age_sweep.yaml`, `age_sweep_early.yaml` and `age_sweep_late.yaml`

The age sweep has ten seeds per boundary, from three files that share the script, the probe and every setting, so that their runs add up to one table.

| Setting | `age_sweep.yaml` | `age_sweep_early.yaml` | `age_sweep_late.yaml` |
|---|---|---|---|
| Targets → boundaries | 60 → 65.75, 120 → 114.725, 150 → 145.975, 200 → 206.5, 240 → 238.5 s | 60, 120, 150 (as left) | 200, 240 (as left) |
| Modes | `none, fresh, text, restore-gpu` | `none, text, restore-gpu` | `none, text, restore-gpu` |
| Seeds | 1 to 5; `mode_seeds: {fresh: 3}` | 6 to 10 | 6 to 10 |
| Probe | yes: the probe clip immediately after the boundary, after which the run ends | yes | yes |
| Runs | 5 × (5 + 3 + 5 + 5) = **90** | 3 × 3 × 5 = **45** | 2 × 3 × 5 = **30** |

`fresh` is left out of the two later files because it recalled nothing at any boundary with seeds 1 to 5. All three ran on 80 GB A100 cards (paper, Section IV-E). The comment in `age_sweep_late.yaml` quotes the five-seed result that motivated it (text replay 0.52 against restore 0.08 at 238.5 s); with ten seeds the values are 0.56 and 0.08, and seeds 6 to 10 alone give 0.60 and 0.08 (p = 0.087; [06-results.md](06-results.md#4-age-sweep-165-runs-ten-seeds-per-boundary)).

The comment in `age_sweep.yaml` predicted that the crossover, the boundary beyond which text replay recalls more than restore, would lie near `(2048 − pinned prompt frames) / 12.5` s, "about 123 s at the 512-frame cap". That prediction assumed a pinned prompt that fills the entire 512-frame cap. The prompt occupied 121 frames, as the cache reports, which gives a sliding window of about 154 s, and the crossover was observed between 207 and 239 s ([06-results.md](06-results.md#6-the-crossover-between-207-and-239-s)).

### Run: `hybrid.yaml`

| Setting | Value |
|---|---|
| Targets → boundaries | 60 → 65.75, 200 → 206.5, 240 → 238.5 s |
| Modes | `hybrid-gpu` |
| Seeds | 1 to 10 |
| Probe | yes, the same probe as the age sweep |
| Runs | 3 × 10 = **30** |

The `restore-gpu` and `text` controls for these seeds and boundaries are the age-sweep runs and are not repeated. At 65.75 s the ring has not wrapped, so the server performs a plain restore (`hybrid_applied: false`); at 206.5 and 238.5 s it splices. The experiment ran on 40 GB A100 cards, whereas its controls ran on 80 GB cards.

### Run: `recap_ablation.yaml`

| Setting | Value |
|---|---|
| Script | `../results/audio/interview_v1_norecap.timed.yaml`, rendered from [`../scripts/interview_v1_norecap.yaml`](../scripts/interview_v1_norecap.yaml) (Section 1) |
| Targets → boundaries | 150 → 145.875, 200 → 206.4 s |
| Modes | `none, text, restore-gpu` |
| Seeds | 1 to 5 |
| Probe | yes, the same probe as the age sweep |
| Runs | 2 × 3 × 5 = **30** |

The ablation tests the explanation of the crossover in the paper's Section VI-A: that recall at about 206 s survives only because the model restates the facts after the recap request at 65.75 s. Its runs are compared with seeds 1 to 5 of `age_sweep.yaml` at 145.975 and 206.5 s, which used the original script ([06-results.md](06-results.md#removing-the-models-recap)). It ran on 80 GB A100 cards.

### Run: `newproc.yaml`

| Setting | Value |
|---|---|
| Targets → boundaries | 60 → 65.75, 200 → 206.5 s |
| Modes | `restore-disk, restore-disk-newproc` |
| Seeds | 1 to 5 |
| Probe | no: the script continues after the boundary |
| Runs | 2 × 2 × 5 = **20** |

Each `restore-disk-newproc` run is paired with the `restore-disk` run of the same seed in the same process. The restart hook is defined in `modal_app.py` (`_run_matrix.restart`). It waits until the server's metrics log contains a `saved` line for the session written by the current process (`saved_since`, timeout 120 s), then terminates the process and starts a new one, which loads the model again. This config runs only through Modal: the local `duplexresume-exp run` CLI passes no restart hook, and a config containing `restore-disk-newproc` then fails with `ValueError` before any run starts. Its results are in [`../results-summary/newproc/`](../results-summary/newproc/).

### Run: `remote.yaml`

| Setting | Value |
|---|---|
| Targets → boundaries | 60 → 65.75, 200 → 206.5 s |
| Modes | `restore-disk, restore-disk-remote` |
| Seeds | 1 to 5 |
| Probe | no |
| Runs | 2 × 2 × 5 = **20** |

When a config contains `restore-disk-remote`, `modal_app.py` spawns a warm standby server in a second GPU container for the whole experiment and writes every disk snapshot of the experiment, the `restore-disk` control's included, to the Modal Volume (`/data/xfer-snapshots/<name>`), so that both modes save to the same storage. The relocate hook (`_run_matrix.relocate`) waits for the `saved` line, commits the Volume, has the standby reload it, and returns the standby's `wss://` URL; the standby cold-loads the snapshot when the client reconnects ([02-architecture.md](02-architecture.md#experiment-runner-and-modal-app-experimentpy-modal_apppy)). As with `newproc.yaml`, this config runs only through Modal: the local CLI passes no relocate hook, and `restore-disk-remote` then fails with `ValueError`. The results are in [`../results-summary/remote/`](../results-summary/remote/).

### Run: `cap_sweep.yaml`

This config runs `none` and `text` at 200 s (boundary 206.5 s) with 3 seeds, 6 runs per cap, at caps of 512, 768 and 1024 frames, 18 runs in all. Through Modal (`sweep` → `cap_sweep(cap)`), the server is started with `--max-pinned-frames <cap>` and results are written to `cap_sweep-<cap>`; the local CLI's `--max-pinned-frames` override applies the same renaming. The config was intended to measure how much re-sent text fits in the pinned prompt and what a larger cap costs. Every output was identical across the three caps, because the text-replay prompt of this script fits within 512 frames ([06-results.md](06-results.md#cap-sweep)).

## 7. `mode_seeds`

`mode_seeds: {mode: N}` runs the given mode on the first N seeds only. Validation requires every key to be a mode in the config and 1 ≤ N ≤ the number of seeds.

The config comments give the reason for each entry:

- `fresh: 3`. A fresh session retains nothing from before the disconnect, so three seeds suffice to establish its floor.
- `restore-cpu: 1`, `restore-disk: 1` (main only). These tiers restore the same bit-identical state as `restore-gpu`; the smoke test showed `equal: true`, with 20/20 matching steps, for GPU, CPU and disk. Under the same seed their text matches that of `restore-gpu`, so one seed each is sufficient to measure restore time and snapshot size. The comment instructs that a tier be removed from `mode_seeds` if the smoke test ever reports `equal=False` for it.
- `restore-cpu-fp8` is not listed in `mode_seeds`. Float8 storage is lossy (1/20 matching steps in the smoke test), so it runs all 5 seeds.

As a consequence, the one-seed CPU and disk rows report seed 1 only. Their recall (0.80 at 65.75 s, 0.00 at 206.5 s) is a single sample rather than a mean and should be compared with seed 1 of `restore-gpu`, not with the GPU mean.

## 8. `pace`, and why it stays 1.0

`pace` is the number of wall seconds per second of script audio: 1 is real time, 0.5 is twice real time, and 0 means as fast as the server responds (used in tests). The client sends one 80 ms frame every `0.08 × pace` s, and the gap lasts `gap_s × pace`. The rationale, stated in [`experiment.py`](../src/duplexresume/experiment.py), is that output is computed frame by frame, so a faster pace should change the cost of a run but not its results, provided that the server's step time remains below `pace × 80 ms`.

The smoke test ([`modal_app.py`](../modal_app.py) `smoke`) checks this assumption. It runs one `restore-gpu` session (target 60 s, seed 1) at pace 1 and again at `fast_pace` (default 0.5), and compares the text and scores with `same_outputs`. The result, in [`../results-summary/smoke/pace_check.txt`](../results-summary/smoke/pace_check.txt), is:

```
pace_check (0.5 vs 1.0): DIFFERENT ['restore-gpu-060-s1']: keep pace 1
```

The step time accounts for this result. With CUDA graphs a step takes 57.6 ms at p50 and 62.2 ms at p95 ([`../results-summary/smoke/graphs.json`](../results-summary/smoke/graphs.json)), which does not fit within half a frame (40 ms). Every experiment was therefore run at `pace: 1.0`, as the saved `config.yaml` files in [`../results-summary/`](../results-summary/) show. Because the pace is part of the saved config, resuming at a different pace raises `ConfigMismatch` rather than mixing paces in one table.

## 9. Metrics, exactly as computed

For each run, `score_run` in [`../src/duplexresume/experiment.py`](../src/duplexresume/experiment.py) scores the text and adds the result as `scores` to the run's line in `runs.jsonl`. The string heuristics are implemented in [`../src/duplexresume/score.py`](../src/duplexresume/score.py), and the timings are taken in [`../src/duplexresume/client.py`](../src/duplexresume/client.py). The summary table is built by `summarize`.

### Splitting text into before and after

For modes that reconnect, `text_before` is the text from the first connection and `text_after` the text from the second. For `none`, which has no second connection, the single stream is split at the boundary, with times `<= boundary` assigned to before and times `> boundary` to after.

### Normalization

`_normalize(text)` lowercases the text, replaces every run of characters outside `[0-9a-z]` with a space, collapses spaces, and pads the result with one space at each end. Matching is a substring search on padded strings, so only whole words match.

### Recall

`recall(text, facts)` returns, for each fact, `True` if any accepted phrasing, normalized, occurs in the normalized text. `recall_rate` is the number of facts matched divided by 5.

The scoring window depends on whether the config sets `probe`:

| Experiment | Window (script time) | Concretely |
|---|---|---|
| main, new process, cross-machine, cap sweep (`probe: false`) | `[boundary, start of the turn after the boundary turn)` (`_window_end`) | 65.75 → 82.975 s (17.2 s: turn 5 and its reply window); 206.5 → 225.05 s (18.55 s: turn 14 and its reply window) |
| age sweep, hybrid, recap ablation (`probe: true`) | `[boundary, boundary + probe_end_s + probe_reply_window_s)` | boundary → boundary + 6.1 + 12 = 18.1 s: the probe clip and its reply window, after which the run ends |

Because the two kinds of run ask different questions in different windows, their recall values are not comparable with each other. Section V-H of the paper ([`../paper/duplexresume.pdf`](../paper/duplexresume.pdf)) and [06-results.md](06-results.md#7-sensitivity-to-the-recall-protocol) show how strongly recall differs between the two protocols; because the question, the window and the runs all differ, the difference cannot be attributed to wording alone.

The heuristic has the following known failure cases, illustrated by the run records:

- "45 day notice" does not match `45 days`. In age sweep `text-240-s4` the model said "…gave yourself a 45 day notice", and `notice period` was scored `False`.
- A fact can be matched by an incorrect or invented statement. In the same run, "You've been with us for three years" counts for `experience`. In main `fresh-060-s1` the model, which never heard the candidate, said "you said you have 3 years of experience, most recently working on a web application with Node.js and MongoDB", which was scored `experience = True`. The paper mentions two such fresh runs in the main experiment; `fresh-060-s1` and `fresh-200-s3` are the two fresh runs with a match.

### Re-greeting

`regreeted(text)` applies the regular expression `\b(hello|hi|hey|welcome|nice to meet)\b` (case-insensitive) to the after-text whose time is `< boundary + 10 s` (`REGREET_WINDOW_S = 10.0`). The table reports the share of runs for which it returns `True`.

### Repeated questions

`repeated_questions(before, after, threshold=0.8)` proceeds as follows:

1. `extract_questions` is applied to all before-text and all after-text. The after-text is not windowed for this metric.
2. A question after the boundary counts as repeated if `difflib.SequenceMatcher(None, normalized q, normalized p).ratio() >= 0.8` for any question *p* asked before the boundary.

`repeat_count` is the number of such questions, and the table reports its mean per cell.

### Timings

| Field | Measured by | From → to |
|---|---|---|
| `reconnect_ms` | client | Start of the reconnect `ws_connect` → handshake byte (`0x00`) received. Includes any wait on the server's session lock, the restore or the system-prompt prefill, and the WebSocket setup. Set only for modes that reconnect. |
| `first_audio_ms` | client | Handshake received → first audio message (`0x01`) on the reconnected socket |
| `restore_ms` | server, `restored` event | Time to copy the snapshot back into the live tensors |
| `snapshot_bytes` | server, `restored` event | Bytes of the stored snapshot (shown as MiB = bytes / 2^20) |
| `lock_wait_ms` | server, `restored` event | Part of the reconnect spent waiting for the session lock, which is held while the previous connection's state is saved. Restore modes only. |
| `restart_ms` | client | `restore-disk-newproc` only: server restart time within the gap |
| `relocate_ms` | client | `restore-disk-remote` only: from the start of the relocate hook until the other server can restore the session (Volume commit, standby reload and acknowledgement) |
| `restore_source` | server | `memory` (found in the session store) or `disk-cold` (loaded from a snapshot written by another process). Every restore was `memory` except the `restore-disk-newproc` and `restore-disk-remote` runs, which were all `disk-cold`. |
| `hybrid` | server, `restored` event | `hybrid-gpu` only: `hybrid_applied`, `pinned_frames_before`, `pinned_frames_after`, `ring_dropped` and `hybrid_ms` ([03-protocol.md](03-protocol.md#restored)) |

In the summary table the restore, reconnect and first-audio columns are medians (p50) over the runs in the cell that have the value. The snapshot size in MiB is also a median.

### Cost column

When the config sets `gpu_usd_per_s`, `summary.md` contains a `$ per 1k reconnects` column (`_cost` in `experiment.py`), computed as:

```
seconds = median over runs of (reconnect_ms − lock_wait_ms + restart_ms + relocate_ms) / 1000
$ per 1k = seconds × gpu_usd_per_s × 1000
```

`lock_wait_ms`, `restart_ms` and `relocate_ms` count as 0 when absent. The column approximates the GPU time for which one reconnect occupies the single-session server: the reconnect itself, excluding the wait for the previous save, plus the server restart in newproc runs or the hand-over in cross-machine runs. The paper does not report this column, and the tables in [06-results.md](06-results.md) omit it.

### Other table columns

- `n`: number of runs in the cell.
- `recall (mean ± sd)`: mean and sample standard deviation of `recall_rate`. A cell with one run shows the single value.
- `errors`: number of runs with any error string. Every committed table shows 0.

## 10. Resuming after preemption, and `ConfigMismatch`

Modal can preempt a function at any moment. `experiment` and `cap_sweep` in `modal_app.py` are declared with `retries=modal.Retries(max_retries=3)` and a timeout of 10 h (experiment) or 3 h (cap sweep). A retry calls the same function again, which writes to the same directory, `/data/results/<name>`. `run_matrix` makes this safe as follows:

1. **Claim the directory.** `_claim` writes `config.yaml`, the complete `MatrixConfig` including the resolved absolute script path, `pace` and `mode_seeds`. If `config.yaml` already exists and differs in any field, it raises `ConfigMismatch` ("holds results for a different config"). This prevents, for example, two paces or two caps from being mixed in one table.
2. **Write `env.json` once** (Python, torch, CUDA, GPU name, PersonaPlex commit, package version, timestamp).
3. **Read finished runs.** `_finished_runs` parses `runs.jsonl`. A torn last line (invalid JSON) is dropped, and the file is rewritten atomically without it.
4. **For each planned run**, skip it if its ID is already finished. If a run directory exists without a corresponding line (the run started but did not finish), delete the directory and repeat the run.
5. **After each run**, if any error is an infrastructure error (`connect_failed`, `handshake_timeout`, `closed`, `server_closed`), raise `ServerUnavailable` without recording the run, so that a retry repeats it. Otherwise, drop the text lists from the record, add `scores`, append one line to `runs.jsonl`, `flush` and `fsync`, and call `on_run_done` (Modal passes `volume.commit`, so that the line survives preemption).

Each run directory also contains `record.json` (the full record, including `text_before` and `text_after` as `[time, text]` lists) and `model.wav` (the model's audio).

This design has the following practical consequences:

- A resume must use the same config and the same `--pace`; otherwise it fails with `ConfigMismatch`.
- On Modal the directory name is fixed (`results/<name>`). Rerunning a finished experiment on the same Volume either skips every run (identical config) or raises `ConfigMismatch` (any change). Because the script path is part of the config, moving the code root also counts as a change. The committed `config.yaml` files of `main` and `age_sweep` record `script: /root/plexrestore/...` from before the project was renamed; the later experiments and the current `modal_app.py` use `/root/duplexresume`. To start over, move or delete the old directory on the Volume first ([07-reproduce.md](07-reproduce.md#starting-over-on-the-same-volume)).
- Locally, `duplexresume-exp run` defaults to a new timestamped directory, `results/<YYYYmmdd-HHMMSS>-<name>`. Pass `--results-dir` to resume an existing one.
