# 03. Wire protocol

The duplexresume server uses PersonaPlex's WebSocket protocol with three additions: session
query parameters, a fourth message kind for JSON events, and rules for saving a session when the
client disconnects and restoring it when the client reconnects. Every message is a binary
WebSocket frame whose first byte identifies its kind. This page specifies the protocol as
[`../src/duplexresume/server.py`](../src/duplexresume/server.py) implements it, with the client
side taken from [`../src/duplexresume/client.py`](../src/duplexresume/client.py). It covers the
endpoint and its query parameters, the handshake, each message kind, the JSON events and their
fields, the session ID rules, the behavior on disconnect and reconnect, and the error cases.

**Contents**

1. [Endpoint](#1-endpoint)
2. [Query parameters](#2-query-parameters)
3. [Message framing and kinds](#3-message-framing-and-kinds)
4. [JSON events (kind 0x03)](#4-json-events-kind-0x03)
5. [Session IDs](#5-session-ids)
6. [Error cases](#6-error-cases)
7. [Lifecycle: connect, disconnect, reconnect](#7-lifecycle-connect-disconnect-reconnect)
8. [Worked examples](#8-worked-examples)
9. [Differences from PersonaPlex's server](#9-differences-from-personaplexs-server)

Terms used here (frame, system prompt, pinned cap) are defined in [01-concepts.md](01-concepts.md),
and the server's internals are described in [02-architecture.md](02-architecture.md).

---

## 1. Endpoint

```
GET /api/chat   (WebSocket upgrade)
```

This is the only route (`SessionServer.make_app`). The CLI binds `localhost:8998` by default
([02-architecture.md](02-architecture.md#cli-clipy)). The server has no TLS and no
authentication; in the experiments, server and client share one container and communicate over
`ws://localhost:8998/api/chat`. The one exception is the standby server of the cross-machine
experiment, which binds `0.0.0.0` and is reached over `wss://` through a Modal tunnel that
terminates TLS in front of it.

The WebSocket is always accepted (`ws.prepare`) before the query string is checked, so a malformed
request is reported in-band as an error event rather than as an HTTP status.

## 2. Query parameters

All parameters are strings in the URL query. Parsing is in `SessionServer.parse_request` and
`_voice_prompt_path`.

| Parameter | Values | Default | Used for |
|---|---|---|---|
| `text_prompt` | any text | `""` | The role. Wrapped as `<system> ... <system>`, tokenized and fed as the system prompt on a fresh session. Empty means no text prompt. Part of the fingerprint. |
| `voice_prompt` | a bare file name in the server's voice prompt directory, e.g. `NATF2.pt` | `""` | The voice. `.pt` files are loaded as precomputed embeddings (`load_voice_prompt_embeddings`), anything else as audio (`load_voice_prompt`). Part of the fingerprint (by the name as sent). See note below. |
| `seed` | an integer | none | Fresh sessions only: if present and not `-1`, all RNGs are seeded with it (`seed_all`). Ignored on restore. A non-integer is `invalid_request`. An empty value means no seed. |
| `session_id` | 1 to 64 of `A-Z a-z 0-9 - _` | none | Names the session. If present, the session is saved when it ends (unless the server runs with `--no-save`). Required for `resume=restore` and `resume=hybrid`. An empty value means no session ID. |
| `resume` | `fresh`, `restore` or `hybrid` | `fresh` | `restore` loads the saved state instead of running the system prompt. `hybrid` loads it too and, once the ring has wrapped, replaces the pinned prompt with the request's `text_prompt` (Section 7). |
| `tier` | `gpu`, `cpu` or `disk` | `gpu` | Where this session's state is saved when it ends. |
| `precision` | `bf16` or `fp8` | `bf16` | How the KV caches are stored in that save: `bf16` exact, `fp8` lossy. See [04-snapshot-and-restore.md](04-snapshot-and-restore.md#6-the-fp8-variant-and-why-it-is-lossy). |

The voice prompt is in effect required. When the server has a voice prompt directory, which the
CLI always sets (`--voice-prompt-dir` or NVIDIA's voices from the Hugging Face repository), the
name must match `[A-Za-z0-9_.-]{1,128}`, must not be `.` or `..`, and must name an existing file in
that directory. An empty name fails the pattern, so a request without `voice_prompt` is rejected
with `invalid_request`. The client never supplies a path.

On a restore, `tier` and `precision` do not affect the restore itself, because the snapshot records
its own tier and fp8 flag. They determine how the restored session is saved the next time it ends.
The scripted client sends the same tier on reconnect.

The fingerprint is `sha256(json([voice_prompt, text_prompt, max_pinned_frames]))` (`fingerprint`
in [`../src/duplexresume/prompt.py`](../src/duplexresume/prompt.py)) and is computed for every
request. A restore must therefore send the same `text_prompt` and `voice_prompt` as the saved
session, to a server with the same `--max-pinned-frames`; otherwise it is refused with
`prompt_mismatch`. A hybrid reconnect sends a new `text_prompt` by design, so it is checked against
the voice fingerprint, `sha256(json([voice_prompt, max_pinned_frames]))` (`voice_fingerprint`),
which every save records in the snapshot's `info`. A snapshot saved without that value never
matches a hybrid reconnect.

## 3. Message framing and kinds

Every message, in both directions, is a binary WebSocket message consisting of one kind byte
followed by the payload.

```
+------+---------------------------+
| kind | payload (rest of message) |
+------+---------------------------+
  1 B
```

| Kind | Name | Direction | Payload |
|---|---|---|---|
| `0x00` | Handshake | server to client | none (the message is the single byte `0x00`) |
| `0x01` | Audio | both | Opus-encoded audio bytes, 24 kHz mono, as produced by `sphn.OpusStreamWriter` and read by `sphn.OpusStreamReader` |
| `0x02` | Text | server to client | UTF-8 text piece |
| `0x03` | Event | server to client | UTF-8 JSON object (added by duplexresume) |

### 0x00 handshake

The handshake is sent once per connection, when the server is ready to stream: for a fresh
session after the system prompt has been prefilled and pinned, and for a restore after the
snapshot has been written back into the model. The client should not send audio before the
handshake. On a restore, the `restored` event immediately follows the handshake. The scripted
client measures `reconnect_ms` from the start of `ws_connect` to the handshake, so the measurement
includes any wait on the server lock as well as the prefill or the restore.

The server checks that the client is still connected immediately before sending the handshake. If
the client has left, the server logs "client left before the handshake; nothing saved" and ends the
session without saving.

### 0x01 audio

From client to server, the server's receive loop feeds the payload of every `0x01` message into
an `OpusStreamReader`. The model loop reads the decoded PCM, buffers it, and runs one model step for
every full 1920-sample (80 ms) frame. The model steps only when audio arrives, so if the client
sends nothing, the model takes no steps. Any other binary kind from the client, and any text
(non-binary) WebSocket message, is ignored.

From server to client, for each step that produces output, the server decodes the model's 8 audio
codebooks with Mimi and appends the PCM to an `OpusStreamWriter`, and a send loop forwards the Opus
bytes available from the writer as `0x01` messages. Packetization is determined by the Opus writer,
so `0x01` boundaries do not coincide with model frames.

The scripted client encodes 80 ms PCM frames with its own `OpusStreamWriter` and sends
`b"\x01" + bytes` whenever the writer has data (`_Conn.send_frame`).

### 0x02 text

After each model step, if the text token is not `0` or `3` (the server filters both; `3` is the
text padding id in PersonaPlex's loader config), the server sends the SentencePiece piece for it
with `▁` replaced by a space. At most one text message is sent per audio chunk processed. Pieces
are subword fragments rather than words or sentences:

```
0x02 " You"
0x02 " mentioned"
0x02 " 3"
0x02 " years"
```

The token boundaries in this illustration are invented; the words are from a restored transcript
quoted in the paper (Table IV, Section V-D). The client concatenates the pieces to obtain the
transcript, and this text stream is what the experiments score
([05-experiments.md](05-experiments.md)).

### 0x03 event

A UTF-8 JSON object with a `type` field, added by duplexresume and described in the next
section.

## 4. JSON events (kind 0x03)

The server emits two event types.

### `restored`

Sent right after the handshake on a successful restore.

| Field | Type | Meaning |
|---|---|---|
| `type` | `"restored"` | |
| `restore_ms` | float | Time spent in `snapshot.restore()`: staging, checks, in-place copies, RNG restore, GPU sync. Does not include finding the entry, nor (for a cold disk restore) reading the manifest and extra file in `load_snapshot`. |
| `snapshot_bytes` | int | Bytes stored in the snapshot (`Snapshot.nbytes`: trimmed tensors, fp8 scales included; RNG state not counted). |
| `tier` | `"gpu"`, `"cpu"` or `"disk"` | The tier the snapshot was saved to. |
| `fp8` | bool | Whether its KV caches were stored as float8. |
| `frames_seen` | int | LMGen's frame count at save time, system prompt included. |
| `source` | `"memory"` or `"disk-cold"` | `memory`: found in this process's session store. `disk-cold`: not in the store, rebuilt from disk files written by an earlier server process. |
| `lock_wait_ms` | float | How long this connection waited for the session lock, usually because the previous session's save was still running. |

On `resume=hybrid` the event carries five more fields, and `restore_ms` is the sum of both
restores when the splice was applied.

| Field | Type | Meaning |
|---|---|---|
| `hybrid_applied` | bool | `true` if the ring had wrapped and the new prefix was spliced in; `false` if the reconnect was a plain restore |
| `pinned_frames_before` | int | Pinned frames of the saved session (121 in the experiments) |
| `pinned_frames_after` | int | Pinned frames of the new prompt (158 in the experiments); equal to `pinned_frames_before` when not applied |
| `ring_dropped` | int | Oldest ring entries discarded per layer to make room for the longer prefix (37 in the experiments) |
| `hybrid_ms` | float | Prefill of the new prompt plus the splice, including the device sync; 0 when not applied |

### `error`

Sent instead of the handshake when a request cannot be served. The server sends the event, then
closes the WebSocket.

| Field | Type | Meaning |
|---|---|---|
| `type` | `"error"` | |
| `code` | string | One of the codes in [Section 6](#6-error-cases). |

There are no other event types. In particular, no event reports a successful save; saves are
recorded only in the server's metrics log
([02-architecture.md](02-architecture.md#8-metrics-log)).

## 5. Session IDs

A session ID must match `[A-Za-z0-9_-]{1,64}` in full (`valid_session_id` in
[`../src/duplexresume/session_store.py`](../src/duplexresume/session_store.py); `fullmatch` is
used, so a trailing newline is rejected). The docstring states the purpose of the rule as "safe as
a file name, nothing else." The disk tier uses the ID as the stem of its file names, and the
cold-load path builds `snapshot_dir / session_id` directly, which is safe only because of this
check. An invalid ID is rejected with `invalid_session_id` before any other check.

Session IDs are chosen by the client. The server does not issue them and does not associate them
with any identity, so any party that can reach the server and knows an ID and the prompts can
restore that session. The scripted client uses its run ID, for example `restore-cpu-fp8-200-s3`.

The behavior for each combination of parameters is as follows.

| `session_id` | `resume` | On connect | When the session ends |
|---|---|---|---|
| absent | `fresh` | System prompt | Nothing saved |
| present | `fresh` | System prompt (a stored entry for the ID is not consulted) | Saved under the ID, replacing any earlier entry |
| present | `restore` | Saved state written back | Saved again under the ID, replacing the entry it came from |
| present | `hybrid` | Saved state written back; after the wrap, the new prompt's prefix spliced in | Saved again under the ID, with the fingerprint of the new prompt |
| absent | `restore` or `hybrid` | `invalid_request` | |

A server started with `--no-save` (`save_sessions=False`) never saves, whatever the request; it
only restores snapshots that another server wrote to its `--snapshot-dir`.

## 6. Error cases

| Code | When | Checked |
|---|---|---|
| `invalid_session_id` | `session_id` present and not 1 to 64 of `A-Za-z0-9-_` | First, before the lock |
| `invalid_request` | `resume` not `fresh`/`restore`/`hybrid`; `tier` not `gpu`/`cpu`/`disk`; `precision` not `bf16`/`fp8`; `resume=restore` or `resume=hybrid` without `session_id`; `seed` not an integer; `voice_prompt` not a bare file name or not a file in the voice prompt directory | Before the lock |
| `session_not_found` | `resume=restore` or `hybrid` and the ID is neither in the store (or has expired there) nor on disk with a manifest younger than the TTL | Under the lock |
| `prompt_mismatch` | `resume=restore` and the request's fingerprint differs from the saved one; `resume=hybrid` and the voice fingerprint differs or was not saved | Under the lock |
| `prompt_too_long` | Fresh session, or a hybrid reconnect after the wrap, whose system prompt needs more frames than `--max-pinned-frames`. PersonaPlex raises a `ValueError` mentioning `--max-pinned-frames` from `PinnedRingKVCache.pin`; the server matches that text. For a hybrid reconnect the stored snapshot is kept, so a later plain restore still succeeds. | Under the lock, during prefill |

All five are sent before the handshake and are followed by a close.

Two failure conditions are not reported by an error event (see also
[02-architecture.md](02-architecture.md#9-known-gaps-in-the-code)). The first is a snapshot that
does not fit the modules (`SnapshotMismatch` from `restore`), or a disk manifest that is unreadable
or has an unknown version; the code does not catch these, so the session task ends with the
exception and no `0x03` event is sent. The second is a failed save. The client has already left,
so the server logs `save_failed` and drops the session's earlier entry and its files, and a later
restore receives `session_not_found`.

`client.py` also defines four error labels of its own, which indicate that the server is down or
unresponsive rather than a protocol result: `connect_failed`, `handshake_timeout` (no handshake
within 300 s), `closed` (closed before the handshake without an error event) and `server_closed`
(closed mid-stream). The experiment runner does not record runs that end with these labels
(`is_infra_error`).

## 7. Lifecycle: connect, disconnect, reconnect

### Connect

1. The client opens the WebSocket with its query string.
2. The server validates the query (errors are listed in Section 6).
3. The server waits for the session lock. Only one session is live at a time, and a second
   connection waits at this point without a handshake.
4. For a fresh session, the server optionally seeds the RNG, loads the prompts, resets all three
   modules, prefills and pins the system prompt, and resets `mimi` again. For a restore, it looks
   up the entry, checks the fingerprint and writes the state back. For a hybrid reconnect, it
   checks the voice fingerprint, writes the state back and, if the ring has wrapped, splices in
   the new prompt's pinned prefix.
5. The server sends `0x00`, followed by `restored` if this was a restore.

### Talk

The client sends `0x01` audio continuously, and the server responds with `0x01` audio and `0x02`
text. Real-time pacing is the client's responsibility; the server takes a step whenever a full
frame of audio is available.

### Disconnect

A disconnect is any end of the stream, whether a clean WebSocket close, a network failure or an
error on send. When the receive loop ends (or a send fails), the server sets a close flag, stops
its loops and closes the socket. If the request carried a `session_id`, the server then proceeds
as follows.

1. Audio buffered but short of a full frame is discarded (logged as `dropped_samples`).
2. The streaming state is captured to the requested `tier` and `precision`, in a worker thread,
   while the server still holds the session lock.
3. The entry is stored under the ID, replacing any earlier one; the store may evict expired or
   old sessions to make room.

No action by the client is required for the save. The scripted client drains before it closes,
waiting until no server message has arrived for 0.25 s (at most 5 s), so that the model's reply to
the last frames is received. In the logged runs no audio samples were dropped at the disconnect
(paper, Section III-B).

### Gap

No messages are exchanged and the model takes no steps. The saved entry persists until its TTL
(default 900 s) expires, it is evicted to make room (default 4 sessions), or it is replaced. Where
its bytes are held depends on the tier
([02-architecture.md](02-architecture.md#7-where-state-lives-during-a-gap)).

### Reconnect

The client opens a new WebSocket with:

- the same `session_id`;
- `resume=restore`;
- the same `text_prompt` and `voice_prompt` (for the fingerprint);
- the `tier` and `precision` for the next save.

If the previous session's save is still running, the reconnect waits on the lock and reports the
wait as `lock_wait_ms`. The server looks up the ID in its store and, if it is absent, tries the
disk (`source: "disk-cold"`). The disk lookup succeeds after a server restart if the disk-tier
files and manifest are present and the save is younger than the TTL by wall-clock time. The server
then checks the fingerprint, restores the state, sends `0x00` and `restored`, and streaming
continues from the frame at which it stopped.

A restore does not consume the snapshot. The entry remains unchanged until the restored session
ends and is saved again.

A hybrid reconnect differs in three respects. It sends `resume=hybrid` and a new `text_prompt`,
and it is checked against the voice fingerprint. After the restore, if the ring has wrapped, the
server prefills the new prompt, restores the snapshot again and splices the new pinned prefix into
it before the handshake, so the handshake arrives about 0.5 s later than for a plain restore. The
`restored` event reports whether the splice was applied.

A reconnect may also go to a different server. A server that finds the session in neither its
store nor its own `--snapshot-dir` answers `session_not_found`, so the snapshot must be in a
directory that both servers read. In the cross-machine experiment that directory is on the Modal
Volume, the second server runs with `--no-save`, and the client reconnects to it over `wss://`
through a Modal tunnel ([02-architecture.md](02-architecture.md#experiment-runner-and-modal-app-experimentpy-modal_apppy)).

## 8. Worked examples

The examples use the fictional interview from `../scripts/interview_v1.yaml`. Values written as
`<...>` are placeholders, not measurements.

### Fresh session that will be saved to the CPU tier

```
GET /api/chat?text_prompt=You%20are%20Priya%2C%20a%20friendly%20technical%20interviewer%20at%20Northwind%20Robotics.%20...
             &voice_prompt=NATF2.pt&seed=1&session_id=restore-cpu-060-s1&tier=cpu&precision=bf16
```

```
server -> client  00                              handshake
client -> server  01 <opus bytes>                 user audio
server -> client  01 <opus bytes>                 model audio
server -> client  02 " Hi"                        text piece
...
client closes the WebSocket
                                                  server: capture to pinned CPU memory, store
```

### Reconnect and restore

```
GET /api/chat?text_prompt=<same as before>&voice_prompt=NATF2.pt&seed=1
             &session_id=restore-cpu-060-s1&resume=restore&tier=cpu
```

```
server -> client  00
server -> client  03 {"type": "restored", "restore_ms": <float>, "snapshot_bytes": <int>,
                      "tier": "cpu", "fp8": false, "frames_seen": <int>,
                      "source": "memory", "lock_wait_ms": <float>}
client -> server  01 <opus bytes>
server -> client  01 <opus bytes>
...
```

The scripted client's `restore-*` modes produce this request (`_reconnect_params`:
`{**base, "session_id": rid, "resume": "restore", **snapshot_params(mode)}`, where `base` holds
`text_prompt`, `voice_prompt` and `seed`). For scale, the smoke session in
`../results-summary/smoke/pace_check.txt` reports a GPU-tier restore at 60 s with a 629.9 MiB
snapshot, 22.6 ms restore and 40.4 ms reconnect.

### Error: restore with a different role

```
GET /api/chat?text_prompt=<a different prompt>&voice_prompt=NATF2.pt
             &session_id=restore-cpu-060-s1&resume=restore
```

```
server -> client  03 {"type": "error", "code": "prompt_mismatch"}
server closes the WebSocket
```

### Error: restore of an unknown or expired session

```
server -> client  03 {"type": "error", "code": "session_not_found"}
server closes the WebSocket
```

### Error: bad parameters

```
GET /api/chat?session_id=../etc&...          ->  03 {"type": "error", "code": "invalid_session_id"}
GET /api/chat?resume=restore&voice_prompt=NATF2.pt
                                             ->  03 {"type": "error", "code": "invalid_request"}
GET /api/chat?voice_prompt=../voices/NATF2.pt -> 03 {"type": "error", "code": "invalid_request"}
```

### Text-replay reconnect (the baseline, no restore)

The `text` mode does not use sessions. It opens a fresh session whose `text_prompt` is the role
followed by a summary (`build_resume_prompt` in `prompt.py`), a simple form of summary-based
dialogue memory ([Wang et al., 2023](10-references.md#recsum);
[MemGPT (Packer et al., 2023)](10-references.md#memgpt)). The facts are taken from the script
rather than produced by a model, which makes this a best case for text replay (paper, Section
III-D).

```
<role prompt>
Questions already asked: <questions the model asked before the drop>
What the candidate told you: <facts from the script so far>
Continue the interview; do not greet again.
```

If that prompt no longer fits the pinned cap, the server answers `prompt_too_long`.

### Hybrid reconnect

The `hybrid-gpu` mode reconnects to the saved session with `resume=hybrid` and a `text_prompt`
built by `build_hybrid_prompt`: the role followed by the facts, without the list of questions and
without "do not greet again", because the restored dialogue state already holds them. The summary
contains every fact stated up to the boundary, not only those that have left the window, and it is
taken from the script, as for text replay.

```
GET /api/chat?text_prompt=<role prompt>%0AWhat%20the%20candidate%20told%20you%3A%20<facts>
             &voice_prompt=NATF2.pt&seed=1&session_id=hybrid-gpu-200-s1&resume=hybrid&tier=gpu&precision=bf16
```

```
server -> client  00
server -> client  03 {"type": "restored", "restore_ms": <float>, "snapshot_bytes": <int>,
                      "tier": "gpu", "fp8": false, "frames_seen": <int>,
                      "source": "memory", "lock_wait_ms": <float>,
                      "hybrid_applied": true, "pinned_frames_before": 121,
                      "pinned_frames_after": 158, "ring_dropped": 37, "hybrid_ms": <float>}
```

The pinned frame counts are those recorded in every wrapped run of the hybrid experiment
([`../results-summary/hybrid/runs.jsonl`](../results-summary/hybrid/runs.jsonl)).

## 9. Differences from PersonaPlex's server

The server's docstring describes it as based on `handle_chat` in PersonaPlex's `moshi/server.py`
at commit `16419a2`, with "the same query parameters, wire protocol, one-session-at-a-time lock and
receive/model/send loops." duplexresume adds the following:

- query parameters `session_id`, `resume`, `tier` (and `precision` in the code);
- message kind `0x03` with the `restored` and `error` events;
- saving the state on disconnect and restoring it on `resume=restore`, or restoring it and
  splicing a new pinned prompt into it on `resume=hybrid`;
- a standby mode that never saves (`--no-save`);
- the JSONL metrics log.

Because kinds `0x00` to `0x02` are unchanged, a client written for PersonaPlex's server can
communicate with this one provided that it sends a valid `voice_prompt`. Such a client never sends
a `session_id`, so nothing is saved, and it can ignore `0x03` messages.
