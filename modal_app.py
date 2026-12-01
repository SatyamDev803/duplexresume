"""Modal app: run the PersonaPlex server and the experiment client in ONE container
(restore-disk-remote adds a second container with a standby server on another machine).

Modal rules for this project: Functions only (no Sandboxes, 3x price), no region pinning
(1.15 to 1.75x), long timeouts, a Volume for weights and results. Modal can preempt a
function; the experiment runner saves each run as it finishes and resumes on retry.

One-time setup:
    modal setup                                   # account and card
    modal secret create huggingface-secret HF_TOKEN=<token>   # after accepting the licence
    # results/audio/ (the rendered user voice) is in the repository; re-render only to change it

Runs:
    modal run modal_app.py::smoke                 # ~2 h on an A100 40GB
    modal run modal_app.py::experiment --pace <p>        # main.yaml, 50 runs
    modal run modal_app.py::experiment --config experiments/age_sweep.yaml --pace <p>   # 90 runs
    modal run modal_app.py::sweep                 # one cap_sweep call per cap
    modal run modal_app.py::talk --minutes 20     # live chat in the browser (link in the logs)
    modal run modal_app.py::experiment --config experiments/newproc.yaml     # restart between runs
    modal run modal_app.py::experiment --config experiments/remote.yaml      # two GPU containers
    modal volume get duplexresume-data results ./results-modal   # pull results to the Mac

Pace: 1 = real time. Use a faster pace (under 1) only if the smoke test reports
`pace_check (...): same` for it, and keep pace x 80 ms above the smoke test's step p95. The pace
is saved in each results directory's config.yaml; resume with the same --pace.
"""

from __future__ import annotations

import contextlib
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import modal

APP_NAME = "duplexresume"
GPU = "A100-40GB"
SECRET_NAME = "huggingface-secret"  # holds HF_TOKEN
VOLUME_NAME = "duplexresume-data"
DATA = "/data"
ROOT = "/root/duplexresume"
PORT = 8998
LOCAL = Path(__file__).parent
LOCAL_SNAPSHOTS = "/tmp/snapshots"  # container-local disk, not the network Volume
# restore-disk-remote: disk snapshots go to <XFER_DIR>/<experiment name> on the Volume, where
# the standby container (another machine) can read them after a `volume.reload()`.
XFER_DIR = f"{DATA}/xfer-snapshots"
STANDBY_POLL_S = 0.1  # how often each side reads the shared modal.Dict
STANDBY_BOOT_S = 50 * 60  # the standby loads the model like any server (_wait_for_port: 45 min)
STANDBY_RELOAD_S = 300.0  # one Volume reload on the standby, acknowledged
STANDBY_STOP_S = 300.0
STANDBY_BEAT_S = 10.0  # A bumps the shared "beat" counter this often while it runs
STANDBY_LIVENESS_S = 120.0  # B stops on its own once the beat has not changed for this long

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")  # the PersonaPlex dependency is a git URL
    .uv_sync(str(LOCAL), frozen=True)  # exact versions from uv.lock
    .env({"HF_HOME": f"{DATA}/hf", "PYTHONPATH": f"{ROOT}/src", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(LOCAL / "src", f"{ROOT}/src")
    .add_local_dir(LOCAL / "scripts", f"{ROOT}/scripts")
    .add_local_dir(LOCAL / "experiments", f"{ROOT}/experiments")
)
if (LOCAL / "results" / "audio").exists():  # the rendered interview (committed)
    image = image.add_local_dir(LOCAL / "results" / "audio", f"{ROOT}/results/audio")

app = modal.App(APP_NAME, image=image)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
common = {
    "gpu": GPU,
    "volumes": {DATA: volume},
    "secrets": [modal.Secret.from_name(SECRET_NAME)],
}


def _start_server(
    max_pinned_frames: int,
    metrics_log: str,
    snapshot_dir: str = LOCAL_SNAPSHOTS,
    host: str = "localhost",
    save: bool = True,
):
    """duplexresume-server in this container (on localhost unless `host` says otherwise);
    returns once it accepts connections (the first call also downloads ~17 GB of weights
    into the Volume). `save=False` starts a standby that never writes snapshots."""
    import subprocess
    import sys

    proc = subprocess.Popen(
        [
            sys.executable, "-m", "duplexresume.cli",
            "--host", host, "--port", str(PORT),
            "--max-pinned-frames", str(max_pinned_frames),
            "--snapshot-dir", snapshot_dir,
            "--metrics-log", metrics_log,
            *([] if save else ["--no-save"]),
        ],
        cwd=ROOT,
    )
    _wait_for_port(proc)
    return proc


def _wait_for_port(proc, limit_s: float = 45 * 60) -> None:
    """Return once the server process accepts connections on PORT; kill it on timeout."""
    import socket

    deadline = time.time() + limit_s
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited with code {proc.returncode}")
        try:
            socket.create_connection(("localhost", PORT), timeout=1).close()
            return
        except OSError:
            time.sleep(2)
    proc.kill()
    raise TimeoutError(f"server did not start in {limit_s / 60:.0f} minutes")


def _stop_process(proc) -> None:
    if proc is not None and proc.poll() is None:
        proc.terminate()
        proc.wait(timeout=60)


def _run_matrix(cfg, results_dir: str) -> str:
    import asyncio
    import shutil

    from duplexresume.client import REMOTE
    from duplexresume.experiment import run_matrix, saved_since, summarize

    metrics_log = f"{results_dir}/server.jsonl"
    remote = REMOTE in cfg.modes
    # With restore-disk-remote every disk snapshot of the experiment (the restore-disk
    # control's too) is written to the Volume, so both modes save to the same storage.
    snapshot_dir = f"{XFER_DIR}/{cfg.name}" if remote else LOCAL_SNAPSHOTS
    server = {"proc": None, "started": 0.0}

    def start() -> None:
        server["started"] = time.time()
        server["proc"] = _start_server(cfg.max_pinned_frames, metrics_log, snapshot_dir)

    def stop() -> None:
        _stop_process(server["proc"])

    async def wait_saved(session_id: str) -> None:
        """Return once this server process has saved the session (its disk snapshot is
        complete); stopping or sharing it earlier would lose or tear the save."""
        deadline = time.time() + 120
        while not saved_since(Path(metrics_log), session_id, since=server["started"]):
            if time.time() > deadline:
                raise TimeoutError(f"session {session_id} was not saved within 120 s")
            await asyncio.sleep(0.1)

    async def restart(session_id: str) -> None:
        """restore-disk-newproc: after the save, replace the process. The new one loads the
        model again and finds the session only through its snapshot files in /tmp/snapshots."""
        await wait_saved(session_id)
        await asyncio.to_thread(stop)
        await asyncio.to_thread(start)

    with _spawn_standby(cfg, results_dir, snapshot_dir) if remote else contextlib.nullcontext() as standby_b:

        async def relocate(session_id: str) -> str:
            """restore-disk-remote: after the save, hand the session to the standby (commit,
            its Volume reload) and return its URL. It cold-loads the snapshot on reconnect."""
            await wait_saved(session_id)
            return await asyncio.to_thread(standby_b.take, session_id)

        start()
        try:
            hooks = {"restart": restart}
            if standby_b is not None:
                standby_b.wait_ready()  # boot time is not part of any reconnect
                hooks["relocate"] = relocate
            url = f"ws://localhost:{PORT}/api/chat"
            asyncio.run(run_matrix(cfg, url, Path(results_dir), on_run_done=volume.commit, **hooks))
        finally:
            stop()
            if remote:  # the next attempt redoes unfinished runs from their first connection
                shutil.rmtree(snapshot_dir, ignore_errors=True)
            volume.commit()
    return summarize(Path(results_dir))


class _Standby:
    """Container A's side of the standby (container B, `standby` below), through a shared
    modal.Dict: B publishes "url"; the protocol (request, ack, beat) is described in
    duplexresume.standby."""

    def __init__(self, control: modal.Dict, call: modal.FunctionCall) -> None:
        self.control = control
        self.call = call
        self.last_id = 0

    def wait_ready(self) -> None:
        """Block until B's server has loaded the model and B has published its URL."""
        deadline = time.time() + STANDBY_BOOT_S
        while self.control.get("url") is None:
            self._check_running()
            if time.time() > deadline:
                raise TimeoutError(f"the standby was not ready in {STANDBY_BOOT_S / 60:.0f} minutes")
            time.sleep(5)

    def take(self, session_id: str) -> str:
        """Make the session's snapshot, already saved by this container's server, visible
        on B: commit the Volume here, have B reload it, wait for B's answer. Returns B's
        websocket URL."""
        volume.commit()
        request_id = self._send({"op": "reload", "session_id": session_id})
        deadline = time.time() + STANDBY_RELOAD_S
        while True:
            ack = self.control.get("ack")
            if ack is not None and ack["id"] == request_id:
                break
            self._check_running()
            if time.time() > deadline:
                raise TimeoutError(f"the standby did not reload the Volume within {STANDBY_RELOAD_S:.0f} s")
            time.sleep(STANDBY_POLL_S)
        if ack["error"] is not None:
            raise RuntimeError(f"the standby could not reload the Volume: {ack['error']}")
        return ack["url"]

    def stop(self) -> None:
        """Ask B to stop and wait for it to end; cancel it otherwise. Never raises, so the
        error that ended the experiment, if any, is the one reported."""
        try:
            self._send({"op": "stop"})
            self.call.get(timeout=STANDBY_STOP_S)
        except Exception as error:  # noqa: BLE001 - B may have failed or be stuck: cancel it
            print(f"standby did not stop cleanly ({error!r}); cancelling it", flush=True)
            with contextlib.suppress(Exception):
                self.call.cancel()

    def _send(self, request: dict) -> int:
        self.last_id += 1
        self.control["request"] = {"id": self.last_id, **request}
        return self.last_id

    def _check_running(self) -> None:
        """Raise if B has ended (its error, if it failed); return while it runs."""
        try:
            self.call.get(timeout=0)
        except TimeoutError:  # no result yet: still running
            return
        raise RuntimeError("the standby ended before the experiment did")


@contextlib.contextmanager
def _spawn_standby(cfg, results_dir: str, snapshot_dir: str) -> Iterator[_Standby]:
    """Spawn container B for the whole experiment (a warm standby) and stop it at the end.
    The stop request covers every way this block exits; the beat covers the ways it never
    exits (this container preempted or replaced): B stops on its own once the beat has not
    changed for STANDBY_LIVENESS_S (duplexresume.standby)."""
    with modal.Dict.ephemeral() as control:
        control["beat"] = 0
        stop_beat = threading.Event()

        def beat() -> None:
            count = 0
            while not stop_beat.wait(STANDBY_BEAT_S):
                count += 1
                with contextlib.suppress(Exception):  # a missed beat is retried next time
                    control["beat"] = count

        threading.Thread(target=beat, name="standby-beat", daemon=True).start()
        log_path = f"{results_dir}/standby-server.jsonl"
        call = standby.spawn(control, cfg.max_pinned_frames, snapshot_dir, log_path)
        handle = _Standby(control, call)
        try:
            yield handle
        finally:
            handle.stop()
            stop_beat.set()


@app.function(**common, timeout=10 * 3600)
def standby(control: modal.Dict, max_pinned_frames: int, snapshot_dir: str, log_path: str) -> None:
    """Container B of restore-disk-remote: a server on another machine that restores
    sessions container A saved to `snapshot_dir` on the Volume (cold load, as after a
    restart) and never saves any itself (--no-save), so it never writes to the Volume while
    A does. Its port is exposed through a Modal tunnel (TLS, so the URL is wss://). Its
    metrics log stays on container-local disk, because `volume.reload()` fails while a file
    on the Volume is open, and is appended to `log_path` on the Volume at the end."""
    local_log = "/tmp/standby-server.jsonl"
    # 0.0.0.0: the tunnel's relay reaches the port from outside the loopback interface
    proc = _start_server(max_pinned_frames, local_log, snapshot_dir, host="0.0.0.0", save=False)
    try:
        with modal.forward(PORT) as tunnel:
            url = tunnel.url.replace("https://", "wss://", 1) + "/api/chat"
            control["url"] = url
            print(f"STANDBY_URL {url}", flush=True)
            from duplexresume.standby import answer_requests

            # On "reload": the server reads snapshot files only during a cold load, so none
            # is open now and the reload can make A's latest commit visible here.
            reason = answer_requests(
                control.get, control.__setitem__, volume.reload, proc.poll, url,
                liveness_s=STANDBY_LIVENESS_S, poll_s=STANDBY_POLL_S,
            )
            print(f"standby stopping: {reason}", flush=True)
    finally:
        _stop_process(proc)
        if Path(local_log).exists():
            Path(log_path).parent.mkdir(parents=True, exist_ok=True)
            with open(log_path, "a", encoding="utf-8") as out:
                out.write(Path(local_log).read_text(encoding="utf-8"))
            volume.commit()


@app.function(**common, timeout=3 * 3600)
def smoke(fast_pace: float = 0.5) -> str:
    """Smoke test: save/restore equality per tier (CUDA graphs on and off), snapshot size,
    step-time p95 and peak memory on the A100 40GB, then one restore-gpu session at pace 1
    and the same session at `fast_pace`: identical text and scores mean the experiments
    can run at that pace."""
    import os
    import subprocess
    import sys

    stamp = time.strftime("%Y%m%d-%H%M")
    out_dir = f"{DATA}/results/smoke-{stamp}"
    audio = f"{ROOT}/results/audio/interview_v1.wav"
    audio_args = ["--audio", audio] if Path(audio).exists() else []
    for label, extra_env in (("graphs", {}), ("no-graphs", {"NO_CUDA_GRAPH": "1"})):
        subprocess.run(
            [sys.executable, "scripts/smoke.py", "--out", f"{out_dir}/{label}.json", *audio_args],
            cwd=ROOT, env={**os.environ, **extra_env}, check=True,
        )
        volume.commit()

    from dataclasses import replace

    from duplexresume.experiment import MatrixConfig, same_outputs

    timed = Path(f"{ROOT}/results/audio/interview_v1.timed.yaml")
    if not timed.exists():
        return f"smoke results in {out_dir}; session test skipped (render the script first)"
    cfg = MatrixConfig(
        name="smoke-session", script=timed, max_pinned_frames=512, seeds=[1],
        disconnect_at_s=[60.0], gap_s=5.0, modes=["restore-gpu"],
    )
    table = _run_matrix(cfg, f"{out_dir}/session")
    _run_matrix(replace(cfg, name="smoke-session-fast", pace=fast_pace), f"{out_dir}/session-fast")
    differ = same_outputs(Path(f"{out_dir}/session"), Path(f"{out_dir}/session-fast"))
    check = "same" if not differ else f"DIFFERENT {differ}: keep pace 1"
    report = f"{table}\n\npace_check ({fast_pace} vs 1.0): {check}"
    Path(f"{out_dir}/pace_check.txt").write_text(report + "\n", encoding="utf-8")
    volume.commit()
    return report


@app.function(**common, timeout=10 * 3600, retries=modal.Retries(max_retries=3))
def experiment(config: str = "experiments/main.yaml", pace: float | None = None) -> str:
    """The main experiment; a retried (preempted) call resumes in the same results dir.
    `pace` overrides the config's (see the module docstring)."""
    from duplexresume.experiment import load_config

    cfg = load_config(Path(ROOT) / config)
    if pace is not None:
        cfg.pace = pace
    return _run_matrix(cfg, f"{DATA}/results/{cfg.name}")


@app.function(**common, timeout=3 * 3600, retries=modal.Retries(max_retries=3))
def cap_sweep(cap: int, pace: float | None = None) -> str:
    """One pinned-prompt cap: the server starts with --max-pinned-frames <cap>."""
    from duplexresume.experiment import load_config

    cfg = load_config(Path(ROOT) / "experiments" / "cap_sweep.yaml")
    if pace is not None:
        cfg.pace = pace
    cfg.max_pinned_frames = cap
    cfg.name = f"cap_sweep-{cap}"
    return _run_matrix(cfg, f"{DATA}/results/{cfg.name}")


TALK_MAX_MINUTES = 30


@app.function(**common, timeout=(TALK_MAX_MINUTES + 15) * 60)
def talk(minutes: int = 20) -> None:
    """Live conversation with PersonaPlex in the browser: NVIDIA's own server and web page
    (`moshi.server`, not duplexresume), behind a temporary HTTPS link (the browser needs
    HTTPS for the microphone). The link is printed in the app logs once the model has
    loaded; the function stops itself after `minutes` (at most 30), so a forgotten tab
    cannot keep the GPU billing."""
    import subprocess
    import sys

    minutes = max(1, min(int(minutes), TALK_MAX_MINUTES))
    proc = subprocess.Popen([sys.executable, "-m", "moshi.server", "--port", str(PORT)], cwd=ROOT)
    try:
        _wait_for_port(proc)
        with modal.forward(PORT) as tunnel:
            print(f"TALK_URL {tunnel.url}  (open in Chrome; stops in {minutes} min)", flush=True)
            deadline = time.time() + minutes * 60
            while time.time() < deadline and proc.poll() is None:
                time.sleep(5)
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=60)
    print("TALK_ENDED", flush=True)


@app.local_entrypoint()
def sweep(caps: str = "512,768,1024", pace: float = 1.0) -> None:
    values = [int(c) for c in caps.split(",")]
    for table in cap_sweep.map(values, kwargs={"pace": pace}):
        print(table)
