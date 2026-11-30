"""Modal app: run the PersonaPlex server and the experiment client in ONE container.

Modal rules for this project: Functions only (no Sandboxes, 3x price), no region pinning
(1.15 to 1.75x), long timeouts, a Volume for weights and results. Modal can preempt a
function; the experiment runner saves each run as it finishes and resumes on retry.

Owner's one-time setup (never done by Claude):
    modal setup                                   # account and card
    modal secret create huggingface-secret HF_TOKEN=<token>   # after accepting the licence
    # render the user's voice first (Task 7), so results/audio/ exists locally

Runs:
    modal run modal_app.py::smoke                 # Dec 6-8: ~2 h A100 40GB
    modal run modal_app.py::experiment            # Dec 14-21: main.yaml, ~6-7 h
    modal run modal_app.py::sweep                 # Jan: one cap_sweep call per cap
    modal run modal_app.py::experiment --config experiments/age_sweep.yaml   # Dec
    modal run modal_app.py::experiment --config experiments/newproc.yaml     # Jan
    modal volume get duplexresume-data results ./results-modal   # pull results to the Mac
"""

from __future__ import annotations

import time
from pathlib import Path

import modal

APP_NAME = "duplexresume"
GPU = "A100-40GB"
SECRET_NAME = "huggingface-secret"  # holds HF_TOKEN; created by the owner
VOLUME_NAME = "duplexresume-data"
DATA = "/data"
ROOT = "/root/duplexresume"
PORT = 8998
LOCAL = Path(__file__).parent

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")  # the PersonaPlex dependency is a git URL
    .uv_sync(str(LOCAL), frozen=True)  # exact versions from uv.lock
    .env({"HF_HOME": f"{DATA}/hf", "PYTHONPATH": f"{ROOT}/src", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(LOCAL / "src", f"{ROOT}/src")
    .add_local_dir(LOCAL / "scripts", f"{ROOT}/scripts")
    .add_local_dir(LOCAL / "experiments", f"{ROOT}/experiments")
)
if (LOCAL / "results" / "audio").exists():  # the rendered interview (git-ignored)
    image = image.add_local_dir(LOCAL / "results" / "audio", f"{ROOT}/results/audio")

app = modal.App(APP_NAME, image=image)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
common = {
    "gpu": GPU,
    "volumes": {DATA: volume},
    "secrets": [modal.Secret.from_name(SECRET_NAME)],
}


def _start_server(max_pinned_frames: int, metrics_log: str):
    """duplexresume-server on localhost in this container; returns once it accepts
    connections (the first call also downloads ~17 GB of weights into the Volume)."""
    import socket
    import subprocess
    import sys

    proc = subprocess.Popen(
        [
            sys.executable, "-m", "duplexresume.cli",
            "--host", "localhost", "--port", str(PORT),
            "--max-pinned-frames", str(max_pinned_frames),
            "--snapshot-dir", "/tmp/snapshots",  # container-local disk, not the network Volume
            "--metrics-log", metrics_log,
        ],
        cwd=ROOT,
    )
    deadline = time.time() + 45 * 60
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited with code {proc.returncode}")
        try:
            socket.create_connection(("localhost", PORT), timeout=1).close()
            return proc
        except OSError:
            time.sleep(2)
    proc.kill()
    raise TimeoutError("server did not start in 45 minutes")


def _run_matrix(cfg, results_dir: str) -> str:
    import asyncio

    from duplexresume.experiment import run_matrix, saved_since, summarize

    metrics_log = f"{results_dir}/server.jsonl"
    server = {"proc": None, "started": 0.0}

    def start() -> None:
        server["started"] = time.time()
        server["proc"] = _start_server(cfg.max_pinned_frames, metrics_log)

    def stop() -> None:
        proc = server["proc"]
        if proc is not None and proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=60)

    async def restart(session_id: str) -> None:
        """restore-disk-newproc: wait until this process has saved the session (its disk
        snapshot is complete), then replace the process. The new one loads the model again
        and finds the session only through its snapshot files in /tmp/snapshots."""
        deadline = time.time() + 120
        while not saved_since(Path(metrics_log), session_id, since=server["started"]):
            if time.time() > deadline:
                raise TimeoutError(f"session {session_id} was not saved within 120 s")
            await asyncio.sleep(0.1)
        await asyncio.to_thread(stop)
        await asyncio.to_thread(start)

    start()
    try:
        url = f"ws://localhost:{PORT}/api/chat"
        asyncio.run(
            run_matrix(cfg, url, Path(results_dir), pace=1.0, on_run_done=volume.commit, restart=restart)
        )
    finally:
        stop()
        volume.commit()
    return summarize(Path(results_dir))


@app.function(**common, timeout=3 * 3600)
def smoke() -> str:
    """Task 9: save/restore equality per tier (CUDA graphs on and off), snapshot size,
    step-time p95 and peak memory on the A100 40GB, then one restore-gpu session."""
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

    from duplexresume.experiment import MatrixConfig

    timed = Path(f"{ROOT}/results/audio/interview_v1.timed.yaml")
    if not timed.exists():
        return f"smoke results in {out_dir}; session test skipped (render the script first)"
    cfg = MatrixConfig(
        name="smoke-session", script=timed, max_pinned_frames=512, seeds=[1],
        disconnect_at_s=[60.0], gap_s=5.0, modes=["restore-gpu"],
    )
    return _run_matrix(cfg, f"{out_dir}/session")


@app.function(**common, timeout=10 * 3600, retries=modal.Retries(max_retries=3))
def experiment(config: str = "experiments/main.yaml") -> str:
    """The main experiment; a retried (preempted) call resumes in the same results dir."""
    from duplexresume.experiment import load_config

    cfg = load_config(Path(ROOT) / config)
    return _run_matrix(cfg, f"{DATA}/results/{cfg.name}")


@app.function(**common, timeout=3 * 3600, retries=modal.Retries(max_retries=3))
def cap_sweep(cap: int) -> str:
    """One pinned-prompt cap: the server starts with --max-pinned-frames <cap>."""
    from duplexresume.experiment import load_config

    cfg = load_config(Path(ROOT) / "experiments" / "cap_sweep.yaml")
    cfg.max_pinned_frames = cap
    cfg.name = f"cap_sweep-{cap}"
    return _run_matrix(cfg, f"{DATA}/results/{cfg.name}")


@app.local_entrypoint()
def sweep(caps: str = "512,768,1024") -> None:
    for table in cap_sweep.map([int(c) for c in caps.split(",")]):
        print(table)
