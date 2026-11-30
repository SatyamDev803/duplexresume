"""Modal app: run the PersonaPlex server and the experiment client in ONE container.

Modal rules for this project: Functions only (no Sandboxes, 3x price), no region pinning
(1.15 to 1.75x), long timeouts, a Volume for weights and results. Modal can preempt a
function; the experiment runner saves each run as it finishes and resumes on retry.

One-time setup:
    modal setup                                   # account and card
    modal secret create huggingface-secret HF_TOKEN=<token>   # after accepting the licence
    # render the user's voice first, so results/audio/ exists locally

Runs:
    modal run modal_app.py::smoke                 # ~2 h on an A100 40GB
    modal run modal_app.py::experiment --pace <p>        # main.yaml, 50 runs
    modal run modal_app.py::experiment --config experiments/age_sweep.yaml --pace <p>   # 90 runs
    modal run modal_app.py::sweep                 # one cap_sweep call per cap (not run yet)
    modal run modal_app.py::talk --minutes 20     # live chat in the browser (link in the logs)
    modal run modal_app.py::experiment --config experiments/newproc.yaml     # not run yet
    modal volume get duplexresume-data results ./results-modal   # pull results to the Mac

Pace: 1 = real time. Use a faster pace (under 1) only if the smoke test reports
`pace_check (...): same` for it, and keep pace x 80 ms above the smoke test's step p95. The pace
is saved in each results directory's config.yaml; resume with the same --pace.
"""

from __future__ import annotations

import time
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
            run_matrix(cfg, url, Path(results_dir), on_run_done=volume.commit, restart=restart)
        )
    finally:
        stop()
        volume.commit()
    return summarize(Path(results_dir))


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
