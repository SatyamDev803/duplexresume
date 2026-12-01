"""Experiment matrix runner: every (disconnect point, seed, mode) run, saved as it finishes.

Modal can preempt a function at any moment, so the runner is resumable: each run's line
is appended to runs.jsonl and fsynced as soon as the run ends, then `on_run_done` is
called (Modal passes `volume.commit`). Starting again on the same results directory skips
the runs already in runs.jsonl, drops a half-written last line and redoes that run.

    duplexresume-exp run experiments/main.yaml --url ws://localhost:8998/api/chat
    duplexresume-exp summarize results/<dir>
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import platform
import shutil
import statistics
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from importlib import metadata
from pathlib import Path
from typing import Any

import yaml

import duplexresume
from duplexresume.client import (
    MODES, NEWPROC, REMOTE, DisconnectPlan, Relocate, Restart, RunRecord, is_infra_error, run_id,
    run_session,
)
from duplexresume.prompt import extract_questions
from duplexresume.score import recall, regreeted, repeated_questions
from duplexresume.script import Script, load_script

REGREET_WINDOW_S = 10.0


class ConfigMismatch(Exception):
    """The results directory belongs to a different configuration."""


class ServerUnavailable(Exception):
    """The server could not be reached or stopped answering. The run is not recorded, so
    a retry (Modal restarts the function) redoes it instead of skipping it."""


@dataclass
class MatrixConfig:
    name: str
    script: Path
    max_pinned_frames: int
    seeds: list[int]
    disconnect_at_s: list[float]
    gap_s: float
    modes: list[str]
    probe: bool = False  # age sweep: probe right after the boundary, then end the run
    gpu_usd_per_s: float | None = None  # GPU price, for the cost-per-reconnect column
    # Seconds of wall time per second of script audio: 1 = real time, 0.5 = twice as fast,
    # 0 = as fast as the server answers. Model output is computed frame by frame, so a pace
    # under 1 changes cost, not results, while the server's step time stays under
    # pace x 80 ms (the Modal smoke test checks this; see `same_outputs`).
    pace: float = 1.0
    # Run a mode on only the first N seeds, e.g. {"fresh": 3}: for modes whose outcome
    # barely varies, or tiers that restore bit-identical state and are run for timing only.
    mode_seeds: dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["script"] = str(self.script)
        return data


@dataclass(frozen=True)
class PlannedRun:
    run_id: str
    mode: str
    at_s: float
    seed: int


def load_config(path: Path) -> MatrixConfig:
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg = MatrixConfig(
        name=str(raw["name"]),
        script=(path.parent / raw["script"]).resolve(),
        max_pinned_frames=int(raw["max_pinned_frames"]),
        seeds=[int(s) for s in raw["seeds"]],
        disconnect_at_s=[float(a) for a in raw["disconnect_at_s"]],
        gap_s=float(raw["gap_s"]),
        modes=[str(m) for m in raw["modes"]],
        probe=bool(raw.get("probe", False)),
        gpu_usd_per_s=float(raw["gpu_usd_per_s"]) if raw.get("gpu_usd_per_s") is not None else None,
        pace=float(raw.get("pace", 1.0)),
        mode_seeds={str(m): int(n) for m, n in (raw.get("mode_seeds") or {}).items()},
    )
    validate(cfg)
    return cfg


def validate(cfg: MatrixConfig) -> None:
    unknown = [m for m in cfg.modes if m not in MODES]
    if unknown:
        raise ValueError(f"unknown modes: {unknown}")
    if cfg.pace < 0:
        raise ValueError(f"pace must be 0 or more, got {cfg.pace}")
    stray = [m for m in cfg.mode_seeds if m not in cfg.modes]
    if stray:
        raise ValueError(f"mode_seeds names modes not in the config: {stray}")
    bad = {m: n for m, n in cfg.mode_seeds.items() if not 1 <= n <= len(cfg.seeds)}
    if bad:
        raise ValueError(f"mode_seeds must be between 1 and {len(cfg.seeds)}: {bad}")


def expand(cfg: MatrixConfig) -> list[PlannedRun]:
    """Disconnect point, then seed, then mode: the modes take turns, so slow drift on the
    GPU (heat, other tenants) hits every mode alike. A mode in `mode_seeds` runs on the
    first N seeds only."""
    return [
        PlannedRun(run_id(mode, at_s, seed), mode, at_s, seed)
        for at_s in cfg.disconnect_at_s
        for i, seed in enumerate(cfg.seeds)
        for mode in cfg.modes
        if i < cfg.mode_seeds.get(mode, len(cfg.seeds))
    ]


def env_info() -> dict[str, Any]:
    """Versions and hardware for env.json; every timing number is reported with these."""
    import torch

    cuda = torch.cuda.is_available()
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda if cuda else None,
        "gpu": torch.cuda.get_device_name(0) if cuda else None,
        "personaplex_commit": _personaplex_commit(),
        "duplexresume": duplexresume.__version__,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


def _personaplex_commit() -> str | None:
    try:
        direct = metadata.distribution("moshi-personaplex").read_text("direct_url.json")
    except metadata.PackageNotFoundError:
        return None
    if not direct:
        return None
    return json.loads(direct).get("vcs_info", {}).get("commit_id")


def score_run(record: RunRecord, script: Script) -> dict[str, Any]:
    """Scores from the text stream around the disconnect point.

    - recall: facts named between the boundary and the start of the turn after the probe
      (the probe turn and its reply window); in a probe run (age sweep), within the probe
      clip's speech and reply window;
    - repeated: questions after the boundary that closely match one asked before it;
    - regreeted: a greeting in the first 10 s after the boundary.
    A `none` run never disconnects; its text is split at the same boundary.
    """
    boundary = record.boundary_s if record.boundary_s is not None else math.inf
    if record.text_after or record.reconnect_ms is not None:
        before, after = record.text_before, record.text_after
    else:
        before = [(t, s) for t, s in record.text_before if t <= boundary]
        after = [(t, s) for t, s in record.text_before if t > boundary]
    if record.probe and script.probe_end_s is not None:
        window_end = boundary + script.probe_end_s + script.probe_reply_window_s
    else:
        window_end = _window_end(script, boundary)

    def text(items: list[tuple[float, str]], end: float = math.inf) -> str:
        return "".join(s for t, s in items if t < end)

    hits = recall(text(after, window_end), script.facts)
    repeated = repeated_questions(extract_questions(text(before)), extract_questions(text(after)))
    return {
        "recall": hits,
        "recall_rate": sum(hits.values()) / len(hits) if hits else None,
        "repeated": repeated,
        "repeat_count": len(repeated),
        "regreeted": regreeted(text(after, boundary + REGREET_WINDOW_S)),
    }


def _window_end(script: Script, boundary: float) -> float:
    starts = [t.start_s for t in script.turns]
    for j, start in enumerate(starts):
        if start is not None and math.isclose(start, boundary, abs_tol=1e-6):
            nxt = starts[j + 1] if j + 1 < len(starts) else None
            return nxt if nxt is not None else math.inf
    return math.inf


async def run_matrix(
    cfg: MatrixConfig,
    base_url: str,
    results_dir: Path,
    pace: float | None = None,
    on_run_done: Callable[[], None] | None = None,
    restart: Restart | None = None,
    relocate: Relocate | None = None,
) -> Path:
    """`restart` restarts the server (needed by restore-disk-newproc; see client.Restart).
    `relocate` hands the session to a server on another machine and returns its URL
    (needed by restore-disk-remote; see client.Relocate). `pace` overrides the config's
    pace; the pace used is saved in config.yaml, so a resume at a different pace raises
    ConfigMismatch instead of mixing paces in one table."""
    if pace is not None:
        cfg = replace(cfg, pace=pace)
    validate(cfg)
    if NEWPROC in cfg.modes and restart is None:
        raise ValueError(f"{NEWPROC} needs a restart hook that restarts the server")
    if REMOTE in cfg.modes and relocate is None:
        raise ValueError(f"{REMOTE} needs a relocate hook that returns another server's URL")
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    _claim(results_dir, cfg)
    if not (results_dir / "env.json").exists():
        _write_atomic(results_dir / "env.json", json.dumps(env_info(), indent=1))
    finished = _finished_runs(results_dir / "runs.jsonl")
    script = load_script(cfg.script)
    hooks: dict[str, dict[str, Any]] = {NEWPROC: {"restart": restart}, REMOTE: {"relocate": relocate}}

    for run in expand(cfg):
        if run.run_id in finished:
            continue
        out = results_dir / run.run_id
        if out.exists():
            shutil.rmtree(out)  # a run that started but never got its line
        plan = DisconnectPlan(at_s=run.at_s, gap_s=cfg.gap_s, mode=run.mode, probe=cfg.probe)  # type: ignore[arg-type]
        extra = hooks.get(run.mode, {})
        record = await run_session(base_url, script, plan, run.seed, out, pace=cfg.pace, **extra)
        infra = [e for e in record.errors if is_infra_error(e)]
        if infra:
            raise ServerUnavailable(f"{run.run_id}: {infra}")
        line = record.to_json()
        line.pop("text_before")
        line.pop("text_after")
        line["scores"] = score_run(record, script)
        _append_line(results_dir / "runs.jsonl", line)
        if on_run_done is not None:
            on_run_done()
    return results_dir


def same_outputs(a: Path, b: Path) -> list[str]:
    """Run IDs whose model text or scores differ between two results directories of the
    same runs (the smoke test runs one session at pace 1 and again at a faster pace). An
    empty list means the faster pace is safe to use for that session."""
    def load(results: Path) -> dict[str, tuple[str, str, Any]]:
        out = {}
        for raw in (Path(results) / "runs.jsonl").read_text(encoding="utf-8").splitlines():
            line = json.loads(raw)
            record = json.loads((Path(results) / line["run_id"] / "record.json").read_text(encoding="utf-8"))
            before = "".join(piece for _, piece in record["text_before"])
            after = "".join(piece for _, piece in record["text_after"])
            out[line["run_id"]] = (before, after, line["scores"])
        return out

    first, second = load(a), load(b)
    return sorted(rid for rid in first.keys() | second.keys() if first.get(rid) != second.get(rid))


def saved_since(metrics_log: Path, session_id: str, since: float) -> bool:
    """True once the server's metrics log has a `saved` line for `session_id` written at or
    after `since` (when the current server process started). Lines from older processes
    and a half-written last line are ignored."""
    try:
        text = Path(metrics_log).read_text(encoding="utf-8")
    except FileNotFoundError:
        return False
    for raw in text.splitlines():
        try:
            line = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if line.get("type") == "saved" and line.get("session_id") == session_id and line.get("t", 0) >= since:
            return True
    return False


def _claim(results_dir: Path, cfg: MatrixConfig) -> None:
    path = results_dir / "config.yaml"
    if path.exists():
        existing = yaml.safe_load(path.read_text(encoding="utf-8"))
        if existing != cfg.as_dict():
            raise ConfigMismatch(f"{results_dir} holds results for a different config")
        return
    _write_atomic(path, yaml.safe_dump(cfg.as_dict(), sort_keys=False))


def _finished_runs(path: Path) -> set[str]:
    """Run IDs with a complete line; rewrites the file without any torn line."""
    if not path.exists():
        return set()
    good: list[str] = []
    torn = False
    for raw in path.read_text(encoding="utf-8").splitlines():
        try:
            line = json.loads(raw)
            good.append(json.dumps(line))
        except json.JSONDecodeError:
            torn = True
    if torn:
        _write_atomic(path, "".join(g + "\n" for g in good))
    return {json.loads(g)["run_id"] for g in good}


def _append_line(path: Path, line: dict[str, Any]) -> None:
    with open(path, "a", encoding="utf-8") as out:
        out.write(json.dumps(line) + "\n")
        out.flush()
        os.fsync(out.fileno())


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as out:
        out.write(text)
        out.flush()
        os.fsync(out.fileno())
    os.replace(tmp, path)


def summarize(results_dir: Path) -> str:
    """Markdown table, one row per (mode, disconnect point)."""
    lines = [json.loads(r) for r in (Path(results_dir) / "runs.jsonl").read_text().splitlines()]
    config_path = Path(results_dir) / "config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
    rate = config.get("gpu_usd_per_s")
    order = {m: i for i, m in enumerate(MODES)}
    cells: dict[tuple[str, float], list[dict[str, Any]]] = {}
    for line in lines:
        cells.setdefault((line["mode"], line["at_s"]), []).append(line)

    header = (
        "| mode | at (s) | n | recall (mean ± sd) | repeats | re-greet | restore ms p50 "
        "| reconnect ms p50 | first audio ms p50 | snapshot MiB | errors |"
    )
    columns = 11
    if rate is not None:
        # GPU time one reconnect holds the (single-session) server: the reconnect itself,
        # minus waiting for the previous session's save, plus the server restart for
        # restore-disk-newproc or the relocation for restore-disk-remote.
        header += " $ per 1k reconnects |"
        columns += 1
    rows = [header, "|" + "---|" * columns]
    for (mode, at_s), runs in sorted(cells.items(), key=lambda kv: (kv[0][1], order.get(kv[0][0], 99))):
        rates = [r["scores"]["recall_rate"] for r in runs if r["scores"]["recall_rate"] is not None]
        if len(rates) > 1:
            recall_cell = f"{statistics.mean(rates):.2f} ± {statistics.stdev(rates):.2f}"
        else:  # one seed (a timing-only tier): no spread to report
            recall_cell = f"{rates[0]:.2f}" if rates else "-"
        mib = _median([r["snapshot_bytes"] / 2**20 for r in runs if r["snapshot_bytes"]])
        rows.append(
            "| " + " | ".join([
                mode,
                f"{at_s:.0f}",
                str(len(runs)),
                recall_cell,
                f"{statistics.mean(r['scores']['repeat_count'] for r in runs):.1f}",
                f"{sum(r['scores']['regreeted'] for r in runs) / len(runs):.0%}",
                _fmt(_median([r["restore_ms"] for r in runs if r["restore_ms"] is not None])),
                _fmt(_median([r["reconnect_ms"] for r in runs if r["reconnect_ms"] is not None])),
                _fmt(_median([r["first_audio_ms"] for r in runs if r["first_audio_ms"] is not None])),
                _fmt(mib),
                str(sum(1 for r in runs if r["errors"])),
                *([_cost(runs, rate)] if rate is not None else []),
            ]) + " |"
        )
    return "\n".join(rows)


def _cost(runs: list[dict[str, Any]], usd_per_s: float) -> str:
    seconds = _median([
        (
            r["reconnect_ms"] - (r.get("lock_wait_ms") or 0.0)
            + (r.get("restart_ms") or 0.0) + (r.get("relocate_ms") or 0.0)
        ) / 1000
        for r in runs if r["reconnect_ms"] is not None
    ])
    return "-" if seconds is None else f"{seconds * usd_per_s * 1000:.2f}"


def _median(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def _fmt(value: float | None) -> str:
    return "-" if value is None else f"{value:.1f}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="duplexresume-exp")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run (or resume) an experiment matrix")
    run.add_argument("config", type=Path)
    run.add_argument("--url", required=True, help="server websocket URL, e.g. ws://localhost:8998/api/chat")
    run.add_argument("--results-dir", type=Path, help="existing directory to resume, or a new one")
    run.add_argument("--max-pinned-frames", type=int, help="override the config's cap (cap sweep)")
    run.add_argument("--pace", type=float, help="override the config's pace (1 = real time)")
    show = sub.add_parser("summarize", help="print the results table")
    show.add_argument("results_dir", type=Path)
    args = parser.parse_args(argv)

    if args.command == "summarize":
        print(summarize(args.results_dir))
        return 0
    cfg = load_config(args.config)
    if args.max_pinned_frames is not None:
        cfg.max_pinned_frames = args.max_pinned_frames
        cfg.name = f"{cfg.name}-{args.max_pinned_frames}"
    results = args.results_dir or Path("results") / f"{time.strftime('%Y%m%d-%H%M%S')}-{cfg.name}"
    out = asyncio.run(run_matrix(cfg, args.url, results, pace=args.pace))
    print(summarize(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
