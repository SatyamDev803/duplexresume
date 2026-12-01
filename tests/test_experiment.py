"""Experiment matrix: config, resumable runner (Modal can preempt), scoring and summary."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
import yaml
from aiohttp.test_utils import TestServer

import duplexresume.experiment as experiment
from fakes import make_fake_bundle, make_test_script
from duplexresume.client import RunRecord
from duplexresume.experiment import (
    saved_since,
    same_outputs,
    ServerUnavailable,
    ConfigMismatch,
    MatrixConfig,
    expand,
    load_config,
    run_matrix,
    score_run,
    summarize,
)
from duplexresume.script import save_script
from duplexresume.server import SessionServer
from duplexresume.session_store import SessionStore


def _config(tmp_path: Path, **overrides) -> MatrixConfig:
    script_path = tmp_path / "script.timed.yaml"
    if not script_path.exists():
        save_script(make_test_script(tmp_path), script_path)
    data = {
        "name": "t",
        "script": "script.timed.yaml",
        "max_pinned_frames": 512,
        "seeds": [1],
        "disconnect_at_s": [6.0],
        "gap_s": 0.2,
        "modes": ["none", "restore-gpu"],
    }
    data.update(overrides)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data))
    return load_config(path)


def _lines(results: Path) -> list[dict]:
    return [json.loads(line) for line in (results / "runs.jsonl").read_text().splitlines()]


class _Executed(list):
    paces: list[float]


@pytest.fixture
def stub_runs(monkeypatch):
    """Replace run_session with a fast stub that records which runs executed."""
    executed: _Executed = _Executed()
    executed.paces = []

    async def fake_run_session(base_url, script, plan, seed, out_dir, pace=1.0, restart=None, relocate=None):
        rid = f"{plan.mode}-{int(round(plan.at_s)):03d}-s{seed}"
        executed.append(rid)
        executed.paces.append(pace)
        if restart is not None:
            await restart(rid)
        if relocate is not None:
            await relocate(rid)
        out_dir.mkdir(parents=True, exist_ok=True)
        restore = plan.mode.startswith("restore")
        return RunRecord(
            run_id=rid, seed=seed, mode=plan.mode, at_s=plan.at_s, boundary_s=6.0,
            reconnect_ms=None if plan.mode == "none" else 12.0,
            first_audio_ms=None if plan.mode == "none" else 90.0,
            restore_ms=3.0 if restore else None,
            snapshot_bytes=2 * 1024 * 1024 if restore else None,
            text_before=[(1.0, " Hi"), (2.0, " Arjun")],
            text_after=[(6.5, " Arjun, 45 days")] if plan.mode != "none" else [],
            errors=[], model_wav=out_dir / "model.wav",
            restart_ms=4000.0 if restart is not None else None,
            relocate_ms=3000.0 if relocate is not None else None,
        )

    monkeypatch.setattr(experiment, "run_session", fake_run_session)
    return executed


def test_load_config(tmp_path: Path):
    cfg = _config(tmp_path)
    assert cfg.name == "t"
    assert cfg.script == tmp_path / "script.timed.yaml"  # relative to the config file
    assert cfg.modes == ["none", "restore-gpu"]
    assert cfg.disconnect_at_s == [6.0]


def test_matrix_expansion_count():
    cfg = MatrixConfig(
        name="main", script=Path("s.yaml"), max_pinned_frames=512, seeds=[1, 2, 3, 4, 5],
        disconnect_at_s=[60, 200], gap_s=5,
        modes=["none", "fresh", "text", "restore-gpu", "restore-cpu", "restore-disk"],
    )
    runs = expand(cfg)
    assert len(runs) == 60
    assert len({r.run_id for r in runs}) == 60


def test_main_and_cap_sweep_configs_load():
    repo = Path(__file__).resolve().parents[1]
    main = load_config(repo / "experiments" / "main.yaml")
    # 2 points x (5 none + 3 fresh + 5 text + 5 gpu + 1 cpu + 1 disk + 5 cpu-fp8)
    assert len(expand(main)) == 50
    sweep = load_config(repo / "experiments" / "cap_sweep.yaml")
    assert sweep.modes == ["none", "text"] and sweep.disconnect_at_s == [200]
    assert len(expand(sweep)) == 6


def test_unknown_mode_rejected(tmp_path: Path):
    with pytest.raises(ValueError):
        _config(tmp_path, modes=["restore-tape"])


async def test_run_matrix_end_to_end_on_fakes(tmp_path: Path):
    cfg = _config(tmp_path)
    bundle = make_fake_bundle()
    server = SessionServer(bundle, SessionStore(), tmp_path / "snaps", max_pinned_frames=512)
    test_server = TestServer(server.make_app())
    await test_server.start_server()
    try:
        url = str(test_server.make_url("/api/chat"))
        out = await run_matrix(cfg, url, tmp_path / "results", pace=0)
    finally:
        await test_server.close()

    lines = _lines(out)
    assert [line["run_id"] for line in lines] == ["none-006-s1", "restore-gpu-006-s1"]
    assert all(line["errors"] == [] for line in lines)
    assert "text_before" not in lines[0]  # texts stay in the run folder
    assert set(lines[1]["scores"]) == {"recall", "recall_rate", "repeated", "repeat_count", "regreeted"}
    env = json.loads((out / "env.json").read_text())
    assert {"python", "torch", "cuda", "gpu", "personaplex_commit"} <= env.keys()
    assert yaml.safe_load((out / "config.yaml").read_text())["name"] == "t"
    assert (out / "restore-gpu-006-s1" / "model.wav").exists()


async def test_run_matrix_writes_each_run_when_done(tmp_path: Path, stub_runs):
    cfg = _config(tmp_path, seeds=[1, 2])
    seen: list[int] = []

    def on_run_done() -> None:
        seen.append(len(_lines(tmp_path / "results")))

    await run_matrix(cfg, "ws://unused", tmp_path / "results", pace=0, on_run_done=on_run_done)
    assert seen == [1, 2, 3, 4]


async def test_run_matrix_resume_skips_finished_runs(tmp_path: Path, stub_runs):
    cfg = _config(tmp_path, seeds=[1, 2, 3], modes=["restore-gpu"])

    class Preempted(Exception):
        pass

    def stop_after_first() -> None:
        raise Preempted

    with pytest.raises(Preempted):
        await run_matrix(cfg, "ws://unused", tmp_path / "results", pace=0, on_run_done=stop_after_first)
    assert stub_runs == ["restore-gpu-006-s1"]

    await run_matrix(cfg, "ws://unused", tmp_path / "results", pace=0)
    assert stub_runs == ["restore-gpu-006-s1", "restore-gpu-006-s2", "restore-gpu-006-s3"]
    assert [line["run_id"] for line in _lines(tmp_path / "results")] == stub_runs


async def test_run_matrix_resume_redoes_torn_line(tmp_path: Path, stub_runs):
    cfg = _config(tmp_path, seeds=[1, 2], modes=["restore-gpu"])
    results = tmp_path / "results"
    await run_matrix(cfg, "ws://unused", results, pace=0)
    text = (results / "runs.jsonl").read_text()
    (results / "runs.jsonl").write_text(text[: len(text) - 25])  # preempted mid-write
    stub_runs.clear()

    await run_matrix(cfg, "ws://unused", results, pace=0)

    assert stub_runs == ["restore-gpu-006-s2"]
    assert [line["run_id"] for line in _lines(results)] == ["restore-gpu-006-s1", "restore-gpu-006-s2"]


async def test_run_matrix_config_mismatch_raises(tmp_path: Path, stub_runs):
    cfg = _config(tmp_path)
    await run_matrix(cfg, "ws://unused", tmp_path / "results", pace=0)
    with pytest.raises(ConfigMismatch):
        await run_matrix(replace(cfg, gap_s=9.0), "ws://unused", tmp_path / "results", pace=0)


def test_score_run_uses_window_after_boundary(tmp_path: Path):
    script = make_test_script(tmp_path)  # boundary 6 s is before turn 3; turn 4 starts at 8 s
    record = RunRecord(
        run_id="x", seed=1, mode="none", at_s=6.0, boundary_s=6.0, reconnect_ms=None,
        first_audio_ms=None, restore_ms=None, snapshot_bytes=None,
        text_before=[(1.0, " Hello Arjun."), (5.0, " What is your name?"),
                     (6.5, " Arjun, what is your name?"), (9.0, " 45 days")],
        text_after=[], errors=[], model_wav=tmp_path / "m.wav",
    )
    scores = score_run(record, script)
    assert scores["recall"] == {"name": True, "notice period": False}  # 9.0 s is past the probe
    assert scores["recall_rate"] == 0.5
    assert scores["repeated"] == ["Arjun, what is your name?"]
    assert scores["regreeted"] is False


async def test_summarize_table_has_row_per_cell(tmp_path: Path, stub_runs):
    cfg = _config(tmp_path, seeds=[1, 2], disconnect_at_s=[6.0, 4.0], modes=["none", "restore-cpu"])
    out = await run_matrix(cfg, "ws://unused", tmp_path / "results", pace=0)
    table = summarize(out)
    rows = [line for line in table.splitlines() if line.startswith("| ") and "---" not in line]
    assert len(rows) == 1 + 4  # header + (2 modes x 2 points)
    assert any("restore-cpu" in r and "2.0" in r for r in rows)  # snapshot MiB


def test_age_sweep_config():
    repo = Path(__file__).resolve().parents[1]
    sweep = load_config(repo / "experiments" / "age_sweep.yaml")
    assert sweep.probe is True
    assert sweep.modes == ["none", "fresh", "text", "restore-gpu"]
    assert sweep.disconnect_at_s == [60, 120, 150, 200, 240]
    assert len(expand(sweep)) == 90  # 5 points x (5 none + 3 fresh + 5 text + 5 restore-gpu)


def test_hybrid_config():
    repo = Path(__file__).resolve().parents[1]
    cfg = load_config(repo / "experiments" / "hybrid.yaml")
    age = load_config(repo / "experiments" / "age_sweep.yaml")
    assert cfg.modes == ["hybrid-gpu"] and cfg.probe is True
    assert cfg.seeds == list(range(1, 11)) and cfg.disconnect_at_s == [60, 200, 240]
    assert (cfg.script, cfg.max_pinned_frames, cfg.gap_s) == (age.script, age.max_pinned_frames, age.gap_s)
    assert cfg.gpu_usd_per_s is not None
    assert len(expand(cfg)) == 30


async def test_run_matrix_passes_probe(tmp_path: Path, monkeypatch):
    plans = []

    async def fake(base_url, script, plan, seed, out_dir, pace=1.0):
        plans.append(plan)
        out_dir.mkdir(parents=True, exist_ok=True)
        return RunRecord(
            run_id=f"{plan.mode}-006-s{seed}", seed=seed, mode=plan.mode, at_s=plan.at_s,
            boundary_s=6.0, reconnect_ms=None, first_audio_ms=None, restore_ms=None,
            snapshot_bytes=None, text_before=[], text_after=[], errors=[],
            model_wav=out_dir / "m.wav", probe=plan.probe,
        )

    monkeypatch.setattr(experiment, "run_session", fake)
    await run_matrix(_config(tmp_path, probe=True, modes=["none"]), "ws://x", tmp_path / "r", pace=0)
    assert [p.probe for p in plans] == [True]


def test_score_run_probe_window(tmp_path: Path):
    script = make_test_script(tmp_path)  # boundary 6 s; the next script turn starts at 8 s
    script.probe_reply_window_s = 2.0  # probe window: 6 s + 1 s speech + 2 s reply = 9 s
    record = RunRecord(
        run_id="x", seed=1, mode="restore-gpu", at_s=6.0, boundary_s=6.0, reconnect_ms=10.0,
        first_audio_ms=50.0, restore_ms=2.0, snapshot_bytes=10,
        text_before=[(2.0, " Hi Arjun.")],
        text_after=[(6.4, " You are"), (7.9, " Arjun,"), (8.5, " notice 45 days"), (9.5, " Rust")],
        errors=[], model_wav=tmp_path / "m.wav", probe=True,
    )
    scores = score_run(record, script)
    # 8.5 s is inside the probe window (it ends at 9 s, not at the next turn's 8 s)
    assert scores["recall"] == {"name": True, "notice period": True}


async def test_run_matrix_passes_restart_only_to_newproc(tmp_path: Path, stub_runs):
    restarted: list[str] = []

    async def restart(session_id: str) -> None:
        restarted.append(session_id)

    cfg = _config(tmp_path, modes=["restore-disk", "restore-disk-newproc"])
    await run_matrix(cfg, "ws://unused", tmp_path / "results", pace=0, restart=restart)
    assert restarted == ["restore-disk-newproc-006-s1"]


async def test_run_matrix_newproc_without_restart_fails_early(tmp_path: Path, stub_runs):
    cfg = _config(tmp_path, modes=["restore-disk-newproc"])
    with pytest.raises(ValueError, match="restart"):
        await run_matrix(cfg, "ws://unused", tmp_path / "results", pace=0)
    assert stub_runs == []


async def test_summarize_cost_per_1k_reconnects(tmp_path: Path, stub_runs):
    async def restart(session_id: str) -> None:
        return None

    # $0.001 per GPU second. Stub: reconnect 12 ms; newproc adds a 4000 ms restart.
    cfg = _config(tmp_path, modes=["none", "restore-gpu", "restore-disk-newproc"], gpu_usd_per_s=0.001)
    out = await run_matrix(cfg, "ws://unused", tmp_path / "results", pace=0, restart=restart)
    table = summarize(out)
    header = table.splitlines()[0]
    assert "$ per 1k reconnects" in header
    col = [c.strip() for c in header.strip("|").split("|")].index("$ per 1k reconnects")
    cells = {
        row.strip("|").split("|")[0].strip(): row.strip("|").split("|")[col].strip()
        for row in table.splitlines()[2:]
    }
    assert cells["none"] == "-"
    assert cells["restore-gpu"] == "0.01"  # 0.012 s x $0.001 x 1000
    assert cells["restore-disk-newproc"] == "4.01"  # (0.012 + 4.0) s x $0.001 x 1000


async def test_run_matrix_passes_relocate_only_to_remote(tmp_path: Path, stub_runs):
    relocated: list[str] = []

    async def relocate(session_id: str) -> str:
        relocated.append(session_id)
        return "ws://standby"

    cfg = _config(tmp_path, modes=["restore-disk", "restore-disk-remote"])
    out = await run_matrix(cfg, "ws://unused", tmp_path / "results", pace=0, relocate=relocate)
    assert relocated == ["restore-disk-remote-006-s1"]
    lines = {line["mode"]: line for line in _lines(out)}
    assert lines["restore-disk-remote"]["relocate_ms"] == 3000.0
    assert "relocate_ms" not in lines["restore-disk"]  # other modes keep their exact shape


async def test_run_matrix_remote_without_relocate_fails_early(tmp_path: Path, stub_runs):
    cfg = _config(tmp_path, modes=["restore-disk-remote"])
    with pytest.raises(ValueError, match="relocate"):
        await run_matrix(cfg, "ws://unused", tmp_path / "results", pace=0)
    assert stub_runs == []


async def test_summarize_cost_counts_relocation(tmp_path: Path, stub_runs):
    async def relocate(session_id: str) -> str:
        return "ws://standby"

    # $0.001 per GPU second. Stub: reconnect 12 ms; remote adds a 3000 ms relocation.
    cfg = _config(tmp_path, modes=["restore-disk", "restore-disk-remote"], gpu_usd_per_s=0.001)
    table = summarize(await run_matrix(cfg, "ws://unused", tmp_path / "results", pace=0, relocate=relocate))
    cells = {row.strip("|").split("|")[0].strip(): row.rstrip(" |").rsplit("|", 1)[1].strip()
             for row in table.splitlines()[2:]}
    assert cells == {"restore-disk": "0.01", "restore-disk-remote": "3.01"}  # (0.012 + 3.0) s x $0.001 x 1000


async def test_summarize_cost_blank_without_rate(tmp_path: Path, stub_runs):
    out = await run_matrix(_config(tmp_path), "ws://unused", tmp_path / "results", pace=0)
    assert "$ per 1k reconnects" not in summarize(out)


def test_saved_since_reads_only_newer_saves(tmp_path: Path):
    log = tmp_path / "server.jsonl"
    assert not saved_since(log, "s1", since=0.0)  # no log yet
    log.write_text(
        json.dumps({"t": 10.0, "type": "saved", "session_id": "s1"}) + "\n"
        + json.dumps({"t": 20.0, "type": "session_end", "session_id": "s1"}) + "\n"
        + json.dumps({"t": 30.0, "type": "saved", "session_id": "s2"}) + "\n"
        + '{"t": 40.0, "type": "sav'  # torn last line while the server writes
    )
    assert saved_since(log, "s1", since=5.0)
    assert not saved_since(log, "s1", since=15.0)  # only a stale save from an older process
    assert saved_since(log, "s2", since=15.0)


def test_newproc_config():
    repo = Path(__file__).resolve().parents[1]
    cfg = load_config(repo / "experiments" / "newproc.yaml")
    assert cfg.modes == ["restore-disk", "restore-disk-newproc"]
    assert len(expand(cfg)) == 20
    assert cfg.gpu_usd_per_s is not None


def test_remote_config():
    repo = Path(__file__).resolve().parents[1]
    cfg = load_config(repo / "experiments" / "remote.yaml")
    newproc = load_config(repo / "experiments" / "newproc.yaml")
    assert cfg.modes == ["restore-disk", "restore-disk-remote"] and cfg.probe is False
    assert (cfg.script, cfg.max_pinned_frames, cfg.gap_s) == (newproc.script, 512, 5.0)
    assert cfg.seeds == [1, 2, 3, 4, 5] and cfg.disconnect_at_s == [60, 200]
    assert cfg.gpu_usd_per_s is not None
    assert len(expand(cfg)) == 20


def _record_with(plan, seed, out_dir, errors, **extra) -> RunRecord:
    out_dir.mkdir(parents=True, exist_ok=True)
    return RunRecord(
        run_id=f"{plan.mode}-006-s{seed}", seed=seed, mode=plan.mode, at_s=plan.at_s,
        boundary_s=6.0, reconnect_ms=12.0, first_audio_ms=None, restore_ms=None,
        snapshot_bytes=None, text_before=[], text_after=[], errors=errors,
        model_wav=out_dir / "m.wav", **extra,
    )


@pytest.mark.parametrize("error", ["connect_failed: refused", "handshake_timeout", "closed", "server_closed"])
async def test_infrastructure_error_stops_matrix_without_recording(tmp_path: Path, monkeypatch, error: str):
    """A dead or hung server must not turn the remaining runs into 'finished' error lines:
    the runner raises (Modal retries) and the resume redoes the run."""
    async def fake(base_url, script, plan, seed, out_dir, pace=1.0):
        return _record_with(plan, seed, out_dir, [error])

    monkeypatch.setattr(experiment, "run_session", fake)
    results = tmp_path / "r"
    with pytest.raises(ServerUnavailable):
        await run_matrix(_config(tmp_path, modes=["restore-gpu", "none"]), "ws://x", results, pace=0)
    assert not (results / "runs.jsonl").exists() or _lines(results) == []


async def test_server_error_event_is_a_result(tmp_path: Path, monkeypatch):
    async def fake(base_url, script, plan, seed, out_dir, pace=1.0):
        return _record_with(plan, seed, out_dir, ["prompt_too_long"])

    monkeypatch.setattr(experiment, "run_session", fake)
    out = await run_matrix(_config(tmp_path, modes=["text"]), "ws://x", tmp_path / "r", pace=0)
    assert [line["errors"] for line in _lines(out)] == [["prompt_too_long"]]


async def test_cost_excludes_lock_wait(tmp_path: Path, monkeypatch):
    async def fake(base_url, script, plan, seed, out_dir, pace=1.0):
        return _record_with(plan, seed, out_dir, [], lock_wait_ms=10.0)

    monkeypatch.setattr(experiment, "run_session", fake)
    cfg = _config(tmp_path, modes=["restore-disk"], gpu_usd_per_s=1.0)
    table = summarize(await run_matrix(cfg, "ws://x", tmp_path / "r", pace=0))
    assert table.splitlines()[2].rstrip(" |").endswith("2.00")  # (12 - 10) ms x $1/s x 1000


def test_mode_seeds_runs_first_n_seeds_only(tmp_path: Path):
    cfg = _config(tmp_path, seeds=[1, 2, 3], modes=["none", "fresh"], mode_seeds={"fresh": 2})
    assert [r.run_id for r in expand(cfg)] == [
        "none-006-s1", "fresh-006-s1", "none-006-s2", "fresh-006-s2", "none-006-s3",
    ]


@pytest.mark.parametrize("mode_seeds", [{"text": 1}, {"fresh": 0}, {"fresh": 4}])
def test_mode_seeds_rejects_bad_entries(tmp_path: Path, mode_seeds: dict):
    with pytest.raises(ValueError):
        _config(tmp_path, seeds=[1, 2, 3], modes=["none", "fresh"], mode_seeds=mode_seeds)


def test_negative_pace_rejected(tmp_path: Path):
    with pytest.raises(ValueError):
        _config(tmp_path, pace=-0.5)


async def test_run_matrix_uses_config_pace(tmp_path: Path, stub_runs):
    cfg = _config(tmp_path, pace=0.5)
    out = await run_matrix(cfg, "ws://unused", tmp_path / "results")
    assert stub_runs.paces == [0.5, 0.5]
    assert yaml.safe_load((out / "config.yaml").read_text())["pace"] == 0.5


async def test_run_matrix_pace_override_is_recorded_and_guards_resume(tmp_path: Path, stub_runs):
    cfg = _config(tmp_path)
    out = await run_matrix(cfg, "ws://unused", tmp_path / "results", pace=0.6)
    assert stub_runs.paces == [0.6, 0.6]
    assert yaml.safe_load((out / "config.yaml").read_text())["pace"] == 0.6
    with pytest.raises(ConfigMismatch):  # same results dir, different pace
        await run_matrix(cfg, "ws://unused", out)


def _write_run(results: Path, rid: str, text_after: str, recall_rate: float) -> None:
    (results / rid).mkdir(parents=True, exist_ok=True)
    record = {"text_before": [[1.0, " Hi"]], "text_after": [[6.5, text_after]]}
    (results / rid / "record.json").write_text(json.dumps(record))
    with open(results / "runs.jsonl", "a") as out:
        out.write(json.dumps({"run_id": rid, "scores": {"recall_rate": recall_rate}}) + "\n")


def test_same_outputs_flags_only_differing_runs(tmp_path: Path):
    a, b = tmp_path / "a", tmp_path / "b"
    _write_run(a, "restore-gpu-060-s1", " Arjun", 1.0)
    _write_run(b, "restore-gpu-060-s1", " Arjun", 1.0)
    assert same_outputs(a, b) == []
    _write_run(a, "text-060-s1", " Arjun", 1.0)
    _write_run(b, "text-060-s1", " Arjun", 0.5)  # same text, shifted scoring window
    _write_run(a, "none-060-s1", " Arjun", 1.0)
    _write_run(b, "none-060-s1", " Who", 1.0)
    assert same_outputs(a, b) == ["none-060-s1", "text-060-s1"]


async def test_summarize_single_seed_cell_has_no_spread(tmp_path: Path, stub_runs):
    cfg = _config(tmp_path, seeds=[1, 2], modes=["none", "restore-cpu"], mode_seeds={"restore-cpu": 1})
    table = summarize(await run_matrix(cfg, "ws://unused", tmp_path / "results", pace=0))
    cpu = next(r for r in table.splitlines() if r.startswith("| restore-cpu"))
    none = next(r for r in table.splitlines() if r.startswith("| none"))
    assert "±" not in cpu and "| 1 |" in cpu
    assert "±" in none
