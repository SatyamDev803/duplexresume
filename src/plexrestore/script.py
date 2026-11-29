"""The fixed interview the scripted client plays: turns, facts and recall probes.

Turn times (`start_s`, `end_s`) are filled in when the user's voice is rendered (Task 7);
a turn's reply window is the silence after it, when the interviewer (the model) talks.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml


@dataclass
class Turn:
    text: str
    reply_window_s: float
    start_s: float | None = None
    end_s: float | None = None


@dataclass
class Fact:
    key: str
    accept: list[str]  # any of these in the model's text counts as recalled
    stated_in_turn: int


@dataclass
class Script:
    role_prompt: str
    voice_prompt: str  # PersonaPlex voice for the interviewer
    user_voice: str  # TTS voice for the scripted candidate
    turns: list[Turn]
    facts: list[Fact]
    probe_turns: list[int] = field(default_factory=list)
    audio_path: Path | None = None
    # One recall question played right after a disconnect point (the age sweep), rendered
    # as its own clip: speech that ends at probe_end_s, then probe_reply_window_s of silence.
    probe_text: str | None = None
    probe_reply_window_s: float = 12.0
    probe_audio_path: Path | None = None
    probe_end_s: float | None = None


def load_script(path: Path) -> Script:
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    audio = raw.get("audio_path")
    probe_audio = raw.get("probe_audio_path")
    return Script(
        role_prompt=raw["role_prompt"].strip(),
        voice_prompt=raw["voice_prompt"],
        user_voice=raw["user_voice"],
        turns=[Turn(**t) for t in raw["turns"]],
        facts=[Fact(**f) for f in raw["facts"]],
        probe_turns=list(raw.get("probe_turns", [])),
        audio_path=(path.parent / audio) if audio else None,
        probe_text=raw.get("probe_text"),
        probe_reply_window_s=float(raw.get("probe_reply_window_s", 12.0)),
        probe_audio_path=(path.parent / probe_audio) if probe_audio else None,
        probe_end_s=raw.get("probe_end_s"),
    )


def save_script(script: Script, path: Path) -> None:
    """Write `script` as YAML (turn times included), audio_path relative to the file, so a
    rendered script can be loaded again with load_script."""
    path = Path(path)
    data: dict = {
        "role_prompt": script.role_prompt,
        "voice_prompt": script.voice_prompt,
        "user_voice": script.user_voice,
        "turns": [asdict(t) for t in script.turns],
        "facts": [asdict(f) for f in script.facts],
        "probe_turns": list(script.probe_turns),
    }
    if script.audio_path is not None:
        data["audio_path"] = os.path.relpath(script.audio_path, path.parent)
    if script.probe_text is not None:
        data["probe_text"] = script.probe_text
        data["probe_reply_window_s"] = script.probe_reply_window_s
    if script.probe_audio_path is not None:
        data["probe_audio_path"] = os.path.relpath(script.probe_audio_path, path.parent)
        data["probe_end_s"] = script.probe_end_s
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")


def turn_at(script: Script, target_s: float) -> int:
    """Index k of the turn to disconnect after: the boundary between turn k and k+1 (the
    start of turn k+1) nearest `target_s`. The client continues from turn k+1."""
    boundaries = []
    for k in range(len(script.turns) - 1):
        start = script.turns[k + 1].start_s
        if start is None:
            raise ValueError("turn times are missing; render the script first")
        boundaries.append((abs(start - target_s), k))
    if not boundaries:
        raise ValueError("a script needs at least two turns to have a boundary")
    return min(boundaries)[1]


def facts_summary(script: Script, upto_turn: int) -> str:
    """The facts stated up to and including `upto_turn`, as the text mode re-sends them.
    Taken from the script, so it is a best case."""
    return " ".join(
        f"{fact.key}: {fact.accept[0]}." for fact in script.facts if fact.stated_in_turn <= upto_turn
    )
