"""Interview script loading, turn boundaries and the facts summary."""

from pathlib import Path

import numpy as np
import pytest

from duplexresume.script import Script, facts_summary, load_script, turn_at
from duplexresume.wav import read_wav, write_wav

REPO = Path(__file__).resolve().parents[1]

TIMED = """
role_prompt: You interview backend engineers. Ask one question at a time.
voice_prompt: NATF2.pt
user_voice: am_michael
turns:
  - {text: "My name is Arjun Mehta.", reply_window_s: 5, start_s: 0.0, end_s: 2.0}
  - {text: "I have three years of experience.", reply_window_s: 5, start_s: 7.0, end_s: 9.0}
  - {text: "My notice period is forty-five days.", reply_window_s: 5, start_s: 14.0, end_s: 16.0}
  - {text: "Can you sum up what you know about me?", reply_window_s: 5, start_s: 21.0, end_s: 23.0}
facts:
  - {key: name, accept: [Arjun Mehta, Arjun], stated_in_turn: 0}
  - {key: experience, accept: [3 years, three years], stated_in_turn: 1}
  - {key: notice period, accept: [45 days, forty-five days], stated_in_turn: 2}
probe_turns: [3]
audio_path: interview.wav
"""


def _timed(tmp_path: Path) -> Script:
    path = tmp_path / "timed.yaml"
    path.write_text(TIMED)
    return load_script(path)


def test_load_script_and_turn_at(tmp_path: Path):
    script = _timed(tmp_path)
    assert len(script.turns) == 4
    assert script.turns[1].start_s == 7.0
    assert script.facts[2].accept == ["45 days", "forty-five days"]
    assert script.probe_turns == [3]
    assert script.audio_path == tmp_path / "interview.wav"  # relative to the YAML file
    # Boundaries (start of the next turn): 7, 14, 21. Disconnect after the turn whose
    # boundary is nearest the target, and continue from the next one.
    assert turn_at(script, 6.0) == 0
    assert turn_at(script, 12.0) == 1
    assert turn_at(script, 19.0) == 2
    assert turn_at(script, 500.0) == 2  # never past the last boundary


def test_turn_at_needs_rendered_times(tmp_path: Path):
    script = _timed(tmp_path)
    script.turns[2].start_s = None
    with pytest.raises(ValueError):
        turn_at(script, 12.0)


def test_facts_summary_upto_turn(tmp_path: Path):
    script = _timed(tmp_path)
    assert facts_summary(script, 0) == "name: Arjun Mehta."
    assert facts_summary(script, 2) == (
        "name: Arjun Mehta. experience: 3 years. notice period: 45 days."
    )


def test_interview_v1_is_consistent():
    script = load_script(REPO / "scripts" / "interview_v1.yaml")
    assert len(script.facts) == 5
    assert all(f.stated_in_turn <= 3 for f in script.facts)  # all stated early
    assert all(0 < t < len(script.turns) for t in script.probe_turns)
    assert all(t.text.strip() and t.reply_window_s > 0 for t in script.turns)
    for fact in script.facts:
        said = script.turns[fact.stated_in_turn].text.lower()
        assert any(a.lower() in said for a in fact.accept), fact.key
    assert script.probe_text and script.probe_reply_window_s > 0  # used by the age sweep


def test_wav_roundtrip(tmp_path: Path):
    pcm = (0.5 * np.sin(np.arange(2400) * 0.05)).astype(np.float32)
    write_wav(tmp_path / "a.wav", pcm, 24000)
    back, sample_rate = read_wav(tmp_path / "a.wav")
    assert sample_rate == 24000
    assert back.dtype == np.float32
    assert np.allclose(back, pcm, atol=1e-4)
