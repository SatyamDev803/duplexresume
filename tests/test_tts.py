"""Rendering the scripted user's voice, with a stub synthesizer (no model download)."""

from pathlib import Path

import numpy as np

from duplexresume.script import Script, Turn, load_script, save_script
from duplexresume.tts import SAMPLE_RATE, render_script
from duplexresume.wav import read_wav


def stub_synth(text: str) -> np.ndarray:
    """Silence lasting 0.05 s per character."""
    return np.zeros(int(0.05 * len(text) * SAMPLE_RATE), dtype=np.float32)


def _script() -> Script:
    return Script(
        role_prompt="Role.",
        voice_prompt="NATF2.pt",
        user_voice="am_michael",
        turns=[Turn("abcdefghij", 2.0), Turn("abcde", 1.5), Turn("abcdefghijklmnopqrst", 3.0)],
        facts=[],
    )


def test_render_times_are_cumulative(tmp_path: Path):
    rendered = render_script(_script(), tmp_path / "u.wav", stub_synth)
    times = [(t.start_s, t.end_s) for t in rendered.turns]
    assert times == [(0.0, 0.5), (2.5, 2.75), (4.25, 5.25)]


def test_render_sample_rate_24k_and_length(tmp_path: Path):
    render_script(_script(), tmp_path / "u.wav", stub_synth)
    pcm, sample_rate = read_wav(tmp_path / "u.wav")
    assert sample_rate == 24000
    assert pcm.size == round(8.25 * 24000)  # last turn ends at 5.25 s, then 3 s of reply window


def test_render_sets_audio_path_and_keeps_input(tmp_path: Path):
    script = _script()
    rendered = render_script(script, tmp_path / "u.wav", stub_synth)
    assert rendered.audio_path == tmp_path / "u.wav"
    assert script.audio_path is None and script.turns[0].start_s is None


def test_save_script_roundtrip_with_times(tmp_path: Path):
    rendered = render_script(_script(), tmp_path / "audio" / "u.wav", stub_synth)
    save_script(rendered, tmp_path / "timed.yaml")
    loaded = load_script(tmp_path / "timed.yaml")
    assert loaded.turns == rendered.turns
    assert loaded.audio_path == (tmp_path / "audio" / "u.wav")


def test_render_probe_clip(tmp_path: Path):
    script = _script()
    script.probe_text = "abcdefghij"  # 0.5 s with the stub
    script.probe_reply_window_s = 2.0
    rendered = render_script(script, tmp_path / "u.wav", stub_synth)
    assert rendered.probe_audio_path == tmp_path / "u.probe.wav"
    assert rendered.probe_end_s == 0.5
    pcm, _ = read_wav(rendered.probe_audio_path)
    assert pcm.size == round(2.5 * 24000)


def test_save_script_keeps_probe(tmp_path: Path):
    script = _script()
    script.probe_text = "abcde"
    rendered = render_script(script, tmp_path / "audio" / "u.wav", stub_synth)
    save_script(rendered, tmp_path / "timed.yaml")
    loaded = load_script(tmp_path / "timed.yaml")
    assert loaded.probe_text == "abcde"
    assert loaded.probe_audio_path == tmp_path / "audio" / "u.probe.wav"
    assert loaded.probe_end_s == rendered.probe_end_s
