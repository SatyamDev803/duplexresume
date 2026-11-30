"""Render the scripted candidate's voice into one 24 kHz wav, and fill in the turn times.

Kokoro needs newer huggingface-hub and safetensors than PersonaPlex pins, so it never goes
into the project environment. Render in a throwaway one (this module imports only numpy,
PyYAML and the standard library, through script.py and wav.py):

    PYTHONPATH=src uv run --isolated --no-project --python 3.12 --with kokoro --with "torch>=2.6" --with pyyaml \
        python scripts/render_tts.py scripts/interview_v1.yaml

Rendering is offline; only the wav and the timed script are used afterwards.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np

from duplexresume.script import Script
from duplexresume.wav import write_wav

SAMPLE_RATE = 24000
Synth = Callable[[str], np.ndarray]  # text -> float32 mono at 24 kHz


class KokoroSynth:
    """Kokoro TTS (Apache 2.0) with one fixed voice. Imported lazily: see the module doc."""

    def __init__(self, voice: str, lang_code: str = "a") -> None:
        from kokoro import KPipeline  # type: ignore[import-not-found]

        self.voice = voice
        self.pipeline = KPipeline(lang_code=lang_code)

    def __call__(self, text: str) -> np.ndarray:
        chunks = [np.asarray(audio, dtype=np.float32) for _, _, audio in self.pipeline(text, voice=self.voice)]
        return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)


def render_script(script: Script, out_wav: Path, synth: Synth) -> Script:
    """Each turn's speech, then `reply_window_s` of silence, in one wav. Returns a copy of
    the script with start_s/end_s filled in and audio_path set; the input is unchanged.
    A probe question, if any, goes to its own `<stem>.probe.wav` (speech + reply window)."""
    parts: list[np.ndarray] = []
    turns = []
    cursor = 0  # samples
    for turn in script.turns:
        speech = np.asarray(synth(turn.text), dtype=np.float32).reshape(-1)
        silence = np.zeros(round(turn.reply_window_s * SAMPLE_RATE), dtype=np.float32)
        start = cursor
        cursor += speech.size
        turns.append(replace(turn, start_s=start / SAMPLE_RATE, end_s=cursor / SAMPLE_RATE))
        cursor += silence.size
        parts += [speech, silence]
    write_wav(out_wav, np.concatenate(parts) if parts else np.zeros(0, np.float32), SAMPLE_RATE)
    rendered = replace(script, turns=turns, audio_path=Path(out_wav))
    if script.probe_text:
        speech = np.asarray(synth(script.probe_text), dtype=np.float32).reshape(-1)
        silence = np.zeros(round(script.probe_reply_window_s * SAMPLE_RATE), dtype=np.float32)
        probe_wav = Path(out_wav).with_name(Path(out_wav).stem + ".probe.wav")
        write_wav(probe_wav, np.concatenate([speech, silence]), SAMPLE_RATE)
        rendered = replace(rendered, probe_audio_path=probe_wav, probe_end_s=speech.size / SAMPLE_RATE)
    return rendered
