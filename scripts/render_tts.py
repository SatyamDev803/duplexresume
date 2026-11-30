"""Render a script's user voice with Kokoro and save the timed script next to the wav.

Run in a throwaway environment (Kokoro conflicts with PersonaPlex's pins):

    PYTHONPATH=src uv run --isolated --no-project --python 3.12 --with kokoro --with "torch>=2.6" --with pyyaml \
        python scripts/render_tts.py scripts/interview_v1.yaml

Writes the wav at the script's audio_path and `<wav stem>.timed.yaml` beside it, then
checks that each probe turn comes right after the disconnect boundary nearest 60 s and
200 s, and that every age-sweep point has a turn boundary within 10 s. Exit code 1 if not.
"""

from __future__ import annotations

import sys
from pathlib import Path

from duplexresume.script import load_script, save_script, turn_at
from duplexresume.tts import KokoroSynth, render_script

DISCONNECT_POINTS_S = (60.0, 200.0)
AGE_SWEEP_POINTS_S = (60.0, 120.0, 150.0, 180.0, 200.0, 240.0)  # experiments/age_sweep.yaml
MAX_BOUNDARY_OFFSET_S = 10.0  # an age-sweep disconnect may move this far to a turn boundary


def main(path: str) -> int:
    script = load_script(Path(path))
    if script.audio_path is None:
        raise SystemExit("the script needs an audio_path to render into")
    rendered = render_script(script, script.audio_path, KokoroSynth(script.user_voice))
    timed = script.audio_path.with_name(script.audio_path.stem + ".timed.yaml")
    save_script(rendered, timed)
    last = rendered.turns[-1]
    print(f"wrote {rendered.audio_path} ({(last.end_s or 0) + last.reply_window_s:.1f} s) and {timed}")

    ok = True
    for target in DISCONNECT_POINTS_S:
        k = turn_at(rendered, target)
        boundary = rendered.turns[k + 1].start_s
        placed = (k + 1) in rendered.probe_turns
        ok &= placed
        print(f"target {target:.0f} s: boundary {boundary:.1f} s before turn {k + 1}; probe there: {placed}")

    if rendered.probe_audio_path is not None:
        print(f"probe clip {rendered.probe_audio_path} (speech {rendered.probe_end_s:.1f} s)")
    for target in AGE_SWEEP_POINTS_S:
        boundary = rendered.turns[turn_at(rendered, target) + 1].start_s or 0.0
        near = abs(boundary - target) <= MAX_BOUNDARY_OFFSET_S
        ok &= near
        print(f"age sweep {target:.0f} s: nearest boundary {boundary:.1f} s ({'ok' if near else 'TOO FAR'})")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
