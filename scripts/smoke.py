"""GPU smoke test on the real PersonaPlex model (Task 9; run on Modal, not the Mac).

For each tier (gpu, cpu, disk, and cpu with an fp8 snapshot): reset, system prompt,
step N frames of audio, capture, step M more frames -> tokens A; restore, step the same
M frames -> tokens B. Exact tiers must give A == B; the fp8 tier reports how many tokens
still match. Prints one JSON object (and writes it with --out): equality, snapshot MiB,
save/restore ms, step-time p50/p95, peak GPU memory.

Run it twice, with and without CUDA graphs:  NO_CUDA_GRAPH=1 python scripts/smoke.py
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

from duplexresume.experiment import env_info
from duplexresume.models import DEFAULT_REPO, load_bundle, voice_prompt_dir
from duplexresume.prompt import wrap_with_system_tags
from duplexresume.server import seed_all
from duplexresume.snapshot import capture, restore
from duplexresume.wav import read_wav

ROLE = (
    "You are Priya, a friendly technical interviewer at Northwind Robotics. You are "
    "interviewing a candidate for a backend engineer role. Ask one question at a time."
)
CASES = [("gpu", False), ("cpu", False), ("disk", False), ("cpu", True)]
# Also captured after the LM's 2048-slot ring has wrapped (the main experiment's 200 s point):
# the wrapped ring is saved whole, exact and fp8.
WRAP_CASES = [("cpu", False), ("cpu", True)]


def _audio(path: Path | None, frames: int, frame_size: int) -> np.ndarray:
    if path is not None:
        pcm, rate = read_wav(path)
        if rate != 24000:
            raise SystemExit(f"{path}: expected 24 kHz")
        return pcm[: frames * frame_size]
    t = np.arange(frames * frame_size) / 24000  # stand-in when the script is not rendered yet
    return (0.2 * np.sin(2 * np.pi * 180 * t) * (np.sin(2 * np.pi * 0.7 * t) > 0)).astype(np.float32)


@torch.no_grad()
def _steps(bundle, audio: np.ndarray, start: int, n: int, step_ms: list[float]) -> list[torch.Tensor]:
    out = []
    for i in range(start, start + n):
        chunk = torch.from_numpy(audio[i * bundle.frame_size : (i + 1) * bundle.frame_size])
        t0 = time.perf_counter()
        codes = bundle.mimi.encode(chunk.to(bundle.device)[None, None])
        bundle.other_mimi.encode(chunk.to(bundle.device)[None, None])
        tokens = bundle.lm_gen.step(codes[:, :, :1])
        if tokens is not None:
            bundle.mimi.decode(tokens[:, 1:9])
            bundle.other_mimi.decode(tokens[:, 1:9])
            out.append(tokens.cpu())
        torch.cuda.synchronize()
        step_ms.append((time.perf_counter() - t0) * 1000)
    return out


def _prompt(bundle, voice: Path) -> None:
    lm_gen = bundle.lm_gen
    lm_gen.load_voice_prompt_embeddings(str(voice)) if voice.suffix == ".pt" else lm_gen.load_voice_prompt(str(voice))
    lm_gen.text_prompt_tokens = bundle.tokenizer.encode(wrap_with_system_tags(ROLE))
    for module in bundle.modules().values():
        module.reset_streaming()
    asyncio.run(lm_gen.step_system_prompts_async(bundle.mimi))
    bundle.mimi.reset_streaming()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps-before", type=int, default=50)
    parser.add_argument("--steps-after", type=int, default=20)
    parser.add_argument("--wrap-steps", type=int, default=2100, help="frames before the wrapped-ring cases; 0 skips them")
    parser.add_argument("--voice", default="NATF2.pt")
    parser.add_argument("--audio", type=Path, help="rendered script wav; default: a synthetic tone")
    parser.add_argument("--max-pinned-frames", type=int, default=512)
    parser.add_argument("--snapshot-dir", type=Path, default=Path("/tmp/smoke-snapshots"))
    parser.add_argument("--hf-repo", default=DEFAULT_REPO)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    torch.cuda.reset_peak_memory_stats()
    bundle = load_bundle(args.hf_repo, "cuda", args.max_pinned_frames)
    voice = voice_prompt_dir(args.hf_repo) / args.voice
    runs = [(tier, fp8, args.steps_before) for tier, fp8 in CASES]
    if args.wrap_steps:
        runs += [(tier, fp8, args.wrap_steps) for tier, fp8 in WRAP_CASES]
    total = max(before for _, _, before in runs) + args.steps_after
    audio = _audio(args.audio, total, bundle.frame_size)
    if audio.size < total * bundle.frame_size:
        raise SystemExit(f"the audio is shorter than {total} frames")
    step_ms: list[float] = []
    cases = []
    for tier, fp8, before in runs:
        seed_all(1)
        _prompt(bundle, voice)
        _steps(bundle, audio, 0, before, step_ms)
        snap, save_ms = capture(
            bundle.modules(), tier, "smoke", disk_dir=args.snapshot_dir, name=f"smoke-{tier}", fp8=fp8
        )
        a = _steps(bundle, audio, before, args.steps_after, step_ms)
        restore_ms = restore(bundle.modules(), snap)
        b = _steps(bundle, audio, before, args.steps_after, [])
        same = [torch.equal(x, y) for x, y in zip(a, b, strict=True)]
        cases.append({
            "tier": tier, "fp8": fp8, "frames_before_capture": before, "equal": all(same), "matching_steps": f"{sum(same)}/{len(same)}",
            "snapshot_mib": snap.nbytes / 2**20, "full_state_mib": snap.full_nbytes / 2**20,
            "save_ms": save_ms, "restore_ms": restore_ms,
        })
        del snap

    result = {
        "env": env_info(),
        "cuda_graphs": not os.environ.get("NO_CUDA_GRAPH"),
        "voice": args.voice,
        "peak_gpu_memory_gib": torch.cuda.max_memory_allocated() / 2**30,
        "step_ms_p50": statistics.median(step_ms),
        "step_ms_p95": sorted(step_ms)[int(0.95 * len(step_ms))],
        "steps_over_80ms": sum(1 for s in step_ms if s > 80),
        "cases": cases,
    }
    if not all(c["equal"] for c in cases if not c["fp8"]):
        result["determinism_without_restore"] = _determinism(bundle, voice, audio, args)
    text = json.dumps(result, indent=1)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
    return 0


def _determinism(bundle, voice: Path, audio: np.ndarray, args) -> bool:
    """Two fresh runs with the same seed and no restore: if these differ, the GPU kernels
    are nondeterministic and restore is not to blame."""
    runs = []
    for _ in range(2):
        seed_all(1)
        _prompt(bundle, voice)
        runs.append(_steps(bundle, audio, 0, args.steps_before + args.steps_after, []))
    return all(torch.equal(x, y) for x, y in zip(*runs, strict=True))


if __name__ == "__main__":
    sys.exit(main())
