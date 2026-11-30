"""Load the real PersonaPlex models into a ModelBundle (GPU only; never run on the Mac).

Mirrors the loading in PersonaPlex's moshi/server.py main() and ServerState at commit
16419a2, without importing that module (it calls main() at import time): weights and
tokenizer from the Hugging Face repo, two Mimi codecs, LMGen with the system prompt
prefilled and pinned, then a short warmup that also captures the CUDA graphs.

The repo is gated (NVIDIA Open Model License): HF_TOKEN must be set by the owner.
"""

from __future__ import annotations

import logging
import tarfile
from pathlib import Path

import torch

from duplexresume.bundle import ModelBundle

log = logging.getLogger("duplexresume.models")

DEFAULT_REPO = "nvidia/personaplex-7b-v1"


def voice_prompt_dir(hf_repo: str = DEFAULT_REPO) -> Path:
    """NVIDIA's voice prompts: download voices.tgz once and extract it next to itself."""
    from huggingface_hub import hf_hub_download

    archive = Path(hf_hub_download(hf_repo, "voices.tgz"))
    voices = archive.parent / "voices"
    if not voices.exists():
        with tarfile.open(archive, "r:gz") as tar:
            tar.extractall(path=archive.parent, filter="data")  # no paths outside the target
    if not voices.exists():
        raise RuntimeError("voices.tgz did not contain a 'voices/' directory")
    return voices


def load_bundle(
    hf_repo: str = DEFAULT_REPO,
    device: str = "cuda",
    max_pinned_frames: int = 512,
) -> ModelBundle:
    import sentencepiece
    from huggingface_hub import hf_hub_download
    from moshi.models import LMGen, loaders

    hf_hub_download(hf_repo, "config.json")
    log.info("loading mimi")
    mimi_weight = hf_hub_download(hf_repo, loaders.MIMI_NAME)
    mimi = loaders.get_mimi(mimi_weight, device)
    other_mimi = loaders.get_mimi(mimi_weight, device)
    tokenizer = sentencepiece.SentencePieceProcessor(hf_hub_download(hf_repo, loaders.TEXT_TOKENIZER_NAME))
    log.info("loading the 7B model")
    lm = loaders.get_moshi_lm(hf_hub_download(hf_repo, loaders.MOSHI_NAME), device=device)
    lm.eval()
    lm_gen = LMGen(
        lm,
        audio_silence_frame_cnt=int(0.5 * mimi.frame_rate),
        sample_rate=mimi.sample_rate,
        device=device,
        frame_rate=mimi.frame_rate,
        prefill_system_prompt=True,
        pin_system_prompt=True,
        max_pinned_frames=max_pinned_frames,
    )
    for module in (mimi, other_mimi, lm_gen):
        module.streaming_forever(1)
    bundle = ModelBundle(
        mimi=mimi,
        other_mimi=other_mimi,
        lm_gen=lm_gen,
        tokenizer=tokenizer,
        device=torch.device(device),
        frame_size=int(mimi.sample_rate / mimi.frame_rate),
    )
    warmup(bundle)
    return bundle


@torch.no_grad()
def warmup(bundle: ModelBundle, frames: int = 4) -> None:
    """Same as PersonaPlex's ServerState.warmup: a few silent frames (captures CUDA graphs)."""
    for _ in range(frames):
        chunk = torch.zeros(1, 1, bundle.frame_size, dtype=torch.float32, device=bundle.device)
        codes = bundle.mimi.encode(chunk)
        bundle.other_mimi.encode(chunk)
        for c in range(codes.shape[-1]):
            tokens = bundle.lm_gen.step(codes[:, :, c : c + 1])
            if tokens is None:
                continue
            bundle.mimi.decode(tokens[:, 1:9])
            bundle.other_mimi.decode(tokens[:, 1:9])
    if bundle.device.type == "cuda":
        torch.cuda.synchronize()
