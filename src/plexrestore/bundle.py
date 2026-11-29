"""The model objects one PersonaPlex server holds: two Mimi codecs, LMGen and the tokenizer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from moshi.modules.streaming import StreamingModule


@dataclass
class ModelBundle:
    mimi: Any  # MimiModel: encodes the user's audio, decodes the model's
    other_mimi: Any  # MimiModel: kept in step with mimi, as in PersonaPlex's server
    lm_gen: Any  # LMGen
    tokenizer: Any  # sentencepiece: encode(text) -> ids, id_to_piece(id) -> str
    device: torch.device
    frame_size: int  # samples per 80 ms frame (1920 at 24 kHz)

    @property
    def sample_rate(self) -> int:
        return int(self.mimi.sample_rate)

    def modules(self) -> dict[str, StreamingModule]:
        """Everything whose streaming state makes up one session."""
        return {"mimi": self.mimi, "other_mimi": self.other_mimi, "lm_gen": self.lm_gen}

    def frames_seen(self) -> int:
        """Frames LMGen has taken since its last reset, system prompt included."""
        return int(self.lm_gen._streaming_state.offset)
