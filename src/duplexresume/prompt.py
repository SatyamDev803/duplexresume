"""System-prompt budget and the resume prompts used by the `text` and `hybrid-gpu` modes.

PersonaPlex pins the system prompt in memory, up to `max_pinned_frames` frames, and
raises an error above that. A resume prompt (role, questions already asked, facts so far)
must therefore fit the cap, counted the way the server counts it.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Protocol

FRAME_RATE_HZ = 12.5
PROMPT_SILENCE_FRAMES = 11  # silences around the text prompt (PersonaPlex README formula)


class Tokenizer(Protocol):
    def encode(self, text: str) -> list[int]: ...


class PromptTooLong(Exception):
    def __init__(self, frames: int, cap: int) -> None:
        super().__init__(f"system prompt needs {frames} frames; the cap is {cap}")
        self.frames = frames
        self.cap = cap


def wrap_with_system_tags(text: str) -> str:
    """Copy of moshi.server.wrap_with_system_tags at 16419a2. Never import moshi.server:
    it calls main() at module level, which parses sys.argv and starts the server."""
    cleaned = text.strip()
    if cleaned.startswith("<system>") and cleaned.endswith("<system>"):
        return cleaned
    return f"<system> {cleaned} <system>"


def prompt_frames(voice_prompt_s: float, text_tokens: int) -> int:
    """Frames the system prompt takes: round(12.5 x voice seconds) + text tokens + 11."""
    return round(FRAME_RATE_HZ * voice_prompt_s) + text_tokens + PROMPT_SILENCE_FRAMES


def extract_questions(model_text: str) -> list[str]:
    """Sentences ending in '?', stripped, first occurrence kept (case and spacing ignored)."""
    questions: list[str] = []
    seen: set[str] = set()
    for sentence in re.split(r"(?<=[.!?])\s+", model_text):
        sentence = " ".join(sentence.split())
        key = sentence.lower()
        if sentence.endswith("?") and key not in seen:
            seen.add(key)
            questions.append(sentence)
    return questions


def build_resume_prompt(role_prompt: str, questions_asked: list[str], facts_summary: str) -> str:
    """Role prompt, then the questions already asked, then the facts, then the instruction."""
    parts = [role_prompt.strip()]
    if questions_asked:
        parts.append("Questions already asked: " + " ".join(questions_asked))
    if facts_summary.strip():
        parts.append("What the candidate told you: " + facts_summary.strip())
    parts.append("Continue the interview; do not greet again.")
    return "\n".join(parts)


def build_hybrid_prompt(role_prompt: str, facts_summary: str) -> str:
    """Role prompt, then the facts, worded as in build_resume_prompt. No questions and no
    "do not greet again": the hybrid restores the dialogue state, which already holds them."""
    parts = [role_prompt.strip()]
    if facts_summary.strip():
        parts.append("What the candidate told you: " + facts_summary.strip())
    return "\n".join(parts)


def check_budget(prompt: str, tokenizer: Tokenizer, voice_prompt_s: float, max_pinned_frames: int) -> int:
    """Frames `prompt` takes once the server wraps it in <system> tags; raises PromptTooLong
    above the cap."""
    tokens = len(tokenizer.encode(wrap_with_system_tags(prompt)))
    frames = prompt_frames(voice_prompt_s, tokens)
    if frames > max_pinned_frames:
        raise PromptTooLong(frames, max_pinned_frames)
    return frames


def fingerprint(voice_prompt: str, text_prompt: str, max_pinned_frames: int) -> str:
    """sha256 of the settings a restored state depends on; differs if any of them does."""
    payload = json.dumps([voice_prompt, text_prompt, max_pinned_frames], ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def voice_fingerprint(voice_prompt: str, max_pinned_frames: int) -> str:
    """sha256 of the settings a hybrid reconnect must share with the saved session: all of
    `fingerprint` except the text prompt, which the hybrid replaces by design."""
    payload = json.dumps([voice_prompt, max_pinned_frames], ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
