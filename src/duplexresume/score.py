"""Heuristic scores on the model's text stream.

These are string heuristics, not judgements: the README must say so, and transcripts are
spot-checked by hand.
"""

from __future__ import annotations

import difflib
import re

from duplexresume.script import Fact

_GREETING = re.compile(r"\b(hello|hi|hey|welcome|nice to meet)\b", re.IGNORECASE)


def _normalize(text: str) -> str:
    """Lowercase, punctuation to spaces, single spaces, padded so matches are whole words."""
    return " " + " ".join(re.sub(r"[^0-9a-z]+", " ", text.lower()).split()) + " "


def recall(text_after: str, facts: list[Fact]) -> dict[str, bool]:
    """Per fact: does any accepted phrasing appear (as whole words) in the text?"""
    text = _normalize(text_after)
    return {f.key: any(_normalize(a) in text for a in f.accept) for f in facts}


def repeated_questions(before: list[str], after: list[str], threshold: float = 0.8) -> list[str]:
    """Questions asked after the reconnect that closely match one asked before it."""
    previous = [_normalize(q) for q in before]
    return [
        q
        for q in after
        if any(difflib.SequenceMatcher(None, _normalize(q), p).ratio() >= threshold for p in previous)
    ]


def regreeted(text_first_10s: str) -> bool:
    """Did the model greet again right after the reconnect?"""
    return _GREETING.search(text_first_10s) is not None
