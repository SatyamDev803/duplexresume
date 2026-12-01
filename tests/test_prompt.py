"""Prompt budget, question extraction, resume prompt and session fingerprint."""

import pytest

from fakes import FakeTokenizer
from duplexresume.prompt import (
    PromptTooLong,
    build_hybrid_prompt,
    build_resume_prompt,
    check_budget,
    extract_questions,
    fingerprint,
    prompt_frames,
    voice_fingerprint,
    wrap_with_system_tags,
)


def test_prompt_frames_formula():
    assert prompt_frames(10.0, 100) == 236
    assert prompt_frames(0.0, 0) == 11


def test_extract_questions():
    text = "Hi. What is your name? Great. Why Rust?"
    assert extract_questions(text) == ["What is your name?", "Why Rust?"]


def test_extract_questions_dedups_in_order_and_ignores_spacing():
    text = "Why Rust?  Tell me more.\nwhy   rust? And your notice period?"
    assert extract_questions(text) == ["Why Rust?", "And your notice period?"]


def test_build_resume_prompt_contains_parts():
    prompt = build_resume_prompt(
        "You interview backend engineers.",
        ["What is your name?", "Why Rust?"],
        "Name Arjun Mehta; 3 years of experience.",
    )
    role = prompt.index("You interview backend engineers.")
    asked = prompt.index("Questions already asked:")
    told = prompt.index("What the candidate told you:")
    end = prompt.index("Continue the interview; do not greet again.")
    assert role < asked < told < end
    assert "What is your name?" in prompt and "Why Rust?" in prompt
    assert "Arjun Mehta" in prompt


def test_build_resume_prompt_without_questions_or_facts():
    prompt = build_resume_prompt("Role.", [], "")
    assert "Questions already asked:" not in prompt
    assert "What the candidate told you:" not in prompt
    assert prompt.endswith("Continue the interview; do not greet again.")


def test_build_hybrid_prompt_is_role_then_facts_only():
    prompt = build_hybrid_prompt(" You interview backend engineers. ", "name: Arjun. notice period: 45 days.")
    assert prompt == (
        "You interview backend engineers.\n"
        "What the candidate told you: name: Arjun. notice period: 45 days."
    )
    assert "Questions already asked" not in prompt and "greet" not in prompt
    assert build_hybrid_prompt("Role.", "  ") == "Role."


def test_voice_fingerprint_ignores_text_prompt_only():
    assert voice_fingerprint("NATF2.pt", 512) == voice_fingerprint("NATF2.pt", 512)
    assert voice_fingerprint("NATF2.pt", 512) != voice_fingerprint("NATF1.pt", 512)
    assert voice_fingerprint("NATF2.pt", 512) != voice_fingerprint("NATF2.pt", 256)
    assert voice_fingerprint("NATF2.pt", 512) != fingerprint("NATF2.pt", "", 512)


def test_wrap_with_system_tags_matches_personaplex():
    assert wrap_with_system_tags("  Be kind. ") == "<system> Be kind. <system>"
    assert wrap_with_system_tags("<system> Be kind. <system>") == "<system> Be kind. <system>"


def test_check_budget_counts_system_tags():
    tok = FakeTokenizer()
    # 5 words + the two <system> tags the server adds = 7 tokens; 0 s voice -> 7 + 11.
    assert check_budget("one two three four five", tok, 0.0, 50) == 18


def test_check_budget_raises_over_cap():
    tok = FakeTokenizer()
    prompt = " ".join(["word"] * 40)  # 42 tokens with tags; 2 s voice -> 25 + 42 + 11 = 78
    with pytest.raises(PromptTooLong) as info:
        check_budget(prompt, tok, 2.0, 50)
    assert (info.value.frames, info.value.cap) == (78, 50)
    assert check_budget(prompt, tok, 2.0, 78) == 78


def test_fingerprint_changes_with_cap():
    base = fingerprint("NATF0.pt", "You interview.", 512)
    assert base == fingerprint("NATF0.pt", "You interview.", 512)
    assert base != fingerprint("NATF0.pt", "You interview.", 768)
    assert base != fingerprint("NATM1.pt", "You interview.", 512)
    assert base != fingerprint("NATF0.pt", "You interview!", 512)
    assert len(base) == 64


def test_fingerprint_fields_do_not_run_together():
    assert fingerprint("ab", "c", 512) != fingerprint("a", "bc", 512)
