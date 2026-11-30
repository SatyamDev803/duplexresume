"""Heuristic scoring of the model's text stream (spot-checked by hand in the write-up)."""

from duplexresume.score import recall, regreeted, repeated_questions
from duplexresume.script import Fact

FACTS = [
    Fact(key="name", accept=["Arjun Mehta", "Arjun"], stated_in_turn=0),
    Fact(key="notice period", accept=["45 days", "forty-five days"], stated_in_turn=3),
    Fact(key="language", accept=["Rust"], stated_in_turn=1),
]


def test_recall_matches_variants():
    text = "So, ARJUN, you said your notice is Forty-Five days, right?"
    assert recall(text, FACTS) == {"name": True, "notice period": True, "language": False}


def test_recall_needs_whole_words():
    assert recall("I trust the process.", FACTS)["language"] is False


def test_repeated_questions_threshold():
    before = ["What is your name?", "Why did you choose Rust?"]
    after = ["what's your name?", "Why did you pick Rust?", "How do you handle on-call?"]
    assert repeated_questions(before, after, threshold=0.8) == [
        "what's your name?",
        "Why did you pick Rust?",
    ]
    assert repeated_questions(before, after, threshold=0.99) == []


def test_regreeted():
    assert regreeted("Hello again! Welcome back.")
    assert regreeted("hi, nice to meet you")
    assert not regreeted("So, tell me about your last project.")
    assert not regreeted("This is a high-throughput system.")  # "hi" inside a word
