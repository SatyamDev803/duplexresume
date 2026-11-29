"""Tests for the CPU fakes that stand in for PersonaPlex's models before the GPU run.

The fakes are only useful if a broken save/restore makes them misbehave, so these tests
check that their output depends on both the streaming state and the global RNG.
"""

import copy

import torch
from moshi.modules.streaming import StreamingModule

from fakes import FakeLMGen, FakeMimi, FakeTokenizer


def _codes(i: int) -> torch.Tensor:
    return (torch.arange(8, dtype=torch.long).view(1, 8, 1) * (i + 1)) % 2048


def _run(lm: FakeLMGen, start: int, n: int) -> list[torch.Tensor | None]:
    return [lm.step(_codes(start + i)) for i in range(n)]


def _same(a: list[torch.Tensor | None], b: list[torch.Tensor | None]) -> bool:
    return all(
        x is not None and y is not None and torch.equal(x, y)
        for x, y in zip(a, b, strict=True)
    )


def _started_lm(**kwargs) -> FakeLMGen:
    lm = FakeLMGen(**kwargs)
    lm.streaming_forever(1)
    return lm


def _pcm(i: int) -> torch.Tensor:
    return (0.5 * torch.sin(torch.arange(1920) * 0.01 * (i + 1))).view(1, 1, 1920)


def test_fake_lmgen_state_roundtrip_via_personaplex_api():
    torch.manual_seed(0)
    lm = _started_lm()
    _run(lm, 0, 10)
    saved = copy.deepcopy(lm.get_streaming_state())
    rng = torch.get_rng_state()
    a = _run(lm, 10, 5)

    lm.set_streaming_state(saved)
    torch.set_rng_state(rng)
    b = _run(lm, 10, 5)

    assert _same(a, b)


def test_fake_lmgen_output_needs_both_state_and_rng():
    torch.manual_seed(0)
    lm = _started_lm()
    _run(lm, 0, 10)
    saved = copy.deepcopy(lm.get_streaming_state())
    rng = torch.get_rng_state()
    a = _run(lm, 10, 5)

    lm.set_streaming_state(copy.deepcopy(saved))  # state back, RNG not
    without_rng = _run(lm, 10, 5)
    torch.set_rng_state(rng)  # RNG back, state not (it moved on 5 more frames)
    without_state = _run(lm, 10, 5)

    assert not _same(a, without_rng)
    assert not _same(a, without_state)


async def test_fake_lmgen_delay_shapes_and_system_prompt():
    lm = _started_lm(voice_prompt_s=2.0)
    mimi = FakeMimi()
    mimi.streaming_forever(1)
    assert isinstance(lm, StreamingModule)
    assert lm.lm_model.dep_q == 8

    lm.load_voice_prompt("voices/NATF0.pt")
    lm.text_prompt_tokens = [5, 6, 7]
    assert lm.voice_prompt == "voices/NATF0.pt"

    async def dead() -> bool:
        return False

    await lm.step_system_prompts_async(mimi, is_alive=dead)
    assert lm.frames_seen() == 0

    await lm.step_system_prompts_async(mimi)
    expected = round(12.5 * 2.0) + 3 + 11
    assert lm.frames_seen() == expected
    assert lm.system_prompt_frames == expected

    lm.reset_streaming()
    assert lm.frames_seen() == 0
    assert lm.step(_codes(0)) is None
    out = lm.step(_codes(1))
    assert out is not None
    assert out.shape == (1, 9, 1)
    assert out.dtype == torch.long
    assert lm.frames_seen() == 2


def test_fake_mimi_shapes_and_state_roundtrip():
    mimi = FakeMimi()
    mimi.streaming_forever(1)
    assert isinstance(mimi, StreamingModule)
    assert mimi.sample_rate == 24000
    assert mimi.frame_rate == 12.5

    for i in range(3):
        mimi.encode(_pcm(i))
    saved = copy.deepcopy(mimi.get_streaming_state())
    a = [mimi.encode(_pcm(i)) for i in range(3, 6)]
    a_pcm = mimi.decode(a[0])

    mimi.set_streaming_state(saved)
    b = [mimi.encode(_pcm(i)) for i in range(3, 6)]
    b_pcm = mimi.decode(b[0])

    assert a[0].shape == (1, 8, 1)
    assert a[0].dtype == torch.long
    assert a_pcm.shape == (1, 1, 1920)
    assert a_pcm.dtype == torch.float32
    assert a_pcm.abs().max() <= 1.0
    assert all(torch.equal(x, y) for x, y in zip(a, b, strict=True))
    assert torch.equal(a_pcm, b_pcm)

    mimi.reset_streaming()
    assert not torch.equal(mimi.encode(_pcm(0)), mimi.encode(_pcm(0)))


def test_fake_tokenizer_one_id_per_word():
    tok = FakeTokenizer()
    ids = tok.encode("hello  world\nhello")
    assert len(ids) == 3
    assert ids[0] == ids[2] != ids[1]
    assert all(i not in (0, 3) for i in ids)
    assert tok.id_to_piece(ids[1]) == "▁world"
