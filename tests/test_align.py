"""T1 alignment unit tests.

Latin-only tests would pass while the pipeline is broken for AR/HI/ZH
(04-IMPLEMENTATION.md), so non-Latin scripts are the core cases here.
"""

import numpy as np
import pytest

from src.data.align import (
    Alignment,
    _BYTE_DECODER,
    align_record,
    detect_convention,
    project_scores,
)

# forward GPT-2 byte->unicode map, for constructing byte-BPE test tokens
_BYTE_ENCODER = {b: ch for ch, b in _BYTE_DECODER.items()}


def bb(raw: bytes) -> str:
    """Encode raw bytes as a byte-BPE surface token."""
    return "".join(_BYTE_ENCODER[b] for b in raw)


# ---------------------------------------------------------------- arabic


def test_sentencepiece_arabic_leading_space():
    text = "مرحبا بالعالم"
    tokens = ["▁مرحبا", "▁بالعالم"]
    a = align_record(tokens, text)
    assert a.ok and a.convention == "sentencepiece"
    assert not a.round_trip_exact  # leading space stripped
    assert a.coverage == 1.0
    scores = project_scores(np.array([1.0, 2.0]), a, len(text))
    assert (scores[:5] == 1.0).all()  # مرحبا
    assert (scores[5:] == 2.0).all()  # space + بالعالم both from token 1


# ---------------------------------------------------------------- hindi


def test_sentencepiece_hindi_combining_marks():
    text = "नमस्ते दुनिया"
    tokens = ["▁नम", "स्ते", "▁दुनिया"]
    a = align_record(tokens, text)
    assert a.ok and a.coverage == 1.0
    scores = project_scores(np.array([1.0, 2.0, 3.0]), a, len(text))
    assert (scores[:2] == 1.0).all()  # नम
    assert (scores[2:6] == 2.0).all()  # स्ते (with combining marks)
    assert (scores[6:] == 3.0).all()  # space + दुनिया


# ---------------------------------------------------------------- chinese


def test_bytebpe_chinese_split_codepoint():
    # 你 = e4 bd a0, 好 = e5 a5 bd — split mid-codepoint across three tokens
    text = "你好"
    tokens = [bb(b"\xe4\xbd"), bb(b"\xa0\xe5\xa5"), bb(b"\xbd")]
    a = align_record(tokens, text)
    assert a.ok and a.round_trip_exact
    assert a.char_token_map[0] == [0, 1]  # 你 built from tokens 0 and 1
    assert a.char_token_map[1] == [1, 2]  # 好 built from tokens 1 and 2
    scores = project_scores(np.array([0.0, 2.0, 4.0]), a, 2)
    assert scores[0] == pytest.approx(1.0)  # mean(0, 2)
    assert scores[1] == pytest.approx(3.0)  # mean(2, 4)


def test_sentencepiece_byte_fallback_chinese():
    text = "你"
    tokens = ["<0xE4>", "<0xBD>", "<0xA0>"]
    a = align_record(tokens, text)
    assert a.ok and a.round_trip_exact
    assert a.char_token_map[0] == [0, 1, 2]
    scores = project_scores(np.array([3.0, 6.0, 9.0]), a, 1)
    assert scores[0] == pytest.approx(6.0)


# ---------------------------------------------------------------- emoji


def test_emoji_with_variation_selector():
    text = "I ❤️ pizza"
    tokens = ["I", bb(" ❤️".encode()), bb(" pizza".encode())]
    a = align_record(tokens, text)
    assert a.ok and a.round_trip_exact
    # ❤ and the (invisible) variation selector U+FE0F are chars 2 and 3
    scores = project_scores(np.array([1.0, 2.0, 3.0]), a, len(text))
    assert scores[0] == 1.0
    assert scores[2] == 2.0 and scores[3] == 2.0
    assert (scores[4:] == 3.0).all()


# ---------------------------------------------------------------- conventions


def test_bytebpe_english():
    text = "Hello world"
    tokens = ["Hello", "Ġworld"]
    a = align_record(tokens, text)
    assert a.convention == "bytebpe"
    assert a.ok and a.round_trip_exact


def test_plain_pieces_gguf_style():
    text = "Hej på dig"
    tokens = ["Hej", " på", " dig"]
    a = align_record(tokens, text)
    assert a.ok and a.round_trip_exact


def test_special_tokens_contribute_nothing():
    text = "Hi there"
    tokens = ["<s>", "▁Hi", "▁there", "</s>"]
    a = align_record(tokens, text)
    assert a.ok and a.coverage == 1.0
    scores = project_scores(np.array([99.0, 1.0, 2.0, 99.0]), a, len(text))
    assert (scores[:2] == 1.0).all()
    assert (scores[2:] == 2.0).all()  # specials' 99s never reach any char


def test_detect_convention():
    assert detect_convention(["▁a", "b"]) == "sentencepiece"
    assert detect_convention(["a", "Ġb"]) == "bytebpe"
    assert detect_convention(["a", " b"]) == "plain"


# ---------------------------------------------------------------- flagging


def test_garbage_alignment_is_flagged_not_silent():
    a = align_record(["xyzzy", "plugh"], "completely different text here")
    assert not a.ok
    assert a.coverage < 0.5


def test_uncovered_chars_fill_nearest_left_then_right():
    a = Alignment(
        ok=True, convention="plain", round_trip_exact=False, coverage=0.6,
        n_tokens=2, char_token_map=[[], [0], [], [], [1]],
    )
    scores = project_scores(np.array([1.0, 5.0]), a, 5)
    # char 0: nothing to the left -> takes right neighbor (1.0)
    # chars 2,3: nearest left covered char is char 1 (1.0)
    assert list(scores) == [1.0, 1.0, 1.0, 1.0, 5.0]


def test_fully_uncovered_row_raises():
    a = Alignment(
        ok=False, convention="plain", round_trip_exact=False, coverage=0.0,
        n_tokens=1, char_token_map=[[], [], []],
    )
    with pytest.raises(ValueError):
        project_scores(np.array([1.0]), a, 3)


def test_length_mismatch_raises():
    a = Alignment(
        ok=True, convention="plain", round_trip_exact=True, coverage=1.0,
        n_tokens=1, char_token_map=[[0]],
    )
    with pytest.raises(ValueError):
        project_scores(np.array([1.0]), a, 2)
