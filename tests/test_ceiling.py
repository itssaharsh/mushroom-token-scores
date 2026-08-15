"""T2 ceiling property tests."""

import numpy as np
import pytest

from src.eval.ceiling import (
    annotator_masks,
    krippendorff_alpha_binary,
    loo_iou,
    pairwise_iou,
)


def _mask(text_len, spans):
    m = np.zeros(text_len, dtype=bool)
    for s, e in spans:
        m[s:e] = True
    return m


def test_annotator_masks_none_labels():
    ann = [{"annotator_id": "a", "labels": None}]
    (m,) = annotator_masks(ann, 5)
    assert not m.any()


def test_pairwise_perfect_agreement():
    masks = [_mask(10, [(2, 5)])] * 3
    assert pairwise_iou(masks) == 1.0


def test_pairwise_needs_two():
    assert pairwise_iou([_mask(10, [(0, 2)])]) is None


def test_pairwise_all_empty_is_1():
    masks = [_mask(10, [])] * 2
    assert pairwise_iou(masks) == 1.0  # official both-empty semantics


def test_loo_perfect_agreement():
    masks = [_mask(10, [(2, 5)])] * 4
    assert loo_iou(masks) == 1.0


def test_loo_needs_three():
    assert loo_iou([_mask(10, [(0, 2)])] * 2) is None


def test_loo_strict_majority():
    # 4 annotators: 3 mark (0,4), 1 marks nothing.
    # For the dissenter: rest = 3x(0,4), majority=(0,4), IoU=0.
    # For each marker: rest = 2x(0,4)+empty -> 2/3 > 0.5 -> majority=(0,4), IoU=1.
    masks = [_mask(8, [(0, 4)])] * 3 + [_mask(8, [])]
    assert loo_iou(masks) == pytest.approx(3 / 4)


def test_krippendorff_perfect_agreement_is_1():
    resp = [[_mask(20, [(3, 9)])] * 3, [_mask(15, [(0, 5)])] * 4]
    assert krippendorff_alpha_binary(resp) == pytest.approx(1.0)


def test_krippendorff_independent_random_near_0():
    rng = np.random.default_rng(0)
    resp = []
    for _ in range(200):
        n = 30
        resp.append([rng.uniform(size=n) < 0.5 for _ in range(3)])
    alpha = krippendorff_alpha_binary(resp)
    assert abs(alpha) < 0.05


def test_krippendorff_no_variation_returns_none():
    resp = [[_mask(10, [])] * 3]
    assert krippendorff_alpha_binary(resp) is None


def test_krippendorff_known_small_example():
    # 2 coders, 4 units: agree on 3, disagree on 1.
    # o11 = 2 (unit1), o00 = 4 (units 3,4), o01 = 2 (unit2)
    # n=8, n1=3, n0=5, De = 2*3*5/(8*7) = 30/56, Do = 2/8 = 0.25
    # alpha = 1 - 0.25/(30/56) = 1 - 14/30 = 8/15
    a = np.array([True, True, False, False])
    b = np.array([True, False, False, False])
    alpha = krippendorff_alpha_binary([[a, b]])
    assert alpha == pytest.approx(8 / 15)
