"""T6 cascade property tests with a synthetic signal/judge pair."""

import numpy as np
import pytest
from src.eval.cascade import (
    cascade_char_scores,
    oracle_router,
    random_router,
    realized_rate,
    select_escalation,
    uncertainty_from_threshold,
)
from src.eval.metrics import auroc


def test_select_escalation_budget_edges():
    u = np.arange(10, dtype=float)
    assert select_escalation(u, 0.0).sum() == 0
    assert select_escalation(u, 1.0).sum() == 10
    assert select_escalation(u, 0.3).sum() == 3


def test_select_escalation_picks_most_uncertain():
    u = np.array([0.0, 5.0, 1.0, 4.0])
    mask = select_escalation(u, 0.5)
    assert mask.tolist() == [False, True, False, True]


def test_uncertainty_peaks_at_threshold():
    s = np.array([0.1, 0.5, 0.9])
    u = uncertainty_from_threshold(s, 0.5)
    assert u.argmax() == 1


def test_cascade_mixes_predictions():
    sig = [np.array([0.1]), np.array([0.2])]
    judge = [np.array([0.9]), np.array([0.8])]
    out = cascade_char_scores(sig, judge, np.array([True, False]))
    assert out[0][0] == 0.9 and out[1][0] == 0.2


def test_cascade_misaligned_raises():
    with pytest.raises(ValueError):
        cascade_char_scores([np.array([0.1])], [], np.array([True]))


def _synthetic(seed=0, n=400, chars=30):
    """Signal AUROC ~0.75, judge ~0.95; uncertainty = closeness to 0."""
    rng = np.random.default_rng(seed)
    y, sig, judge = [], [], []
    for _ in range(n):
        yy = (rng.uniform(size=chars) < 0.3).astype(int)
        sig.append(yy * 1.0 + rng.normal(0, 0.9, chars))
        judge.append(yy * 1.0 + rng.normal(0, 0.25, chars))
        y.append(yy)
    return y, sig, judge, rng


def _pooled_auroc(y, scores):
    return auroc(np.concatenate(y), np.concatenate(scores))


def test_full_budget_equals_judge_zero_equals_signal():
    y, sig, judge, rng = _synthetic()
    resp_score = np.array([s.mean() for s in sig])
    u = uncertainty_from_threshold(resp_score, float(np.median(resp_score)))
    m0 = select_escalation(u, 0.0, rng)
    m1 = select_escalation(u, 1.0, rng)
    assert _pooled_auroc(y, cascade_char_scores(sig, judge, m0)) == _pooled_auroc(y, sig)
    assert _pooled_auroc(y, cascade_char_scores(sig, judge, m1)) == _pooled_auroc(y, judge)


def test_oracle_beats_random_at_equal_budget():
    y, sig, judge, rng = _synthetic()
    gain = np.array(
        [
            auroc(yy, jj) - auroc(yy, ss)
            if len(np.unique(yy)) == 2
            else 0.0
            for yy, ss, jj in zip(y, sig, judge, strict=True)
        ]
    )
    b = 0.25
    q_oracle = _pooled_auroc(y, cascade_char_scores(sig, judge, oracle_router(gain, b)))
    q_random = _pooled_auroc(
        y, cascade_char_scores(sig, judge, random_router(len(y), b, np.random.default_rng(7)))
    )
    assert q_oracle > q_random


def test_realized_rate_reported():
    mask = np.array([True, False, True, False])
    assert realized_rate(mask) == 0.5
