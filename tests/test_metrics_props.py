"""T3 property tests (04-IMPLEMENTATION.md testing requirements)."""

import numpy as np
import pytest

from src.eval.metrics import (
    auprc,
    auroc,
    char_labels_from_spans,
    ece,
    iou_chars,
    recompute_hard_labels,
    risk_coverage,
    span_prf,
    spearman_soft,
)
from src.eval.stats import bootstrap_ci, delong_test, holm_bonferroni


def test_iou_perfect_prediction_is_1():
    assert iou_chars([(3, 9)], [(3, 9)]) == 1.0


def test_iou_disjoint_is_0():
    assert iou_chars([(0, 5)], [(5, 10)]) == 0.0


def test_iou_both_empty_is_1():
    assert iou_chars([], []) == 1.0


def test_iou_half_overlap():
    assert iou_chars([(0, 4)], [(2, 6)]) == pytest.approx(2 / 6)


def test_recompute_hard_labels_merges_and_filters():
    soft = [
        {"start": 0, "end": 3, "prob": 0.9},
        {"start": 3, "end": 6, "prob": 0.8},   # adjacent -> merged
        {"start": 10, "end": 12, "prob": 0.5},  # not > 0.5 -> dropped
        {"start": 20, "end": 22, "prob": 1.0},
    ]
    assert recompute_hard_labels(soft) == [[0, 6], [20, 22]]


def test_auroc_inverted_scores():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    y[0], y[1] = 0, 1  # both classes present
    s = rng.normal(size=200) + y
    assert auroc(y, -s) == pytest.approx(1 - auroc(y, s))


def test_auroc_constant_scores_is_half():
    y = np.array([0, 1, 0, 1])
    assert auroc(y, np.ones(4)) == pytest.approx(0.5)


def test_auroc_single_class_raises():
    with pytest.raises(ValueError):
        auroc(np.zeros(10), np.arange(10))


def test_spearman_constant_pred_vs_varying_ref_is_0():
    ref = [{"start": 0, "end": 3, "prob": 0.7}]
    assert spearman_soft(ref, [], 10) == 0.0


def test_spearman_both_constant_is_1():
    assert spearman_soft([], [], 10) == 1.0


def test_auprc_reports_prevalence():
    y = np.array([0, 0, 0, 1])
    ap, prev = auprc(y, np.array([0.1, 0.2, 0.3, 0.9]))
    assert prev == 0.25
    assert ap == 1.0  # perfect ranking


def test_char_labels_from_spans():
    y = char_labels_from_spans([(1, 3)], 5)
    assert y.tolist() == [0, 1, 1, 0, 0]


def test_risk_coverage_perfect_separation():
    y = np.array([0] * 50 + [1] * 50)
    s = np.concatenate([np.linspace(0, 0.4, 50), np.linspace(0.6, 1, 50)])
    rc = risk_coverage(y, s)
    assert rc["risk_at_80cov"] == 0.0
    assert rc["aurc"] == pytest.approx(0.0, abs=1e-6)


def test_ece_perfectly_calibrated_bins():
    rng = np.random.default_rng(0)
    probs = np.full(4000, 0.75)
    y = (rng.uniform(size=4000) < 0.75).astype(int)
    assert ece(y, probs) < 0.02


def test_ece_rejects_out_of_range():
    with pytest.raises(ValueError):
        ece(np.array([0, 1]), np.array([-0.1, 0.5]))


def test_span_prf_exact_match():
    r = span_prf([(0, 5), (10, 15)], [(0, 5), (10, 15)], 0.5)
    assert r == {"precision": 1.0, "recall": 1.0, "f1": 1.0}


def test_span_prf_partial_overlap_threshold():
    # pred (0,4) vs ref (2,6): IoU = 2/6 -> matches at 0.3, not at 0.5
    assert span_prf([(2, 6)], [(0, 4)], 0.3)["f1"] == 1.0
    assert span_prf([(2, 6)], [(0, 4)], 0.5)["f1"] == 0.0


def test_span_prf_empty_cases():
    assert span_prf([], [], 0.5)["f1"] == 1.0
    assert span_prf([(0, 3)], [], 0.5)["recall"] == 0.0


def test_delong_identical_scores_p1():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 300)
    y[:2] = [0, 1]
    s = rng.normal(size=300) + y
    r = delong_test(y, s, s)
    assert r["p"] == pytest.approx(1.0)
    assert r["auc_a"] == pytest.approx(r["auc_b"])


def test_delong_detects_strong_difference():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 500)
    y[:2] = [0, 1]
    good = y + rng.normal(scale=0.3, size=500)
    bad = rng.normal(size=500)
    r = delong_test(y, good, bad)
    assert r["p"] < 1e-6
    from sklearn.metrics import roc_auc_score

    assert r["auc_a"] == pytest.approx(roc_auc_score(y, good), abs=1e-9)


def test_holm_bonferroni_known_example():
    adj = holm_bonferroni([0.01, 0.04, 0.03, 0.005])
    assert adj == pytest.approx([0.03, 0.06, 0.06, 0.02])


def test_bootstrap_ci_covers_at_nominal_rate():
    rng = np.random.default_rng(3)
    true_mean = 5.0
    n_sims, hits = 150, 0
    for i in range(n_sims):
        sample = rng.normal(true_mean, 2.0, size=60)
        ci = bootstrap_ci(sample, n_boot=300, seed=i)
        hits += ci["lo"] <= true_mean <= ci["hi"]
    assert 0.87 <= hits / n_sims <= 0.99
