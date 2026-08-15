"""Evaluation metrics (T3).

IoU and Spearman ρ replicate the official Mu-SHROOM scorer semantics exactly
(vendor/mushroom_participant_kit/scorer.py, sha256 6ba482ea…) and are validated
against it to 1e-6 in tests/test_metrics_parity.py. Threshold-free metrics use
scikit-learn. Span types are (start, end) character index pairs, end-exclusive.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

Span = tuple[int, int]
SoftSpan = dict  # {"start": int, "end": int, "prob": float}


# ------------------------------------------------------------ official pair


def iou_chars(ref_spans: Sequence[Span], pred_spans: Sequence[Span]) -> float:
    """Character-set IoU, official semantics: 1.0 if both empty."""
    ref = {i for s, e in ref_spans for i in range(s, e)}
    pred = {i for s, e in pred_spans for i in range(s, e)}
    if not ref and not pred:
        return 1.0
    return len(ref & pred) / len(ref | pred)


def soft_vector(soft_spans: Sequence[SoftSpan], text_len: int) -> np.ndarray:
    """Per-character probability vector from soft spans (later spans win,
    matching the official scorer's assignment loop)."""
    v = np.zeros(text_len)
    for span in soft_spans:
        v[int(span["start"]) : int(span["end"])] = float(span["prob"])
    return v


def spearman_soft(
    ref_soft: Sequence[SoftSpan], pred_soft: Sequence[SoftSpan], text_len: int
) -> float:
    """Official Spearman ρ semantics, incl. the constant-vector special case:
    if either vector is constant (to 8 decimals), return 1.0 iff both are."""
    ref_vec = soft_vector(ref_soft, text_len)
    pred_vec = soft_vector(pred_soft, text_len)
    return spearman_vs_ref_vector(ref_vec, pred_vec)


def spearman_vs_ref_vector(ref_vec: np.ndarray, pred_vec: np.ndarray) -> float:
    """Official constant-handling on already-built per-char vectors."""
    n_ref = len({round(float(x), 8) for x in ref_vec})
    n_pred = len({round(float(x), 8) for x in pred_vec})
    if n_ref == 1 or n_pred == 1:
        return float(n_ref == n_pred)
    return float(spearmanr(ref_vec, pred_vec).correlation)


def recompute_hard_labels(soft_labels: Sequence[SoftSpan]) -> list[list[int]]:
    """Official binarization: keep prob > 0.5 spans, merge adjacent."""
    hard: list[list[int]] = []
    prev_end = -1
    for start, end in (
        (lbl["start"], lbl["end"])
        for lbl in sorted(soft_labels, key=lambda s: (s["start"], s["end"]))
        if lbl["prob"] > 0.5
    ):
        if start == prev_end:
            hard[-1][-1] = end
        else:
            hard.append([start, end])
        prev_end = end
    return hard


# ------------------------------------------------------------ threshold-free


def char_labels_from_spans(spans: Sequence[Span], text_len: int) -> np.ndarray:
    """Binary per-character labels from hard spans."""
    y = np.zeros(text_len, dtype=np.int8)
    for s, e in spans:
        y[s:e] = 1
    return y


def auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """AUROC; raises on degenerate labels (caller must handle, not hide)."""
    y_true = np.asarray(y_true)
    if len(np.unique(y_true)) < 2:
        raise ValueError("AUROC undefined: labels are single-class")
    return float(roc_auc_score(y_true, scores))


def auprc(y_true: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """(average precision, positive-class prevalence). Prevalence must always
    be reported next to AUPRC (03-PROTOCOL.md §2)."""
    y_true = np.asarray(y_true)
    if len(np.unique(y_true)) < 2:
        raise ValueError("AUPRC undefined: labels are single-class")
    return float(average_precision_score(y_true, scores)), float(y_true.mean())


def risk_coverage(y_true: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    """Selective-prediction metrics. `scores` = predicted hallucination score;
    confidence = -|score - median|? No: confidence is distance from the
    decision boundary is threshold-dependent, so we use the standard AURC
    formulation: rank by |score| certainty proxy = max(score, 1-score) after
    min-max scaling. To stay assumption-free we instead rank by extremity of
    the raw score: most-confident = furthest from the score median.

    Returns AURC and risk at 80% coverage, where risk = error rate of the
    binarized prediction (threshold = median score) on the covered subset.
    """
    y_true = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype=float)
    thr = float(np.median(s))
    pred = (s > thr).astype(int)
    conf = np.abs(s - thr)
    order = np.argsort(-conf)  # most confident first
    err = (pred[order] != y_true[order]).astype(float)
    cum_risk = np.cumsum(err) / np.arange(1, len(err) + 1)
    coverages = np.arange(1, len(err) + 1) / len(err)
    aurc = float(np.trapezoid(cum_risk, coverages))
    k80 = max(1, int(np.ceil(0.8 * len(err))))
    return {"aurc": aurc, "risk_at_80cov": float(cum_risk[k80 - 1])}


def ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Expected calibration error, equal-width bins. `probs` must be in [0,1]."""
    probs = np.asarray(probs, dtype=float)
    y_true = np.asarray(y_true).astype(float)
    if probs.min() < 0 or probs.max() > 1:
        raise ValueError("ECE requires probabilities in [0,1]")
    edges = np.linspace(0, 1, n_bins + 1)
    total = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (probs >= lo) & (probs < hi if i < n_bins - 1 else probs <= hi)
        if mask.sum() == 0:
            continue
        total += mask.mean() * abs(probs[mask].mean() - y_true[mask].mean())
    return float(total)


# ------------------------------------------------------------ span level


def span_prf(
    ref_spans: Sequence[Span],
    pred_spans: Sequence[Span],
    iou_threshold: float,
) -> dict[str, float]:
    """Partial-overlap span P/R/F1: a predicted span matches a reference span
    if their pairwise IoU >= threshold; greedy one-to-one matching by IoU."""
    pairs = []
    for i, r in enumerate(ref_spans):
        for j, p in enumerate(pred_spans):
            ov = iou_chars([(r[0], r[1])], [(p[0], p[1])])
            if ov >= iou_threshold:
                pairs.append((ov, i, j))
    pairs.sort(reverse=True)
    used_r: set[int] = set()
    used_p: set[int] = set()
    tp = 0
    for _, i, j in pairs:
        if i in used_r or j in used_p:
            continue
        used_r.add(i)
        used_p.add(j)
        tp += 1
    prec = tp / len(pred_spans) if pred_spans else (1.0 if not ref_spans else 0.0)
    rec = tp / len(ref_spans) if ref_spans else (1.0 if not pred_spans else 0.0)
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {"precision": prec, "recall": rec, "f1": f1}
