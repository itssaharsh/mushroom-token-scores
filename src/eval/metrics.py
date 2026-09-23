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
    if not (np.all(np.isfinite(ref_vec)) and np.all(np.isfinite(pred_vec))):
        raise ValueError("spearman: non-finite value in a per-char vector")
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


def risk_coverage(
    y_true: np.ndarray, scores: np.ndarray, threshold: float | None = None
) -> dict[str, float]:
    """Selective-prediction metrics (AURC-style).

    Binarize at `threshold` — a value chosen on VALIDATION. The default (score
    median) forces 50% predicted-positive and is only sensible near 50%
    prevalence; pass a validated threshold when reporting. Confidence =
    |score - threshold|. Risk at coverage c = error rate of the binarized
    prediction on the c most-confident characters; AURC = mean risk over all
    coverage levels. Ties in confidence are handled order-invariantly (error
    rate averaged within each tie group), since every character of a token
    shares one score.
    """
    y_true = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype=float)
    if not np.all(np.isfinite(s)):
        raise ValueError("risk_coverage requires finite scores")
    thr = float(np.median(s)) if threshold is None else float(threshold)
    pred = (s > thr).astype(int)
    conf = np.abs(s - thr)
    order = np.argsort(-conf, kind="stable")  # most confident first
    err = (pred[order] != y_true[order]).astype(float)
    _, first, counts = np.unique(-conf[order], return_index=True, return_counts=True)
    err = np.repeat(np.add.reduceat(err, first) / counts, counts)  # tie-group mean
    cum_risk = np.cumsum(err) / np.arange(1, len(err) + 1)
    aurc = float(cum_risk.mean())
    k80 = max(1, int(np.ceil(0.8 * len(err))))
    return {"aurc": aurc, "risk_at_80cov": float(cum_risk[k80 - 1]), "threshold": thr}


def ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Expected calibration error, equal-width bins. `probs` must be in [0,1]."""
    probs = np.asarray(probs, dtype=float)
    y_true = np.asarray(y_true).astype(float)
    if not np.all(np.isfinite(probs)) or probs.min() < 0 or probs.max() > 1:
        raise ValueError("ECE requires finite probabilities in [0,1]")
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
    if their pairwise IoU >= threshold; MAXIMUM one-to-one matching (Hungarian
    assignment on the eligibility matrix — greedy-by-IoU under-counts)."""
    from scipy.optimize import linear_sum_assignment

    tp = 0
    if ref_spans and pred_spans:
        elig = np.array(
            [
                [float(iou_chars([(r[0], r[1])], [(p[0], p[1])]) >= iou_threshold) for p in pred_spans]
                for r in ref_spans
            ]
        )
        ri, pj = linear_sum_assignment(-elig)
        tp = int(elig[ri, pj].sum())
    prec = tp / len(pred_spans) if pred_spans else (1.0 if not ref_spans else 0.0)
    rec = tp / len(ref_spans) if ref_spans else (1.0 if not pred_spans else 0.0)
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {"precision": prec, "recall": rec, "f1": f1}
