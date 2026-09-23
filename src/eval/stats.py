"""Statistical machinery (T3): response-level bootstrap CIs, DeLong test,
Holm–Bonferroni correction.

The bootstrap resamples RESPONSES, never characters — characters within a
response are not independent (03-PROTOCOL.md §7).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from scipy.stats import norm


def bootstrap_ci(
    per_response_values: Sequence[float],
    n_boot: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
    stat: Callable[[np.ndarray], float] = np.mean,
) -> dict[str, float]:
    """Percentile bootstrap CI for a statistic of per-response values."""
    vals = np.asarray(per_response_values, dtype=float)
    rng = np.random.default_rng(seed)
    boots = np.array(
        [stat(vals[rng.integers(0, len(vals), len(vals))]) for _ in range(n_boot)]
    )
    return {
        "point": float(stat(vals)),
        "lo": float(np.percentile(boots, 100 * alpha / 2)),
        "hi": float(np.percentile(boots, 100 * (1 - alpha / 2))),
        "n": int(len(vals)),
        "n_boot": n_boot,
    }


def bootstrap_ci_pooled(
    groups: Sequence[tuple[np.ndarray, np.ndarray]],
    metric: Callable[[np.ndarray, np.ndarray], float],
    n_boot: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, float]:
    """CI for a metric computed on POOLED per-char data, resampling at the
    response level. `groups` = [(y_true_chars, score_chars), ...] per response.
    Degenerate resamples (metric raises) are skipped and counted."""
    rng = np.random.default_rng(seed)
    y_all = np.concatenate([g[0] for g in groups])
    s_all = np.concatenate([g[1] for g in groups])
    point = metric(y_all, s_all)
    boots = []
    n_degenerate = 0
    for _ in range(n_boot):
        idx = rng.integers(0, len(groups), len(groups))
        y = np.concatenate([groups[i][0] for i in idx])
        s = np.concatenate([groups[i][1] for i in idx])
        try:
            boots.append(metric(y, s))
        except ValueError:
            n_degenerate += 1
    boots_arr = np.asarray(boots)
    return {
        "point": float(point),
        "lo": float(np.percentile(boots_arr, 100 * alpha / 2)),
        "hi": float(np.percentile(boots_arr, 100 * (1 - alpha / 2))),
        "n_responses": len(groups),
        "n_boot": n_boot,
        "n_degenerate_resamples": n_degenerate,
    }


def bootstrap_diff_pooled(
    groups_a: Sequence[tuple[np.ndarray, np.ndarray]],
    groups_b: Sequence[tuple[np.ndarray, np.ndarray]],
    metric: Callable[[np.ndarray, np.ndarray], float],
    n_boot: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Paired bootstrap CI for metric(A) - metric(B): groups are aligned by
    response and resampled with the SAME indices, so the difference CI
    accounts for the correlation between the two scores."""
    if len(groups_a) != len(groups_b):
        raise ValueError("paired bootstrap requires aligned response lists")
    rng = np.random.default_rng(seed)
    point = metric(
        np.concatenate([g[0] for g in groups_a]),
        np.concatenate([g[1] for g in groups_a]),
    ) - metric(
        np.concatenate([g[0] for g in groups_b]),
        np.concatenate([g[1] for g in groups_b]),
    )
    boots = []
    n_degenerate = 0
    for _ in range(n_boot):
        idx = rng.integers(0, len(groups_a), len(groups_a))
        ya = np.concatenate([groups_a[i][0] for i in idx])
        sa = np.concatenate([groups_a[i][1] for i in idx])
        yb = np.concatenate([groups_b[i][0] for i in idx])
        sb = np.concatenate([groups_b[i][1] for i in idx])
        try:
            boots.append(metric(ya, sa) - metric(yb, sb))
        except ValueError:
            n_degenerate += 1
    arr = np.asarray(boots)
    return {
        "point": float(point),
        "lo": float(np.percentile(arr, 100 * alpha / 2)),
        "hi": float(np.percentile(arr, 100 * (1 - alpha / 2))),
        "n_responses": len(groups_a),
        "n_boot": n_boot,
        "n_degenerate_resamples": n_degenerate,
    }


# ------------------------------------------------------------------ DeLong


def _midrank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x)
    z = x[order]
    n = len(x)
    t = np.zeros(n)
    i = 0
    while i < n:
        j = i
        while j < n and z[j] == z[i]:
            j += 1
        t[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n)
    out[order] = t
    return out


def _fast_delong(y_true: np.ndarray, preds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sun & Xu (2014) fast DeLong. preds shape (k, n). Returns (aucs, cov)."""
    pos = preds[:, y_true == 1]
    neg = preds[:, y_true == 0]
    m, n = pos.shape[1], neg.shape[1]
    if m < 2 or n < 2:
        raise ValueError("DeLong needs >= 2 examples per class")
    k = preds.shape[0]
    tx = np.empty((k, m))
    ty = np.empty((k, n))
    tz = np.empty((k, m + n))
    for r in range(k):
        tx[r] = _midrank(pos[r])
        ty[r] = _midrank(neg[r])
        tz[r] = _midrank(np.concatenate([pos[r], neg[r]]))
    aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    cov = sx / m + sy / n
    return aucs, np.atleast_2d(cov)


def delong_test(
    y_true: np.ndarray, scores_a: np.ndarray, scores_b: np.ndarray
) -> dict[str, float]:
    """Two-sided DeLong test for correlated AUROCs on the same data."""
    y_true = np.asarray(y_true).astype(int)
    if len(np.unique(y_true)) < 2:
        raise ValueError("DeLong undefined: labels are single-class")
    preds = np.vstack([np.asarray(scores_a, float), np.asarray(scores_b, float)])
    aucs, cov = _fast_delong(y_true, preds)
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    if var <= 0:
        return {"auc_a": float(aucs[0]), "auc_b": float(aucs[1]), "z": 0.0, "p": 1.0}
    z = (aucs[0] - aucs[1]) / np.sqrt(var)
    p = 2 * norm.sf(abs(z))  # survival function: no underflow to exactly 0
    return {"auc_a": float(aucs[0]), "auc_b": float(aucs[1]), "z": float(z), "p": float(p)}


# ------------------------------------------------------ multiple comparisons


def holm_bonferroni(pvals: Sequence[float]) -> list[float]:
    """Holm–Bonferroni adjusted p-values (step-down, monotone, capped at 1)."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * p[idx])
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj.tolist()
