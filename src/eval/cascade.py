"""Confidence-triggered cascade router (T6 / charter C2).

    score = free_signal(response)              # 0 extra calls
    if response is among the budget-b most uncertain:
        use judge's prediction                 # 1 extra call
    else:
        use the free signal's prediction

The band is chosen on VALIDATION to hit a target escalation rate; the realized
rate is always reported alongside (03-PROTOCOL.md §6). The random-router
ablation is the falsifier for the whole contribution: if confidence routing
does not beat random routing at equal budget, C2 collapses.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np


def uncertainty_from_threshold(scores: np.ndarray, threshold: float) -> np.ndarray:
    """Uncertainty = closeness of the response score to the decision
    threshold. Most uncertain = smallest |score - threshold|."""
    return -np.abs(np.asarray(scores, dtype=float) - threshold)


def select_escalation(
    uncertainty: np.ndarray, budget: float, rng: np.random.Generator | None = None
) -> np.ndarray:
    """Boolean mask of responses to escalate: the ceil(budget*N) most
    uncertain (ties broken randomly with `rng` for determinism-by-seed).
    budget=0 -> none; budget=1 -> all."""
    n = len(uncertainty)
    k = int(np.ceil(budget * n))
    if k <= 0:
        return np.zeros(n, dtype=bool)
    if k >= n:
        return np.ones(n, dtype=bool)
    u = np.asarray(uncertainty, dtype=float)
    if rng is not None:
        jitter = rng.uniform(0, 1e-9, n)
        u = u + jitter
    order = np.argsort(-u)  # most uncertain first
    mask = np.zeros(n, dtype=bool)
    mask[order[:k]] = True
    return mask


def random_router(
    n: int, budget: float, rng: np.random.Generator
) -> np.ndarray:
    """Ablation: escalate a uniformly random subset at the same budget."""
    return select_escalation(rng.uniform(size=n), budget)


def oracle_router(
    per_response_gain: np.ndarray, budget: float
) -> np.ndarray:
    """Ceiling: escalate exactly the responses where the judge helps most.
    `per_response_gain` = judge_quality_i - signal_quality_i (any per-response
    quality, e.g. IoU or |rho|). Only responses the judge actually improves
    (gain > 0) are escalated, so the realized rate may be below the budget
    (reported); filling the budget with negative-gain responses made the
    "ceiling" fall below the floor (review finding 2026-09-23)."""
    g = np.asarray(per_response_gain, dtype=float)
    return select_escalation(g, budget) & (g > 0)


def rank_normalize(arrs: Sequence[np.ndarray], sorted_ref: np.ndarray) -> list[np.ndarray]:
    """Map scores to percentile ranks in (0, 1] against a FROZEN sorted
    reference (fitted on validation, stored with the run). Judge scores live
    on {0, .4, .7, 1} and signal z-scores on roughly [-7, 8]; pooling them on
    one axis without a common scale measures the scale choice, not routing."""
    ref = np.asarray(sorted_ref, dtype=float)
    if len(ref) == 0:
        raise ValueError("empty rank reference")
    return [np.searchsorted(ref, np.asarray(a, dtype=float), side="right") / len(ref) for a in arrs]


def mean_response_auroc(
    gold: Sequence[np.ndarray], scores: Sequence[np.ndarray]
) -> dict[str, float]:
    """Scale-free cascade quality: mean of per-response AUROC over responses
    whose gold has both classes (count reported)."""
    from src.eval.metrics import auroc

    vals = []
    for g, s in zip(gold, scores, strict=True):
        g = np.asarray(g)
        if len(np.unique(g)) < 2:
            continue
        vals.append(auroc(g, s))
    return {"mean": float(np.mean(vals)) if vals else float("nan"), "n": len(vals)}


def cascade_char_scores(
    signal_chars: Sequence[np.ndarray],
    judge_chars: Sequence[np.ndarray],
    escalate: np.ndarray,
) -> list[np.ndarray]:
    """Final per-char scores: judge's where escalated, signal's elsewhere."""
    if not (len(signal_chars) == len(judge_chars) == len(escalate)):
        raise ValueError("cascade inputs must align by response")
    return [
        judge_chars[i] if escalate[i] else signal_chars[i]
        for i in range(len(escalate))
    ]


def realized_rate(escalate: np.ndarray) -> float:
    return float(np.mean(escalate))


def sweep_budgets(
    budgets: Sequence[float],
    uncertainty: np.ndarray,
    signal_chars: Sequence[np.ndarray],
    judge_chars: Sequence[np.ndarray],
    quality_fn: Callable[[Sequence[np.ndarray]], float],
    seed: int = 0,
) -> list[dict[str, float]]:
    """Quality as a function of measured budget for the confidence router.
    `quality_fn` maps the final per-response char-score list to one number
    (e.g. pooled AUROC against gold, computed by the caller's closure)."""
    rng = np.random.default_rng(seed)
    out = []
    for b in budgets:
        mask = select_escalation(uncertainty, b, rng)
        final = cascade_char_scores(signal_chars, judge_chars, mask)
        out.append(
            {
                "budget_target": float(b),
                "budget_realized": realized_rate(mask),
                "quality": float(quality_fn(final)),
            }
        )
    return out
