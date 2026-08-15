"""Tier-2 free signals computed on the shipped token scores (T4).

Pre-registered family (00-CHARTER.md §4, as amended 2026-08-15): mean/min,
k-worst-mean, windowed-min, length-, rank- and z-normalized variants, all on
the shipped chosen-token scalars. `geomean_prob` is omitted as a separate
signal: exp(mean log p) is a monotone transform of mean_logprob, so every
threshold-free metric is identical — recorded here, not silently dropped.
Entropy family: excluded per charter amendment (distributions not shipped).
"""

from __future__ import annotations

import numpy as np

from src.data.align import project_scores
from src.signals.base import ScoredRecord, ranks01, zscore

# ------------------------------------------------------------- char signals


def _project(rec: ScoredRecord, token_susp: np.ndarray) -> np.ndarray:
    return project_scores(token_susp, rec.alignment, len(rec.text))


def char_neg_raw(rec: ScoredRecord) -> np.ndarray:
    """Suspicion = -shipped score, raw scale (valid within one model only)."""
    return _project(rec, -rec.token_scores)


def char_neg_z(rec: ScoredRecord) -> np.ndarray:
    """Suspicion z-scored within the response (cross-model comparable)."""
    return _project(rec, zscore(-rec.token_scores))


def char_rank(rec: ScoredRecord) -> np.ndarray:
    """Fractional rank of suspicion within the response, in [0,1]."""
    return _project(rec, ranks01(-rec.token_scores))


def _winmin(w: int):
    def f(rec: ScoredRecord) -> np.ndarray:
        u = zscore(-rec.token_scores)
        # each token takes the MAX suspicion in a centered window of width w
        n = len(u)
        out = np.empty(n)
        half = w // 2
        for i in range(n):
            out[i] = u[max(0, i - half) : min(n, i + half + 1)].max()
        return _project(rec, out)

    f.__name__ = f"char_winmax{w}"
    return f


char_winmax3 = _winmin(3)
char_winmax5 = _winmin(5)
char_winmax10 = _winmin(10)

CHAR_SIGNALS = {
    "tok_neg_raw": char_neg_raw,
    "tok_neg_z": char_neg_z,
    "tok_rank": char_rank,
    "tok_winmax3": char_winmax3,
    "tok_winmax5": char_winmax5,
    "tok_winmax10": char_winmax10,
}

# --------------------------------------------------------- response signals


def resp_mean(rec: ScoredRecord) -> float:
    return float(np.mean(-rec.token_scores))


def resp_max(rec: ScoredRecord) -> float:
    """Highest suspicion = lowest shipped score ('min logprob' analogue)."""
    return float(np.max(-rec.token_scores))


def _kworst(k: int):
    def f(rec: ScoredRecord) -> float:
        u = np.sort(-rec.token_scores)[::-1]
        return float(u[: min(k, len(u))].mean())

    f.__name__ = f"resp_kworst{k}"
    return f


def resp_sum(rec: ScoredRecord) -> float:
    """Length-unnormalized aggregate (the 'sum logprob' analogue)."""
    return float(np.sum(-rec.token_scores))


RESP_SIGNALS = {
    "resp_mean": resp_mean,
    "resp_max": resp_max,
    "resp_kworst3": _kworst(3),
    "resp_kworst5": _kworst(5),
    "resp_sum": resp_sum,
}
