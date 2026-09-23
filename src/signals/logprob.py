"""Tier-2 free signals computed on the shipped token scores (T4).

Pre-registered family (00-CHARTER.md §4, as amended 2026-08-15): mean/min,
k-worst-mean, windowed-min, length-, rank- and z-normalized variants, all on
the shipped chosen-token scalars. `geomean_prob` is omitted as a separate
signal: exp(mean log p) is a monotone transform of mean_logprob, so every
threshold-free metric is identical — recorded here, not silently dropped.
Entropy family: excluded per charter amendment (distributions not shipped).

Every statistic is computed over the GENERATED tokens only (`rec.gen_mask`:
tokens that own >= 1 character of the text). Special tokens (BOS/EOS/
<|im_end|>) own no character and would otherwise distort the per-response
mean/sd, occupy rank slots and leak into windows (review finding 2026-09-23).
"""

from __future__ import annotations

import numpy as np

from src.data.align import project_scores
from src.signals.base import ScoredRecord, ranks01, zscore

# ------------------------------------------------------------- char signals


def _susp(rec: ScoredRecord) -> np.ndarray:
    """Suspicion = -shipped score, on generated tokens only."""
    return -rec.token_scores[rec.gen_mask]


def _expand(rec: ScoredRecord, values: np.ndarray) -> np.ndarray:
    """Re-expand generated-token values to the full token axis; non-generated
    tokens get NaN. They own no character, so NaN never reaches a character
    (asserted in _project)."""
    out = np.full(len(rec.token_scores), np.nan)
    out[rec.gen_mask] = values
    return out


def _project(rec: ScoredRecord, token_susp_full: np.ndarray) -> np.ndarray:
    chars = project_scores(token_susp_full, rec.alignment, len(rec.text))
    if not np.isfinite(chars).all():
        raise ValueError("non-finite character score: a masked token owns text")
    return chars


def char_neg_raw(rec: ScoredRecord) -> np.ndarray:
    """Suspicion = -shipped score, raw scale (valid within one model only)."""
    return _project(rec, _expand(rec, _susp(rec)))


def char_neg_z(rec: ScoredRecord) -> np.ndarray:
    """Suspicion z-scored within the response (cross-model comparable)."""
    return _project(rec, _expand(rec, zscore(_susp(rec))))


def char_rank(rec: ScoredRecord) -> np.ndarray:
    """Fractional rank of suspicion within the response, in [0,1]."""
    return _project(rec, _expand(rec, ranks01(_susp(rec))))


def window_max(u: np.ndarray, w: int) -> np.ndarray:
    """Each position takes the MAX over a window of exactly `w` positions
    (clipped at the sequence edges): floor((w-1)/2) before, floor(w/2) after."""
    n = len(u)
    out = np.empty(n)
    before, after = (w - 1) // 2, w // 2
    for i in range(n):
        out[i] = u[max(0, i - before) : min(n, i + after + 1)].max()
    return out


def _winmax(w: int):
    def f(rec: ScoredRecord) -> np.ndarray:
        return _project(rec, _expand(rec, window_max(zscore(_susp(rec)), w)))

    f.__name__ = f"char_winmax{w}"
    return f


char_winmax3 = _winmax(3)
char_winmax5 = _winmax(5)
char_winmax10 = _winmax(10)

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
    return float(np.mean(_susp(rec)))


def resp_max(rec: ScoredRecord) -> float:
    """Highest suspicion = lowest shipped score ('min logprob' analogue)."""
    return float(np.max(_susp(rec)))


def _kworst(k: int):
    def f(rec: ScoredRecord) -> float:
        u = np.sort(_susp(rec))[::-1]
        return float(u[: min(k, len(u))].mean())

    f.__name__ = f"resp_kworst{k}"
    return f


def resp_sum(rec: ScoredRecord) -> float:
    """Length-unnormalized aggregate (the 'sum logprob' analogue)."""
    return float(np.sum(_susp(rec)))


RESP_SIGNALS = {
    "resp_mean": resp_mean,
    "resp_max": resp_max,
    "resp_kworst3": _kworst(3),
    "resp_kworst5": _kworst(5),
    "resp_sum": resp_sum,
}
