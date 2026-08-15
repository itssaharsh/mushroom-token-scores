"""Signal protocol (T4).

A ScoredRecord bundles everything signals need. Char signals return an array
of length len(text), higher = more likely hallucinated. Response signals
return one float per record, higher = more likely to contain a hallucination.

Token-score semantics (results/v0_data_audit_r2/): the shipped scalars are raw
unnormalized chosen-token logits for 35/38 models and logprobs for 2 — in both
cases HIGHER value = model was more confident, so suspicion = -value. Scales
differ across models, hence the normalized variants; cross-model pooling is
only valid on normalized scores (charter §8 amendment 2026-08-15).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.data.align import Alignment


@dataclass
class ScoredRecord:
    id: str
    lang: str  # uppercased
    model_id: str
    text: str
    token_scores: np.ndarray  # shipped scalars, trailing extra logit dropped
    alignment: Alignment
    hard_char_labels: np.ndarray | None  # binary, len(text); None if unlabeled
    soft_char_probs: np.ndarray | None  # empirical annotator probs, len(text)


def drop_trailing_extra(tokens_len: int, scores: np.ndarray) -> np.ndarray | None:
    """Apply the audited off-by-one rule: len(scores) == len(tokens) + 1 means
    a trailing EOS-step scalar -> drop it. Any other mismatch -> None (caller
    flags the row; never silently truncate)."""
    if len(scores) == tokens_len:
        return scores
    if len(scores) == tokens_len + 1:
        return scores[:-1]
    return None


def zscore(x: np.ndarray) -> np.ndarray:
    sd = x.std()
    if sd == 0:
        return np.zeros_like(x)
    return (x - x.mean()) / sd


def ranks01(x: np.ndarray) -> np.ndarray:
    """Fractional ranks in [0, 1] (average ranks for ties)."""
    from scipy.stats import rankdata

    if len(x) == 1:
        return np.array([0.5])
    return (rankdata(x) - 1) / (len(x) - 1)
