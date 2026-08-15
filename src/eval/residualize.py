"""Confound residualization (T4, C3, 03-PROTOCOL.md §4).

Regress a signal's per-char scores on confound features, pooled over the
responses of ONE language; the residual AUROC measures what the signal knows
beyond [word frequency, function-word status, position, token length].

`is-entity` is a pre-registered confound feature that is NOT included here:
multilingual NER for 14 languages needs stanza model downloads outside this
session's budget. Recorded as [PENDING] in the T4 report, not silently
dropped.
"""

from __future__ import annotations

import numpy as np


def residualize(
    signal_chars: list[np.ndarray], features: list[np.ndarray]
) -> list[np.ndarray]:
    """OLS residuals of pooled signal on pooled features (+intercept),
    returned re-split per response. features[i] has shape (n_chars_i, k)."""
    y = np.concatenate(signal_chars)
    x = np.vstack(features)
    x = np.column_stack([x, np.ones(len(x))])
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    resid = y - x @ beta
    out = []
    pos = 0
    for s in signal_chars:
        out.append(resid[pos : pos + len(s)])
        pos += len(s)
    return out
