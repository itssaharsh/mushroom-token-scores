"""Per-language summary of NLI rows (shared by scripts/03b_nli.py and scripts/03c_nli_fill.py).

A row is {"id", "lang", "char_scores", "resp_score", "n_sentences", "gold", "soft"}.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.eval.metrics import auprc, auroc, spearman_vs_ref_vector
from src.eval.stats import bootstrap_ci, bootstrap_ci_pooled


def summarize_rows(rows: list[dict[str, Any]], n_boot: int, seed: int) -> list[dict[str, Any]]:
    """Per-language char AUROC / AUPRC (pooled, response-bootstrap CI) and mean
    official rho (bootstrap CI). Languages whose pooled labels are single-class
    get None, never a default."""
    summary = []
    for lang in sorted({r["lang"] for r in rows}):
        sub = [r for r in rows if r["lang"] == lang]
        groups = [(r["gold"], r["char_scores"]) for r in sub]
        try:
            roc = bootstrap_ci_pooled(groups, auroc, n_boot, seed)
            ap_, prev = auprc(
                np.concatenate([g[0] for g in groups]),
                np.concatenate([g[1] for g in groups]),
            )
        except ValueError:
            roc, ap_, prev = None, None, None
        rhos = [spearman_vs_ref_vector(r["soft"], r["char_scores"]) for r in sub]
        rho = bootstrap_ci(rhos, n_boot, seed)
        summary.append(
            {
                "lang": lang, "n": len(sub),
                "n_single_sentence": int(sum(r["n_sentences"] == 1 for r in sub)),
                "auroc": roc["point"] if roc else None,
                "auroc_lo": roc["lo"] if roc else None,
                "auroc_hi": roc["hi"] if roc else None,
                "auroc_n_degenerate_resamples": roc["n_degenerate_resamples"] if roc else None,
                "auprc": ap_, "prevalence": prev,
                "rho_mean": rho["point"], "rho_lo": rho["lo"], "rho_hi": rho["hi"],
            }
        )
    return summary
