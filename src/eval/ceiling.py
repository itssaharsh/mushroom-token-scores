"""Inter-annotator agreement — the human ceiling (T2 / charter C5).

Per language:
- mean pairwise annotator-vs-annotator IoU (official IoU semantics)
- leave-one-annotator-out IoU vs the strict majority of the rest
  (this is the human score on the exact task metric — the fairest ceiling)
- Krippendorff's α on character-level binary labels (nominal data;
  units = (response, char) positions, coders = that response's annotators)

Aggregation denominators (04-GUARDRAILS §4): pair/annotator values are averaged
within a response first, then across responses; "mean over language" always
means mean over responses of that language. N is reported at every level.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.data.audit import is_empty, is_missing
from src.eval.metrics import iou_chars


def annotator_masks(annotations: Any, text_len: int) -> list[np.ndarray]:
    """Per-annotator binary char masks. `labels: None` means zero spans."""
    masks = []
    for a in list(annotations):
        labels = a["labels"] if a["labels"] is not None else []
        m = np.zeros(text_len, dtype=bool)
        for span in labels:
            s, e = int(span[0]), int(span[1])
            m[s:e] = True
        masks.append(m)
    return masks


def recover_n_annotators(
    soft_probs: list[float], n_nonempty: int, n_listed: int
) -> int | None:
    """Recover the true per-row annotator count from soft-label denominators.

    MEASURED data trap (2026-08-15): crowd-annotated languages (EN, ZH) pad
    each row's `annotations` with the language's whole annotator pool (95 / 53
    entries), most of them empty — so `len(annotations)` is NOT the number of
    annotators who saw the row. The official soft probs are k/n with n = true
    count, so the smallest n making every prob an integer multiple of 1/n
    (and >= the number of non-empty annotation sets) recovers it.
    """
    if not soft_probs:
        return None
    upper = max(n_listed, 60)
    for n in range(max(n_nonempty, 2), upper + 1):
        if all(abs(p * n - round(p * n)) < 1e-4 for p in soft_probs):
            return n
    return None


def effective_masks(
    annotations: Any, soft_labels: Any, text_len: int
) -> list[np.ndarray] | None:
    """Masks for the annotators who actually saw the row: the non-empty ones
    plus (n - m) genuinely-empty ones, with n recovered from soft labels.
    Returns None (caller logs + excludes) when n cannot be recovered."""
    all_masks = annotator_masks(annotations, text_len)
    nonempty = [m for m in all_masks if m.any()]
    probs = [float(d["prob"]) for d in list(soft_labels)] if soft_labels is not None else []
    n = recover_n_annotators(probs, len(nonempty), len(all_masks))
    if n is None:
        return None
    return nonempty + [
        np.zeros(text_len, dtype=bool) for _ in range(n - len(nonempty))
    ]


def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    union = (a | b).sum()
    if union == 0:
        return 1.0  # official semantics: both empty -> 1.0
    return float((a & b).sum() / union)


def pairwise_iou(masks: list[np.ndarray]) -> float | None:
    """Mean IoU over all annotator pairs of one response; None if < 2."""
    if len(masks) < 2:
        return None
    vals = [
        _mask_iou(masks[i], masks[j])
        for i in range(len(masks))
        for j in range(i + 1, len(masks))
    ]
    return float(np.mean(vals))


def loo_iou(masks: list[np.ndarray]) -> float | None:
    """Mean over annotators of IoU(annotator, strict majority of the rest).
    Strict majority mirrors the official binarization: char is gold iff
    MORE than half of the remaining annotators marked it. None if < 3
    (majority of one annotator is just that annotator — not a ceiling)."""
    if len(masks) < 3:
        return None
    vals = []
    stack = np.stack(masks)
    for i in range(len(masks)):
        rest = np.delete(stack, i, axis=0)
        majority = rest.mean(axis=0) > 0.5
        vals.append(_mask_iou(masks[i], majority))
    return float(np.mean(vals))


def krippendorff_alpha_binary(
    responses: list[list[np.ndarray]],
) -> float | None:
    """Krippendorff's α, nominal/binary, over char units of many responses.

    Coincidence-matrix formulation with units = (response, char); units with
    fewer than 2 coders are excluded (standard). Returns None if degenerate
    (no disagreement possible: all values identical or no valid units)."""
    o11 = o00 = o01 = 0.0  # o01 aggregates both off-diagonal cells
    for masks in responses:
        m = len(masks)
        if m < 2:
            continue
        n1 = np.stack(masks).sum(axis=0).astype(float)  # per char: coders saying 1
        n0 = m - n1
        o11 += float((n1 * (n1 - 1)).sum() / (m - 1))
        o00 += float((n0 * (n0 - 1)).sum() / (m - 1))
        o01 += float((2 * n1 * n0).sum() / (m - 1))
    n_total = o11 + o00 + o01
    if n_total == 0:
        return None
    n1_tot = o11 + o01 / 2
    n0_tot = o00 + o01 / 2
    d_e = 2 * n1_tot * n0_tot / (n_total * (n_total - 1))
    if d_e == 0:
        return None  # no variation at all
    d_o = o01 / n_total
    return float(1 - d_o / d_e)
