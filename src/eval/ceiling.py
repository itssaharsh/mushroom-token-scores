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

import itertools
import unicodedata
from typing import Any

import numpy as np

from src.eval.metrics import soft_vector


def annotator_masks(
    annotations: Any, text_len: int, text: str | None = None
) -> list[np.ndarray]:
    """Per-annotator binary char masks. `labels: None` means zero spans.

    If `text` is given, leading/trailing whitespace AND punctuation/symbols
    are trimmed from every raw span. MEASURED on validation (2026-09-23, all
    non-ES languages): mean per-char mismatch between the k/n aggregate of the
    listed annotators and the official soft labels is 0.012-0.048 with no
    trimming, 0.007-0.042 with whitespace-only trimming, and 0.002-0.029 with
    whitespace+punctuation trimming (better in every language), so the
    official labels were evidently built from spans trimmed this way. Spans
    past the end of the text are clipped (one such span: val-en-34)."""
    masks = []
    for a in list(annotations):
        labels = a["labels"] if a["labels"] is not None else []
        m = np.zeros(text_len, dtype=bool)
        for span in labels:
            s, e = int(span[0]), min(int(span[1]), text_len)
            if text is not None:
                while s < e and _boundary_junk(text[s]):
                    s += 1
                while e > s and _boundary_junk(text[e - 1]):
                    e -= 1
            m[s:e] = True
        masks.append(m)
    return masks


def _boundary_junk(ch: str) -> bool:
    return ch.isspace() or unicodedata.category(ch)[0] in ("P", "S")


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


def _mismatch(masks: list[np.ndarray], n: int, soft_vec: np.ndarray) -> float:
    """Fraction of characters where the k/n aggregate of `masks` differs from
    the official per-character probability vector."""
    if len(soft_vec) == 0:
        return 0.0
    agg = np.stack(masks).sum(axis=0) / n if masks else np.zeros_like(soft_vec)
    return float((np.abs(agg - soft_vec) > 1e-6).mean())


MAX_SUBSET_SEARCH = 12  # non-empty annotators beyond which only the listed set is tried
SUBSET_MIN_GAIN = 0.10  # a subset must beat the listed set by >= 10 points of char mismatch


def reconstruct_masks(
    annotations: Any, soft_labels: Any, text_len: int, text: str | None = None
) -> tuple[list[np.ndarray], float, str] | None:
    """Recover the annotator set that actually produced the official labels.

    MEASURED traps: (2026-08-15) crowd-annotated languages pad `annotations`
    with the whole annotator pool (EN 95, ZH 53 entries/row); (2026-09-23) ES
    *validation* lists 6 annotators per row while the official labels were
    aggregated from a 3-annotator subset (probs are multiples of 1/3 on 41/48
    rows; using all 6 inflated the ES ceiling by ~0.15 IoU). Test ES uses all
    6. So the count n comes from the soft-label denominators AND the annotator
    set is checked by reconstruction: the listed non-empty annotators (padded
    with n - m empty ones) are kept unless some subset reproduces the official
    per-character vector better by at least SUBSET_MIN_GAIN — residual
    boundary-level mismatch of a few percent (see annotator_masks) must never
    drop an annotator, whereas the ES subset case improves by ~30 points.

    Returns (masks, char_mismatch_fraction, mode) with mode "listed" or
    "subset"; None when no consistent n exists (empty soft labels: caller
    logs + excludes)."""
    all_masks = annotator_masks(annotations, text_len, text)
    nonempty = [m for m in all_masks if m.any()]
    probs = [float(d["prob"]) for d in list(soft_labels)] if soft_labels is not None else []
    if not probs:
        return None
    soft_vec = soft_vector(list(soft_labels), text_len)
    upper = max(len(all_masks), 60)
    cands = [
        n for n in range(1, upper + 1)
        if all(abs(p * n - round(p * n)) < 1e-4 for p in probs)
    ]
    if not cands:
        return None
    best_listed: tuple[float, int, list[np.ndarray]] | None = None
    for n in cands:
        if n >= max(len(nonempty), 2):
            mm = _mismatch(nonempty, n, soft_vec)
            if best_listed is None or mm < best_listed[0]:
                pad = [np.zeros(text_len, dtype=bool) for _ in range(n - len(nonempty))]
                best_listed = (mm, n, nonempty + pad)
    best_subset: tuple[float, int, list[np.ndarray]] | None = None
    if len(nonempty) <= MAX_SUBSET_SEARCH:
        for n in cands:
            for size in range(1, min(n, len(nonempty)) + 1):
                if size == len(nonempty):
                    continue  # that is the listed candidate
                for subset in itertools.combinations(range(len(nonempty)), size):
                    sub = [nonempty[i] for i in subset]
                    mm = _mismatch(sub, n, soft_vec)
                    if best_subset is None or (mm, -size) < (best_subset[0], -best_subset[1]):
                        pad = [np.zeros(text_len, dtype=bool) for _ in range(n - size)]
                        best_subset = (mm, size, sub + pad)
    if best_listed is not None and (
        best_subset is None or best_listed[0] - best_subset[0] < SUBSET_MIN_GAIN
    ):
        return best_listed[2], best_listed[0], "listed"
    if best_subset is None:
        return None
    return best_subset[2], best_subset[0], "subset"


def effective_masks(
    annotations: Any, soft_labels: Any, text_len: int, text: str | None = None
) -> list[np.ndarray] | None:
    """Masks for the annotators who actually produced the row's labels (see
    reconstruct_masks). None when n cannot be recovered."""
    rec = reconstruct_masks(annotations, soft_labels, text_len, text)
    return None if rec is None else rec[0]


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
