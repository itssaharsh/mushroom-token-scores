"""T3 parity: our IoU and Spearman ρ vs the official Mu-SHROOM scorer,
on >= 100 real validation rows with three prediction variants each.
Must match to 1e-6 (04-IMPLEMENTATION.md).
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from src.data.load import parquet_path
from src.eval.metrics import iou_chars, recompute_hard_labels, spearman_soft

ROOT = Path(__file__).resolve().parent.parent

pytestmark = pytest.mark.skipif(
    not parquet_path("validation").exists(), reason="dataset not downloaded"
)


def _load_official():
    spec = importlib.util.spec_from_file_location(
        "official_scorer", ROOT / "vendor" / "mushroom_participant_kit" / "scorer.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def cases():
    from src.data.load import load_df

    df = load_df("validation")
    rng = np.random.default_rng(0)
    out = []
    for _, r in df.head(120).iterrows():
        text_len = len(r["model_output_text"])
        ref_hard = [[int(a), int(b)] for a, b in (list(x) for x in r["hard_labels"])]
        ref_soft = [
            {"start": int(d["start"]), "end": int(d["end"]), "prob": float(d["prob"])}
            for d in r["soft_labels"]
        ]
        ref = {"id": r["id"], "hard_labels": ref_hard, "soft_labels": ref_soft,
               "text_len": text_len}
        preds = []
        # variant 1: first annotator's spans as the prediction
        ann = list(r["annotations"])
        if ann:
            # annotator "labels" can be None = zero spans marked (real data quirk)
            labels = ann[0]["labels"] if ann[0]["labels"] is not None else []
            spans = [[int(a), int(b)] for a, b in (list(x) for x in labels)]
            preds.append({"hard_labels": spans,
                          "soft_labels": [{"start": s, "end": e, "prob": 1.0} for s, e in spans]})
        # variant 2: empty prediction
        preds.append({"hard_labels": [], "soft_labels": []})
        # variant 3: random spans
        if text_len >= 4:
            s = int(rng.integers(0, text_len - 2))
            e = int(rng.integers(s + 1, text_len))
            p = float(rng.uniform(0.1, 1.0))
            preds.append({"hard_labels": [[s, e]] if p > 0.5 else [],
                          "soft_labels": [{"start": s, "end": e, "prob": p}]})
        for pred in preds:
            out.append((ref, {"id": r["id"], **pred}))
    assert len(out) >= 100
    return out


def test_iou_parity(cases):
    official = _load_official()
    for ref, pred in cases:
        ours = iou_chars(
            [tuple(s) for s in ref["hard_labels"]],
            [tuple(s) for s in pred["hard_labels"]],
        )
        theirs = official.score_iou(ref, pred)
        assert abs(ours - theirs) < 1e-6, (ref["id"], ours, theirs)


def test_spearman_parity(cases):
    official = _load_official()
    for ref, pred in cases:
        ours = spearman_soft(ref["soft_labels"], pred["soft_labels"], ref["text_len"])
        theirs = official.score_cor(ref, pred)
        assert abs(ours - theirs) < 1e-6, (ref["id"], ours, theirs)


def test_recompute_hard_labels_parity(cases):
    official = _load_official()
    for ref, _pred in cases:
        assert recompute_hard_labels(ref["soft_labels"]) == official.recompute_hard_labels(
            ref["soft_labels"]
        )
