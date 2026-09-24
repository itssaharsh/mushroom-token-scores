"""Regression tests for the 2026-09-23 fresh-context review findings.

Each test pins a CONFIRMED bug; if one fails again, a reported number changes.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from src.baselines.judge import _WIKI_URL_RE, locate_quotes, locate_quotes_with_conf
from src.baselines.nli import _char_ngrams, chunk_reference, rank_chunks, sentence_spans
from src.data.align import _BYTE_DECODER, _decode_with_owners, align_record, project_scores
from src.data.audit import logits_verdict
from src.eval.cascade import mean_response_auroc, oracle_router, rank_normalize
from src.eval.ceiling import annotator_masks, reconstruct_masks
from src.eval.metrics import ece, risk_coverage, span_prf
from src.eval.stats import delong_test
from src.signals.base import ScoredRecord, gen_mask_from_alignment
from src.signals.confounds import _word_spans, random_scores
from src.signals.logprob import char_neg_z, resp_max, window_max

_BYTE_ENCODER = {v: k for k, v in _BYTE_DECODER.items()}


def _bb(b: bytes) -> str:
    return "".join(_BYTE_ENCODER[x] for x in b)


def _record(tokens, text, scores) -> ScoredRecord:
    a = align_record(tokens, text)
    assert a.ok
    return ScoredRecord(
        id="t", lang="EN", model_id="m", text=text, token_scores=np.asarray(scores, float),
        alignment=a, gen_mask=gen_mask_from_alignment(a, len(tokens)),
        hard_char_labels=None, soft_char_probs=None,
    )


# ---------------------------------------------------------------- signals


def test_word_spans_keep_devanagari_combining_marks():
    assert [w for _, _, w in _word_spans("हिन्दी में", "HI")] == ["हिन्दी", "में"]


def test_word_spans_keep_persian_zwnj_and_arabic_harakat():
    w = "می‌روم"
    assert [x for _, _, x in _word_spans(w, "FA")] == [w]
    spans = _word_spans("مَرْحَبًا بكم", "AR")
    assert len(spans) == 2 and spans[0][2] == "مَرْحَبًا"


def test_special_tokens_excluded_from_response_statistics():
    rec = _record(["<s>", "▁Hello", "▁world", "</s>"], "Hello world", [1000.0, 10.0, 20.0, 500.0])
    assert rec.gen_mask.tolist() == [False, True, True, False]
    z = char_neg_z(rec)
    assert z[0] == pytest.approx(1.0) and z[-1] == pytest.approx(-1.0)
    assert resp_max(rec) == pytest.approx(-10.0)  # never the BOS/EOS logit


def test_window_max_width_is_exact():
    u = np.zeros(40)
    u[20] = 1.0
    for w in (3, 5, 10):
        assert int((window_max(u, w) == 1.0).sum()) == w


def test_random_baseline_is_seed_deterministic():
    rec = _record(["▁a", "▁b"], "a b", [1.0, 2.0])
    r1, r2, r3 = random_scores(rec, 0), random_scores(rec, 0), random_scores(rec, 1)
    assert np.array_equal(r1, r2) and not np.array_equal(r1, r3)


# ---------------------------------------------------------------- metrics / stats


def test_risk_coverage_order_invariant_under_ties():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    s = np.repeat(rng.uniform(size=30), 10)
    base = risk_coverage(y, s)
    for _ in range(5):
        p = rng.permutation(300)
        out = risk_coverage(y[p], s[p])
        assert out["aurc"] == pytest.approx(base["aurc"])
        assert out["risk_at_80cov"] == pytest.approx(base["risk_at_80cov"])


def test_ece_rejects_nan():
    with pytest.raises(ValueError):
        ece(np.array([1, 0, 1]), np.array([0.9, np.nan, 0.8]))


def test_delong_no_underflow_and_min_class_size():
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1], 200)
    good = y + rng.normal(0, 0.05, 400)
    bad = rng.uniform(size=400)
    assert delong_test(y, good, bad)["p"] > 0.0
    with pytest.raises(ValueError):
        delong_test(np.array([0, 0, 0, 1]), np.arange(4.0), np.arange(4.0)[::-1])


def test_span_prf_uses_maximum_matching():
    assert span_prf([(0, 10), (8, 12)], [(0, 10), (0, 5)], 0.1)["f1"] == pytest.approx(1.0)


# ---------------------------------------------------------------- alignment


def test_alignment_survives_invalid_utf8():
    tokens = [_bb(b"\xe4\xbd"), _bb(b" hel"), _bb(b"lo")]
    text = "� hello"
    a = align_record(tokens, text)
    out = project_scores(np.array([10.0, 20.0, 30.0]), a, len(text))
    assert out.tolist() == [10.0, 20.0, 20.0, 20.0, 20.0, 30.0, 30.0]


def test_utf8_owner_decoder_matches_python_replace():
    rng = np.random.default_rng(1)
    for _ in range(4000):
        data = bytes(rng.integers(0, 256, int(rng.integers(1, 12))).tolist())
        s, owners = _decode_with_owners(data, list(range(len(data))))
        assert s == data.decode("utf-8", "replace")
        assert len(owners) == len(s)


def test_stringified_token_list_unwrapped_wins_tie():
    tokens = ["['L',", "\"'\",", "'a',", "'Ġcasa',", "'Ċ']"]
    a = align_record(tokens, "L'a casa")
    assert a.ok and a.char_token_map[:3] == [[0], [1], [2]]


def test_empty_text_is_flagged():
    assert align_record(["<|im_end|>"], "").ok is False


# ---------------------------------------------------------------- ceiling


def _ann(items):
    return [{"annotator_id": i, "labels": s} for i, s in items]


def test_reconstruct_es_validation_subset_case():
    text = "x" * 30
    ann = _ann([("a", [[0, 10]]), ("b", [[0, 10]]), ("c", [[5, 10]]),
                ("d", [[20, 30]]), ("e", [[20, 30]]), ("f", [[15, 30]])])
    soft = [{"start": 0, "end": 5, "prob": 2 / 3}, {"start": 5, "end": 10, "prob": 1.0}]
    masks, mismatch, mode = reconstruct_masks(ann, soft, len(text), text)
    assert mode == "subset" and len(masks) == 3 and mismatch == pytest.approx(0.0)
    agg = np.stack(masks).sum(0) / 3
    assert agg[0] == pytest.approx(2 / 3) and agg[7] == pytest.approx(1.0) and agg[25] == 0


def test_reconstruct_padded_listed_case():
    text = "y" * 20
    ann = _ann([("a", [[0, 10]]), ("b", [[0, 5]])] + [(f"pad{i}", []) for i in range(10)])
    soft = [{"start": 0, "end": 5, "prob": 0.5}, {"start": 5, "end": 10, "prob": 0.25}]
    masks, mismatch, mode = reconstruct_masks(ann, soft, len(text), text)
    assert mode == "listed" and len(masks) == 4 and mismatch == pytest.approx(0.0)


def test_annotator_masks_trim_whitespace_and_punctuation():
    text = "ab cd."
    (m,) = annotator_masks([{"annotator_id": "a", "labels": [[2, 6]]}], len(text), text)
    assert m.tolist() == [False, False, False, True, True, False]


def test_reconstruct_keeps_listed_annotators_on_boundary_mismatch():
    # third annotator differs by one trailing char: a boundary artefact, not a subset
    text = "x" * 20
    ann = _ann([("a", [[0, 10]]), ("b", [[0, 10]]), ("c", [[0, 11]])])
    soft = [{"start": 0, "end": 10, "prob": 1.0}]
    masks, mismatch, mode = reconstruct_masks(ann, soft, len(text), text)
    assert mode == "listed" and len(masks) == 3 and mismatch == pytest.approx(0.05)


def test_reconstruct_trims_punctuation_before_deciding():
    text = "abc def."
    ann = _ann([("a", [[4, 7]]), ("b", [[4, 7]]), ("c", [[4, 8]])])
    soft = [{"start": 4, "end": 7, "prob": 1.0}]
    masks, mismatch, mode = reconstruct_masks(ann, soft, len(text), text)
    assert mode == "listed" and len(masks) == 3 and mismatch == pytest.approx(0.0)


# ---------------------------------------------------------------- cascade


def test_oracle_router_never_escalates_negative_gain():
    gain = np.array([0.5, -0.2, 0.1, -0.9, 0.0, 0.3])
    assert oracle_router(gain, 1.0).tolist() == [True, False, True, False, False, True]


def test_rank_normalize_and_response_auroc():
    (r,) = rank_normalize([np.array([-1.0, 1.0, 3.0])], np.array([0.0, 1.0, 2.0, 3.0]))
    assert r.tolist() == [0.0, 0.5, 1.0]
    out = mean_response_auroc(
        [np.array([0, 1]), np.array([1, 1])], [np.array([0.1, 0.9]), np.array([0.5, 0.5])]
    )
    assert out == {"mean": 1.0, "n": 1}


def test_cascade_script_end_to_end(tmp_path, monkeypatch):
    import src.common as common

    monkeypatch.setattr(common, "RESULTS_DIR", tmp_path / "results")
    rng = np.random.default_rng(0)
    n = 40
    ids = [f"r{i}" for i in range(n)]
    gold, sig, jud, uni, y, rmax = [], [], [], [], [], []
    for i in range(n):
        g = (rng.uniform(size=30) < 0.4).astype(int)
        if i % 5 == 0:
            g[:] = 0
        gold.append(g)
        sig.append((g + rng.normal(0, 2.0, 30)).tolist())
        jud.append(g.astype(float).tolist())
        uni.append(rng.uniform(size=30).tolist())
        y.append(int(g.any()))
        rmax.append(float(rng.normal()))
    sig_dir = tmp_path / "sig"
    sig_dir.mkdir()
    pd.DataFrame({"id": ids, "lang": "EN", "model_id": "m", "tok_neg_z": sig,
                  "unigram_freq": uni}).to_parquet(sig_dir / "predictions_char.parquet")
    pd.DataFrame({"id": ids, "y": y, "resp_max_z": rmax}).to_parquet(
        sig_dir / "predictions_resp.parquet"
    )
    jdir = tmp_path / "judge"
    jdir.mkdir()
    (jdir / "predictions.json").write_text(json.dumps(
        [{"id": i, "variant": "direct", "gold": g.tolist(), "char_scores": j}
         for i, g, j in zip(ids, gold, jud, strict=True)]
    ))
    spec = importlib.util.spec_from_file_location(
        "cascade_script", Path(__file__).resolve().parent.parent / "scripts" / "04_cascade.py"
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    base = ["04_cascade.py", "--signals-run", str(sig_dir), "--judge-run", str(jdir)]
    monkeypatch.setattr(sys, "argv", base + ["--n-boot", "50", "--run-name", "t6_test"])
    assert mod.main() == 0
    run = tmp_path / "results" / "t6_test"
    curve = pd.read_csv(run / "cascade_curve.csv")
    m = json.loads((run / "metrics.json").read_text())
    assert (run / "rank_fit.npz").exists() and m["band"]["selected_on"] == "t6_test"
    full = curve[(curve.router == "confidence") & (curve.budget_target == 1.0)].iloc[0]
    assert full.char_auroc_pooled_rank == pytest.approx(m["ceiling_judge"]["pooled_rank_auroc"])
    assert m["floor_signal"]["pooled_rank_auroc"] <= m["ceiling_judge"]["pooled_rank_auroc"]
    oracle = curve[curve.router == "oracle"]
    assert (oracle.budget_realized <= oracle.budget_target + 1e-9).all()
    # frozen band re-applied on the same data reproduces the confidence masks
    monkeypatch.setattr(sys, "argv", base + ["--n-boot", "10", "--run-name", "t6_apply",
                                             "--band-from", str(run)])
    assert mod.main() == 0
    curve2 = pd.read_csv(tmp_path / "results" / "t6_apply" / "cascade_curve.csv")
    a = curve[curve.router == "confidence"].budget_realized.to_numpy()
    b = curve2[curve2.router == "confidence"].budget_realized.to_numpy()
    assert np.allclose(a, b)


# ---------------------------------------------------------------- NLI


def test_sentence_spans_partition_and_terminators():
    text = "It is 3.5 cm long. Really! यह वाक्य है। 这是句子。Done"
    spans = sentence_spans(text)
    assert "".join(text[s:e] for s, e in spans) == text
    assert [text[s:e].strip() for s, e in spans] == [
        "It is 3.5 cm long.", "Really!", "यह वाक्य है।", "这是句子。", "Done",
    ]


def test_rank_chunks_prefers_matching_chunk():
    chunks = [
        "The Eiffel Tower was completed in 1889 in Paris.",
        "Bananas are yellow fruit grown in the tropics.",
        "Mount Everest is the highest mountain on Earth.",
    ]
    grams = [_char_ngrams(c) for c in chunks]
    assert rank_chunks("Everest is the highest mountain", grams, 1) == [2]
    assert len(rank_chunks("anything", grams, 10)) == 3


def test_chunk_reference_overlap_and_truncation_flag():
    chunks, trunc = chunk_reference("a" * 1500, max_chars=600)
    assert len(chunks) == 5 and not trunc and chunks[0][300:] == chunks[1][:300]


# ---------------------------------------------------------------- judge


def test_wiki_url_regex_accepts_zh_variants():
    for url in ["https://zh.wikipedia.org/zh-cn/病例對照研究",
                "https://en.wikipedia.org/wiki/Nora_Fatehi",
                "https://fr.m.wikipedia.org/wiki/X"]:
        assert _WIKI_URL_RE.match(url), url
    assert not _WIKI_URL_RE.match("https://example.com/wiki/X")


def test_locate_quotes_confidences_stay_aligned_and_empty_fails():
    spans, confs, fails = locate_quotes_with_conf(
        ["NOT THERE", "Beta in 2005", ""], ["low", "high", "medium"], "Alpha in 1999. Beta in 2005."
    )
    assert spans == [(15, 27)] and confs == ["high"] and fails == 2


def test_locate_quotes_whitespace_collapsed_fallback():
    spans, fails = locate_quotes(["Beta  in 2005"], "Alpha in 1999. Beta in 2005.")
    assert fails == 0 and spans == [(15, 27)]


# ---------------------------------------------------------------- audit


def test_logits_verdict_rejects_implausible_logprob_median():
    assert "LOG-PROB" in logits_verdict(np.array([-0.1, -2.0, 0.0, -1.5]))
    assert "implausible" in logits_verdict(np.array([-8.0, -9.0, -7.5, -10.0]))


def test_nli_summarize_rows_shape_and_degenerate_language():
    from src.baselines.nli_eval import summarize_rows

    rng = np.random.default_rng(0)
    rows = []
    for i in range(6):
        g = (rng.uniform(size=20) < 0.4).astype(int)
        rows.append({"id": f"a{i}", "lang": "AA", "char_scores": g + rng.normal(0, 0.5, 20),
                     "resp_score": 0.5, "n_sentences": 1 + i % 2, "gold": g,
                     "soft": g.astype(float)})
    rows.append({"id": "b0", "lang": "BB", "char_scores": rng.uniform(size=10), "resp_score": 0.1,
                 "n_sentences": 1, "gold": np.zeros(10, dtype=int), "soft": np.zeros(10)})
    out = {s["lang"]: s for s in summarize_rows(rows, n_boot=20, seed=0)}
    assert out["AA"]["n"] == 6 and 0.5 < out["AA"]["auroc"] <= 1.0 and out["AA"]["n_single_sentence"] == 3
    assert out["BB"]["auroc"] is None and out["BB"]["prevalence"] is None  # single-class: None, never 0
