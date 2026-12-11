"""T4 — free signals + confound baselines, VALIDATION ONLY.

Usage: python scripts/02_signals.py --seed 0

Per signal x language: char-level AUROC (95% response-bootstrap CI), AUPRC
with prevalence, mean official Spearman rho; for Tier-2 signals additionally
Delta-AUROC over unigram_freq (paired bootstrap) and residualized AUROC
(confounds: word frequency, content-word, position, token length; is-entity
is [PENDING] — see src/eval/residualize.py docstring).

Response level: aggregates z-normalized within (lang, model_id), AUROC vs
"response contains any hard span".
"""

from __future__ import annotations

import argparse
import functools
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.common import RunContext
from src.data.align import align_record
from src.data.audit import is_empty, is_missing
from src.data.load import download, load_df
from src.eval.metrics import (
    auprc,
    auroc,
    char_labels_from_spans,
    soft_vector,
    spearman_vs_ref_vector,
)
from src.eval.residualize import residualize
from src.eval.stats import bootstrap_ci, bootstrap_ci_pooled, bootstrap_diff_pooled
from src.signals.base import ScoredRecord, drop_trailing_extra, gen_mask_from_alignment
from src.signals.confounds import (
    CONFOUND_SIGNALS,
    WORDFREQ_LANGS,
    is_content_word,
    position,
    random_scores,
    token_length_chars,
    unigram_freq,
)
from src.signals.logprob import CHAR_SIGNALS, RESP_SIGNALS

TIER2 = list(CHAR_SIGNALS)


def build_records(df: pd.DataFrame, ctx: RunContext) -> list[ScoredRecord]:
    recs, n_flag_align, n_flag_len = [], 0, 0
    for _, r in df.iterrows():
        toks = r["model_output_tokens"]
        scores_raw = r["model_output_logits"]
        if any(is_missing(x) or is_empty(x) for x in (toks, scores_raw)):
            n_flag_len += 1
            continue
        toks = [str(t) for t in toks]
        scores = drop_trailing_extra(len(toks), np.asarray(scores_raw, dtype=float))
        if scores is None:
            n_flag_len += 1
            continue
        a = align_record(toks, r["model_output_text"])
        if not a.ok:
            n_flag_align += 1
            continue
        gen_mask = gen_mask_from_alignment(a, len(toks))
        if gen_mask.sum() == 0:
            n_flag_align += 1
            continue
        text = r["model_output_text"]
        hard = [tuple(int(x) for x in span) for span in r["hard_labels"]]
        soft = [
            {"start": int(d["start"]), "end": int(d["end"]), "prob": float(d["prob"])}
            for d in r["soft_labels"]
        ]
        recs.append(
            ScoredRecord(
                id=str(r["id"]),
                lang=str(r["lang"]).upper(),
                model_id=str(r["model_id"]),
                text=text,
                token_scores=scores,
                alignment=a,
                gen_mask=gen_mask,
                hard_char_labels=char_labels_from_spans(hard, len(text)),
                soft_char_probs=soft_vector(soft, len(text)),
            )
        )
    ctx.log(
        f"records: {len(recs)} usable; flagged: {n_flag_align} alignment, "
        f"{n_flag_len} token/score-length or missing (excluded, counted)"
    )
    return recs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--run-name", default="t4_signals_val")
    ap.add_argument("--split", default="validation", choices=["validation", "test"])
    args = ap.parse_args()
    pre = "val" if args.split == "validation" else "test"

    ctx = RunContext(args.run_name, vars(args), seed=args.seed)
    ctx.add_input(download(args.split, config="all"))
    df = load_df(args.split, config="all")
    recs = build_records(df, ctx)

    # ---------------- char scores for every signal ----------------
    all_signals: dict[str, dict[str, np.ndarray]] = {}  # name -> id -> chars
    skipped_conf: dict[str, int] = {}
    signal_fns: dict[str, Any] = {**CHAR_SIGNALS, **CONFOUND_SIGNALS}
    signal_fns["random"] = functools.partial(random_scores, seed=args.seed)
    for name, fn in signal_fns.items():
        per = {}
        for rec in recs:
            try:
                per[rec.id] = np.asarray(fn(rec), dtype=float)
            except ValueError:
                if name in TIER2:
                    raise  # a Tier-2 failure is a bug, never a silent skip
                skipped_conf[name] = skipped_conf.get(name, 0) + 1  # e.g. unigram_freq for EU
        all_signals[name] = per
        ctx.log(f"char signal {name}: scored {len(per)}/{len(recs)}")

    langs = sorted({r.lang for r in recs})
    char_rows = []
    for lang in langs:
        lrecs = [r for r in recs if r.lang == lang]
        for name, per in all_signals.items():
            sub = [r for r in lrecs if r.id in per]
            if len(sub) < 10:
                continue
            if name == "tok_neg_raw" and len({r.model_id for r in sub}) > 1:
                # raw scores have model-specific scale: pooling them across
                # models measures scale, not hallucination (charter §8).
                # tok_neg_raw is reported per (lang, model) in val_strata.csv.
                continue
            groups = [(r.hard_char_labels, per[r.id]) for r in sub]
            roc = bootstrap_ci_pooled(groups, auroc, args.n_boot, args.seed)
            ap_point, prev = auprc(
                np.concatenate([g[0] for g in groups]),
                np.concatenate([g[1] for g in groups]),
            )
            rhos = [
                spearman_vs_ref_vector(r.soft_char_probs, per[r.id]) for r in sub
            ]
            rho_ci = bootstrap_ci(rhos, args.n_boot, args.seed)
            row = {
                "lang": lang,
                "signal": name,
                "n_responses": len(sub),
                "auroc": roc["point"],
                "auroc_lo": roc["lo"],
                "auroc_hi": roc["hi"],
                "auroc_n_degenerate_resamples": roc["n_degenerate_resamples"],
                "auprc": ap_point,
                "char_prevalence": prev,
                "rho_mean": rho_ci["point"],
                "rho_lo": rho_ci["lo"],
                "rho_hi": rho_ci["hi"],
            }
            # Delta over unigram_freq, paired (Tier-2 only, where confound exists)
            if name in TIER2 and lang in WORDFREQ_LANGS:
                uf = all_signals["unigram_freq"]
                both = [r for r in sub if r.id in uf]
                ga = [(r.hard_char_labels, per[r.id]) for r in both]
                gb = [(r.hard_char_labels, uf[r.id]) for r in both]
                d = bootstrap_diff_pooled(ga, gb, auroc, args.n_boot, args.seed)
                row.update(
                    {"delta_vs_unigram": d["point"], "delta_lo": d["lo"], "delta_hi": d["hi"]}
                )
            char_rows.append(row)
        ctx.log(f"char metrics done for {lang}")

    # ---------------- residualized AUROC (Tier-2, per language) ----------------
    resid_rows = []
    for lang in langs:
        if lang not in WORDFREQ_LANGS:
            continue
        lrecs = [r for r in recs if r.lang == lang]
        feats = []
        for r in lrecs:
            feats.append(
                np.column_stack(
                    [
                        unigram_freq(r),
                        is_content_word(r),
                        position(r),
                        token_length_chars(r),
                    ]
                )
            )
        for name in TIER2:
            if name == "tok_neg_raw":
                continue  # model-specific scale: pooled residual AUROC is an artefact
            per = all_signals[name]
            sig = [per[r.id] for r in lrecs]
            resid = residualize(sig, feats)
            groups = [(r.hard_char_labels, s) for r, s in zip(lrecs, resid, strict=True)]
            roc = bootstrap_ci_pooled(groups, auroc, args.n_boot, args.seed)
            resid_rows.append(
                {
                    "lang": lang,
                    "signal": name,
                    "resid_auroc": roc["point"],
                    "resid_lo": roc["lo"],
                    "resid_hi": roc["hi"],
                }
            )
        ctx.log(f"residualization done for {lang}")

    # ---------------- response level ----------------
    resp_frame = pd.DataFrame(
        {
            "id": [r.id for r in recs],
            "lang": [r.lang for r in recs],
            "model_id": [r.model_id for r in recs],
            "n_chars": [len(r.text) for r in recs],
            "y": [int(r.hard_char_labels.any()) for r in recs],
            **{
                name: [fn(r) for r in recs]
                for name, fn in RESP_SIGNALS.items()
            },
        }
    )
    resp_frame["resp_len"] = resp_frame["n_chars"].astype(float)
    resp_frame["resp_unigram_mean"] = [
        float(all_signals["unigram_freq"][r.id].mean())
        if r.id in all_signals["unigram_freq"]
        else np.nan
        for r in recs
    ]
    resp_names = list(RESP_SIGNALS) + ["resp_len", "resp_unigram_mean"]
    # z-normalize aggregates within (lang, model_id) for pooled comparability
    for name in resp_names:
        resp_frame[name + "_z"] = resp_frame.groupby(["lang", "model_id"])[
            name
        ].transform(
            lambda x: (x - x.mean()) / x.std() if len(x) > 1 and x.std() > 0 else x * np.nan
        )
    n_nan_z = int(resp_frame[[n + "_z" for n in resp_names]].isna().any(axis=1).sum())
    ctx.log(
        f"response-level: {n_nan_z} responses in singleton/zero-variance (lang, model) "
        "groups -> NaN z, excluded from pooled ALL (counted, not zero-filled)"
    )

    resp_rows = []
    for scope, g in [("ALL", resp_frame)] + [
        (lang, resp_frame[resp_frame.lang == lang]) for lang in langs
    ]:
        for name in resp_names:
            col = name + ("_z" if scope == "ALL" else "")
            sub = g.dropna(subset=[col])
            y = sub["y"].to_numpy()
            s = sub[col].to_numpy()
            if len(np.unique(y)) < 2:
                resp_rows.append({"scope": scope, "signal": name, "n": len(sub),
                                  "prevalence": float(y.mean()), "auroc": None})
                continue
            groups = [(np.array([yy]), np.array([ss])) for yy, ss in zip(y, s, strict=True)]
            roc = bootstrap_ci_pooled(groups, auroc, args.n_boot, args.seed)
            resp_rows.append(
                {
                    "scope": scope,
                    "signal": name,
                    "n": len(sub),
                    "prevalence": float(y.mean()),
                    "auroc": roc["point"],
                    "auroc_lo": roc["lo"],
                    "auroc_hi": roc["hi"],
                }
            )
    ctx.log("response-level metrics done")

    # ---------------- stratification: model_id and length terciles ----------------
    strat_rows = []
    for sig_name in ("tok_neg_z", "tok_neg_raw"):
        per = all_signals[sig_name]
        for stratum, key_fn in (
            ("model", lambda r: r.model_id),
            ("lang_model", lambda r: f"{r.lang}/{r.model_id}"),
        ):
            for key in sorted({key_fn(r) for r in recs}):
                sub = [r for r in recs if key_fn(r) == key and r.id in per]
                if len(sub) < 10:
                    continue
                groups = [(r.hard_char_labels, per[r.id]) for r in sub]
                try:
                    roc = bootstrap_ci_pooled(groups, auroc, 200, args.seed)
                except ValueError:
                    continue
                strat_rows.append({"stratum": stratum, "signal": sig_name, "value": key,
                                   "n": len(sub), "auroc": roc["point"],
                                   "lo": roc["lo"], "hi": roc["hi"]})
    per = all_signals["tok_neg_z"]
    lens = np.array([len(r.text) for r in recs])
    terciles = np.quantile(lens, [1 / 3, 2 / 3])
    for label, mask in [
        ("short", lens <= terciles[0]),
        ("mid", (lens > terciles[0]) & (lens <= terciles[1])),
        ("long", lens > terciles[1]),
    ]:
        sub = [r for r, m in zip(recs, mask, strict=True) if m and r.id in per]
        groups = [(r.hard_char_labels, per[r.id]) for r in sub]
        roc = bootstrap_ci_pooled(groups, auroc, 200, args.seed)
        strat_rows.append({"stratum": "length", "signal": "tok_neg_z", "value": label,
                           "n": len(sub), "auroc": roc["point"], "lo": roc["lo"],
                           "hi": roc["hi"]})

    # ---------------- H5 preliminary (validation) ----------------
    char_df = pd.DataFrame(char_rows)
    # macro = equal-weight mean over the languages present for EVERY pooled
    # signal — one stated denominator (tok_neg_raw is never pooled: excluded)
    pooled = char_df[char_df.signal != "tok_neg_raw"]
    lang_sets = pooled.groupby("signal")["lang"].apply(set)
    common_langs = set.intersection(*lang_sets.tolist())
    macro = (
        pooled[pooled.lang.isin(common_langs)]
        .groupby("signal")["auroc"].mean().sort_values(ascending=False)
    )
    ctx.log(f"macro denominator: {len(common_langs)} languages {sorted(common_langs)}")
    best_t2 = next(s for s in macro.index if s in TIER2)
    h5 = {
        "note": (f"{args.split}: best_tier2_signal is the argmax ON THIS SPLIT; hypotheses use "
                 "the signal frozen on validation" if args.split == "test"
                 else "VALIDATION ONLY — preliminary answer to H5"),
        "macro_n_langs": len(common_langs),
        "macro_langs": sorted(common_langs),
        "macro_auroc_mean_over_langs": {k: round(float(v), 4) for k, v in macro.items()},
        "best_tier2_signal": best_t2,
        "delta_per_lang_best_vs_unigram": {
            r["lang"]: {"delta": round(r["delta_vs_unigram"], 4),
                        "lo": round(r["delta_lo"], 4), "hi": round(r["delta_hi"], 4)}
            for r in char_rows
            if r["signal"] == best_t2 and "delta_vs_unigram" in r
        },
    }
    ctx.log(f"H5 preliminary: best Tier-2 = {best_t2}")

    # ---------------- write outputs ----------------
    char_df.to_csv(ctx.run_dir / f"{pre}_char_table.csv", index=False)
    pd.DataFrame(resid_rows).to_csv(ctx.run_dir / f"{pre}_resid_table.csv", index=False)
    pd.DataFrame(resp_rows).to_csv(ctx.run_dir / f"{pre}_resp_table.csv", index=False)
    pd.DataFrame(strat_rows).to_csv(ctx.run_dir / f"{pre}_strata.csv", index=False)
    resp_frame.to_parquet(ctx.run_dir / "predictions_resp.parquet", index=False)
    char_long = pd.DataFrame(
        {
            "id": [r.id for r in recs],
            "lang": [r.lang for r in recs],
            "model_id": [r.model_id for r in recs],
            **{
                name: [per.get(r.id, np.array([])).tolist() for r in recs]
                for name, per in all_signals.items()
            },
        }
    )
    char_long.to_parquet(ctx.run_dir / "predictions_char.parquet", index=False)
    with open(ctx.run_dir / "metrics.json", "w") as f:
        json.dump(
            {"h5_preliminary": h5, "skipped_confound_rows": skipped_conf},
            f, indent=2,
        )
    ctx.log("wrote tables + predictions")
    ctx.finish()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
