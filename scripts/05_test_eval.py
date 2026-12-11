"""T7 — resolve H1–H5 on the Mu-SHROOM TEST set from the single test run's components.

Usage:
  python scripts/05_test_eval.py --seed 0 \
      --signals-run results/t7_signals_test --judge-run results/t7_judge_test \
      --nli-run results/t7_nli_test --cascade-run results/t7_cascade_test \
      --fertility-run results/t7_fertility_test

Every choice is FROZEN on validation (charter §8, 2026-12-11 amendment) and read
from `claims/t7_frozen.json`; nothing here is selected on test. Macro averages:
PRIMARY = mean over the 10 validation languages (same denominator as the
validation numbers); SECONDARY = mean over every test language where the
quantity is computable; the surprise languages CA/CS/EU/FA are reported
separately as zero-shot. CIs: response bootstrap within each language,
macro recomputed per draw (n_boot draws, seed fixed).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.common import RunContext
from src.eval.metrics import auroc

SURPRISE = ["CA", "CS", "EU", "FA"]


def macro_boot(methods: dict[str, dict[str, np.ndarray]], gold: dict[str, np.ndarray],
               ids_by_lang: dict[str, list[str]], n_boot: int, seed: int) -> dict:
    """Per-language pooled char AUROC per method, macro over the given languages,
    with a joint response bootstrap (same resample for every method, so
    differences are paired)."""
    rng = np.random.default_rng(seed)
    langs = sorted(ids_by_lang)

    def lang_auroc(m: str, ids: list[str]) -> float:
        return auroc(np.concatenate([gold[i] for i in ids]),
                     np.concatenate([methods[m][i] for i in ids]))

    point = {m: {lg: lang_auroc(m, ids_by_lang[lg]) for lg in langs} for m in methods}
    draws: dict[str, list[float]] = {m: [] for m in methods}
    n_degenerate = 0
    for _ in range(n_boot):
        res = {m: [] for m in methods}
        try:
            for lg in langs:
                ids = ids_by_lang[lg]
                pick = [ids[k] for k in rng.integers(0, len(ids), len(ids))]
                for m in methods:
                    res[m].append(lang_auroc(m, pick))
        except ValueError:  # single-class resample
            n_degenerate += 1
            continue
        for m in methods:
            draws[m].append(float(np.mean(res[m])))
    out = {"langs": langs, "n_degenerate_resamples": n_degenerate, "per_lang": point}
    for m in methods:
        d = np.array(draws[m])
        out[m] = {"macro": float(np.mean(list(point[m].values()))),
                  "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5))}
    ms = list(methods)
    for a in ms:
        for b in ms:
            if a < b:
                d = np.array(draws[a]) - np.array(draws[b])
                out[f"{a}-minus-{b}"] = {"point": out[a]["macro"] - out[b]["macro"],
                                         "lo": float(np.percentile(d, 2.5)),
                                         "hi": float(np.percentile(d, 97.5))}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    for k in ("signals", "judge", "nli", "cascade", "fertility"):
        ap.add_argument(f"--{k}-run", required=True)
    ap.add_argument("--frozen", default="claims/t7_frozen.json")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--run-name", default="t7_eval_test")
    args = ap.parse_args()

    fz = json.loads(Path(args.frozen).read_text(encoding="utf-8"))
    sig, uni, variant = fz["best_tier2_signal"], "unigram_freq", fz["judge_variant"]
    val_langs = fz["val_langs"]
    ctx = RunContext(args.run_name, vars(args), seed=args.seed)
    sdir, jdir = Path(args.signals_run), Path(args.judge_run)
    for p in (Path(args.frozen), sdir / "predictions_char.parquet", jdir / "predictions.json",
              Path(args.nli_run) / "predictions.npz", Path(args.cascade_run) / "metrics.json",
              Path(args.cascade_run) / "cascade_curve.csv",
              Path(args.fertility_run) / "h4_correlations.csv"):
        ctx.add_input(p)

    chars = pd.read_parquet(sdir / "predictions_char.parquet")
    judge = {r["id"]: r for r in json.loads((jdir / "predictions.json").read_text(encoding="utf-8"))
             if r["variant"] == variant}
    nli = np.load(Path(args.nli_run) / "predictions.npz")
    nli_ids = {str(i) for i in nli["ids"]}

    # common row set for method comparisons: rows with signal, judge and NLI scores
    gold, methods = {}, {"signal": {}, "unigram": {}, "judge": {}, "nli": {}}
    lang_of = {}
    for _, r in chars.iterrows():
        rid = r["id"]
        if rid not in judge or rid not in nli_ids or len(r[uni]) == 0:
            continue
        gold[rid] = np.asarray(judge[rid]["gold"])
        methods["signal"][rid] = np.asarray(r[sig], dtype=float)
        methods["unigram"][rid] = np.asarray(r[uni], dtype=float)
        methods["judge"][rid] = np.asarray(judge[rid]["char_scores"], dtype=float)
        methods["nli"][rid] = np.asarray(nli[f"chars_{rid}"], dtype=float)
        assert len(gold[rid]) == len(methods["signal"][rid]) == len(methods["nli"][rid])
        lang_of[rid] = r["lang"]
    n_signal_rows = len(chars)
    ctx.log(f"comparison rows (signal ∩ unigram ∩ judge ∩ NLI): {len(gold)} of {n_signal_rows} usable signal rows")

    def by_lang(langs):
        d: dict[str, list[str]] = {}
        for rid, lg in lang_of.items():
            if lg in langs:
                d.setdefault(lg, []).append(rid)
        return d

    all_langs = sorted(set(lang_of.values()))
    scopes = {"primary_val_langs": [lg for lg in all_langs if lg in val_langs],
              "all_test_langs": all_langs,
              "surprise_langs": [lg for lg in all_langs if lg in SURPRISE]}
    res = {k: macro_boot(methods, gold, by_lang(v), args.n_boot, args.seed) for k, v in scopes.items()}
    ctx.log(f"EU rows (no wordfreq unigram confound; excluded from comparison set): "
            f"{int((chars['lang'] == 'EU').sum())}")

    casc = json.loads((Path(args.cascade_run) / "metrics.json").read_text(encoding="utf-8"))
    curve = pd.read_csv(Path(args.cascade_run) / "cascade_curve.csv")
    c25 = curve[(curve.budget_target == 0.25) & (curve.router == "confidence")].iloc[0]
    floor, ceil = casc["floor_signal"]["pooled_rank_auroc"], casc["ceiling_judge"]["pooled_rank_auroc"]
    retention = (c25.char_auroc_pooled_rank - floor) / (ceil - floor) if ceil > floor else None

    corr = pd.read_csv(Path(args.fertility_run) / "h4_correlations.csv")
    h4 = corr[(corr.signal == sig) & (corr.fertility == "tok_per_char")].iloc[0]

    tab_name = next(n for n in ("test_char_table.csv", "val_char_table.csv") if (sdir / n).exists())
    tab = pd.read_csv(sdir / tab_name)
    h1_all = float(tab[(tab.signal == sig) & tab.lang.isin(val_langs)]["auroc"].mean())
    P = res["primary_val_langs"]
    hyp = {
        "H1": {"claim": "best free signal macro char-AUROC >= 0.70 (all usable rows, as on validation)",
               "value": h1_all, "per_lang_table": tab_name,
               "comparison_set_macro": P["signal"]["macro"],
               "comparison_set_ci": [P["signal"]["lo"], P["signal"]["hi"]],
               "pass": h1_all >= 0.70},
        "H2": {"claim": "judge minus best free signal <= 0.10 (macro AUROC)",
               "value": P["judge-minus-signal"]["point"],
               "ci": [P["judge-minus-signal"]["lo"], P["judge-minus-signal"]["hi"]],
               "pass": P["judge-minus-signal"]["point"] <= 0.10},
        "H3": {"claim": "cascade at 25% budget retains >= 90% of judge gain (pooled-rank AUROC)",
               "value": retention, "budget_realized": float(c25.budget_realized),
               "floor": floor, "ceiling": ceil, "cascade_b025": float(c25.char_auroc_pooled_rank),
               "confidence_vs_random_b025": casc["confidence_vs_random_b025"],
               "pass": retention is not None and retention >= 0.90},
        "H4": {"claim": "Spearman rho(per-language AUROC, tokens/char) <= -0.4 and significant",
               "value": float(h4.rho), "ci": [float(h4.lo), float(h4.hi)],
               "p_perm": float(h4.p_perm_two_sided), "n_langs": int(h4.n_langs),
               "pass": bool(h4.rho <= -0.4 and h4.p_perm_two_sided < 0.05)},
        "H5": {"claim": "best free signal minus unigram-frequency >= 0.05 (macro AUROC)",
               "value": P["signal-minus-unigram"]["point"],
               "ci": [P["signal-minus-unigram"]["lo"], P["signal-minus-unigram"]["hi"]],
               "pass": P["signal-minus-unigram"]["point"] >= 0.05},
    }
    for h, v in hyp.items():
        ctx.log(f"{h}: value={v['value']} pass={v['pass']}")
    with open(ctx.run_dir / "hypotheses.json", "w") as f:
        json.dump({"frozen": fz, "hypotheses": hyp, "macro": res,
                   "n_comparison_rows": len(gold)}, f, indent=2, default=float)
    rows = []
    for scope, r in res.items():
        for lg in r["langs"]:
            rows.append({"scope": scope, "lang": lg, **{m: r["per_lang"][m][lg] for m in methods}})
    pd.DataFrame(rows).drop_duplicates(subset=["lang"]).to_csv(ctx.run_dir / "test_per_lang.csv", index=False)
    ctx.finish()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
