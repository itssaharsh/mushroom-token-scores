"""T5 — multilingual NLI baseline on VALIDATION (no API cost; CPU compute).

Usage: python scripts/03b_nli.py --seed 0 [--limit 20]

Fetches + caches Wikipedia references (shared cache with the judge), scores
every validation row with the XNLI cross-encoder, and reports per-language
char AUROC / AUPRC / mean official rho, plus measured wall-clock cost.
Rows without a usable reference are EXCLUDED AND COUNTED, never scored blind.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.baselines.judge import fetch_reference
from src.baselines.nli import NLI_MODEL_ID, NliScorer
from src.common import RunContext
from src.data.load import download, load_df
from src.eval.metrics import (
    auprc,
    auroc,
    char_labels_from_spans,
    soft_vector,
    spearman_vs_ref_vector,
)
from src.eval.stats import bootstrap_ci, bootstrap_ci_pooled


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--run-name", default="t5_nli_val")
    args = ap.parse_args()

    ctx = RunContext(args.run_name, vars(args), seed=args.seed)
    ctx.add_input(download("validation", config="all"))
    df = load_df("validation", config="all")
    if args.limit:
        df = df.head(args.limit)

    ctx.log(f"loading NLI model {NLI_MODEL_ID} (CPU) ...")
    scorer = NliScorer()

    rows = []
    n_no_ref = 0
    n_pairs_total = 0
    t0 = time.monotonic()
    for i, (_, r) in enumerate(df.iterrows()):
        wiki = r["wikipedia_url"] if isinstance(r["wikipedia_url"], str) else None
        try:
            ref = fetch_reference(wiki) if wiki else None
        except Exception as e:
            ctx.log(f"wiki fetch failed for {r['id']}: {e}")
            ref = None
        text = r["model_output_text"]
        try:
            chars, resp, n_pairs = scorer.score_response(text, ref)
        except ValueError:
            n_no_ref += 1
            continue
        n_pairs_total += n_pairs
        hard = [tuple(int(x) for x in s) for s in r["hard_labels"]]
        soft = [
            {"start": int(d["start"]), "end": int(d["end"]), "prob": float(d["prob"])}
            for d in r["soft_labels"]
        ]
        rows.append(
            {
                "id": str(r["id"]),
                "lang": str(r["lang"]).upper(),
                "char_scores": chars,
                "resp_score": resp,
                "gold": char_labels_from_spans(hard, len(text)),
                "soft": soft_vector(soft, len(text)),
            }
        )
        if (i + 1) % 25 == 0:
            ctx.log(f"{i + 1}/{len(df)} rows, {n_pairs_total} NLI pairs, "
                    f"{time.monotonic() - t0:.0f}s elapsed")
    wall = time.monotonic() - t0
    ctx.log(f"scored {len(rows)} rows ({n_no_ref} excluded: no usable reference); "
            f"{n_pairs_total} pairs in {wall:.0f}s")

    summary = []
    for lang in sorted({r["lang"] for r in rows}):
        sub = [r for r in rows if r["lang"] == lang]
        groups = [(r["gold"], r["char_scores"]) for r in sub]
        try:
            roc = bootstrap_ci_pooled(groups, auroc, args.n_boot, args.seed)
            ap_, prev = auprc(
                np.concatenate([g[0] for g in groups]),
                np.concatenate([g[1] for g in groups]),
            )
        except ValueError:
            roc, ap_, prev = None, None, None
        rhos = [spearman_vs_ref_vector(r["soft"], r["char_scores"]) for r in sub]
        rho = bootstrap_ci(rhos, args.n_boot, args.seed)
        summary.append(
            {
                "lang": lang, "n": len(sub),
                "auroc": roc["point"] if roc else None,
                "auroc_lo": roc["lo"] if roc else None,
                "auroc_hi": roc["hi"] if roc else None,
                "auprc": ap_, "prevalence": prev,
                "rho_mean": rho["point"], "rho_lo": rho["lo"], "rho_hi": rho["hi"],
            }
        )
        ctx.log(f"{lang}: n={len(sub)} auroc={summary[-1]['auroc']}")

    pd.DataFrame(summary).to_csv(ctx.run_dir / "val_nli_table.csv", index=False)
    with open(ctx.run_dir / "cost.json", "w") as f:
        json.dump(
            {
                "model": NLI_MODEL_ID, "device": "cpu",
                "n_rows_scored": len(rows), "n_rows_excluded_no_reference": n_no_ref,
                "n_nli_pairs": n_pairs_total, "wall_clock_s": wall,
                "usd": 0.0, "note": "local CPU inference; zero API cost",
            },
            f, indent=2,
        )
    # per-response predictions for the cascade / later analysis
    np.savez_compressed(
        ctx.run_dir / "predictions.npz",
        ids=np.array([r["id"] for r in rows]),
        resp=np.array([r["resp_score"] for r in rows]),
        **{f"chars_{r['id']}": r["char_scores"] for r in rows},
        **{f"gold_{r['id']}": r["gold"] for r in rows},
    )
    ctx.finish()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
