"""T1 — alignment quality report over the real dataset.

Usage: python scripts/01_alignment_report.py --seed 0

For every row of every split: align tokens to model_output_text and record
round-trip exactness, coverage, and convention. Failing rows are FLAGGED in
the per-row output (never dropped). Writes results/t1_alignment/.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.common import RunContext
from src.data.align import align_record
from src.data.audit import is_empty, is_missing
from src.data.load import SPLITS, download, load_df


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-name", default="t1_alignment")
    args = ap.parse_args()

    ctx = RunContext(args.run_name, vars(args), seed=args.seed)
    rows = []
    for split in SPLITS:
        ctx.add_input(download(split, config="all"))
        df = load_df(split, config="all")
        n_skipped = 0
        for i, (_, r) in enumerate(df.iterrows()):
            toks = r["model_output_tokens"]
            if is_missing(toks) or is_empty(toks):
                n_skipped += 1
                continue
            a = align_record(list(toks), r["model_output_text"])
            rid = r.get("id")
            rows.append(
                {
                    "split": split,
                    # train_unlabeled has no ids (NaN): use a positional key
                    "id": str(rid) if isinstance(rid, str) else f"{split}-row{i}",
                    "lang": str(r["lang"]).upper(),
                    "model_id": str(r["model_id"]),
                    "ok": a.ok,
                    "round_trip_exact": a.round_trip_exact,
                    "coverage": a.coverage,
                    "convention": a.convention,
                    "note": a.note,
                }
            )
        ctx.log(f"{split}: aligned {len(df) - n_skipped}/{len(df)} rows (skipped {n_skipped} without tokens)")

    out = pd.DataFrame(rows)
    out.to_parquet(ctx.run_dir / "per_row.parquet", index=False)

    summary = (
        out.groupby("model_id")
        .agg(
            n=("ok", "size"),
            frac_ok=("ok", "mean"),
            frac_exact=("round_trip_exact", "mean"),
            mean_coverage=("coverage", "mean"),
            min_coverage=("coverage", "min"),
        )
        .sort_values("frac_ok")
    )
    summary.to_csv(ctx.run_dir / "summary_by_model.csv")
    by_lang = (
        out.groupby(["split", "lang"])
        .agg(n=("ok", "size"), frac_ok=("ok", "mean"), mean_coverage=("coverage", "mean"))
    )
    by_lang.to_csv(ctx.run_dir / "summary_by_lang.csv")

    totals = {
        "n_rows": int(len(out)),
        "frac_ok": float(out["ok"].mean()),
        "frac_exact": float(out["round_trip_exact"].mean()),
        "mean_coverage": float(out["coverage"].mean()),
        "n_flagged_not_ok": int((~out["ok"]).sum()),
        "flagged_by_split": {k: int(v) for k, v in (~out["ok"]).groupby(out["split"]).sum().items()},
    }
    with open(ctx.run_dir / "totals.json", "w") as f:
        json.dump(totals, f, indent=2)
    ctx.log(f"TOTALS: {totals}")

    with pd.option_context("display.width", 200):
        ctx.log("worst models by frac_ok:\n" + str(summary.head(10)))
    ctx.finish()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
