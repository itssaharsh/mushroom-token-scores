"""T4 addendum — per-language RESPONSE-level AUROC on normalized aggregates.

Usage: python scripts/02b_resp_by_lang.py --signals-run results/t4_signals_val --seed 0

Why: val_resp_table.csv's per-language rows score RAW aggregates, which are
scale-incomparable across the several models inside one language (35/38 models
ship raw logits at model-specific scales — see charter §8 amendment). This
script recomputes the per-language table from predictions_resp.parquet using
the (lang, model_id)-z-normalized columns, which are pooling-valid.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.common import RunContext
from src.eval.metrics import auroc
from src.eval.stats import bootstrap_ci_pooled


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--signals-run", default="results/t4_signals_val")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--run-name", default="t4_resp_by_lang")
    args = ap.parse_args()

    src_dir = Path(args.signals_run)
    ctx = RunContext(args.run_name, vars(args), seed=args.seed)
    ctx.add_input(src_dir / "predictions_resp.parquet")
    df = pd.read_parquet(src_dir / "predictions_resp.parquet")

    zcols = [c for c in df.columns if c.endswith("_z")]
    rows = []
    for lang, g in df.groupby("lang"):
        y = g["y"].to_numpy()
        for col in zcols:
            sub = g.dropna(subset=[col])
            yy = sub["y"].to_numpy()
            ss = sub[col].to_numpy()
            if len(np.unique(yy)) < 2:
                rows.append({"lang": lang, "signal": col, "n": len(sub),
                             "prevalence": float(yy.mean()), "auroc": None})
                continue
            groups = [(np.array([a]), np.array([b])) for a, b in zip(yy, ss, strict=True)]
            ci = bootstrap_ci_pooled(groups, auroc, args.n_boot, args.seed)
            rows.append({"lang": lang, "signal": col, "n": len(sub),
                         "prevalence": float(yy.mean()), "auroc": ci["point"],
                         "auroc_lo": ci["lo"], "auroc_hi": ci["hi"]})
        ctx.log(f"{lang}: n={len(g)} prevalence={y.mean():.3f}")

    out = pd.DataFrame(rows)
    out.to_csv(ctx.run_dir / "val_resp_by_lang_z.csv", index=False)
    ctx.log(f"wrote {ctx.run_dir}/val_resp_by_lang_z.csv")
    ctx.finish()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
