"""Post-hoc (not pre-registered), VALIDATION ONLY: paired bootstrap of position minus the best token-score signal.

Usage: python scripts/02d_position_delta.py --signals-run results/t4_signals_val_r2 --seed 0

Responses are resampled within each language; the macro interval averages the
per-language differences of the same resample.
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
from src.data.load import download, load_df
from src.eval.metrics import auroc, char_labels_from_spans


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--signals-run", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--run-name", default="t4_position_delta_val")
    args = ap.parse_args()

    sig = Path(args.signals_run)
    ctx = RunContext(args.run_name, vars(args), seed=args.seed)
    ctx.add_input(download("validation", config="all"))
    for f in ("predictions_char.parquet", "val_char_table.csv", "metrics.json"):
        ctx.add_input(sig / f)
    best = json.loads((sig / "metrics.json").read_text())["h5_preliminary"]["best_tier2_signal"]
    table = pd.read_csv(sig / "val_char_table.csv").set_index(["lang", "signal"]).auroc
    gold = {
        str(r["id"]): char_labels_from_spans(
            [tuple(int(x) for x in s) for s in r["hard_labels"]], len(r["model_output_text"])
        )
        for _, r in load_df("validation", config="all").iterrows()
    }
    pred = pd.read_parquet(sig / "predictions_char.parquet")

    rng = np.random.default_rng(args.seed)
    rows, boots = [], []
    for lang, g in pred.groupby("lang"):
        y = [gold[i] for i in g["id"]]
        pos = [np.asarray(v, dtype=float) for v in g["position_only"]]
        tok = [np.asarray(v, dtype=float) for v in g[best]]

        def diff(idx, y=y, pos=pos, tok=tok):
            yy = np.concatenate([y[i] for i in idx])
            return auroc(yy, np.concatenate([pos[i] for i in idx])) - auroc(yy, np.concatenate([tok[i] for i in idx]))

        point = diff(range(len(y)))
        # self-check: the stored predictions must reproduce the published table
        expected = table[lang, "position_only"] - table[lang, best]
        assert abs(point - expected) < 1e-3, (lang, point, expected)
        b = np.array([diff(rng.integers(0, len(y), len(y))) for _ in range(args.n_boot)])
        boots.append(b)
        rows.append({"lang": lang, "delta": point, "lo": np.percentile(b, 2.5), "hi": np.percentile(b, 97.5)})
        ctx.log(f"{lang}: {point:+.3f} [{rows[-1]['lo']:+.3f}, {rows[-1]['hi']:+.3f}]")
    m = np.mean(boots, axis=0)
    rows.append({"lang": "macro", "delta": np.mean([r["delta"] for r in rows]),
                 "lo": np.percentile(m, 2.5), "hi": np.percentile(m, 97.5)})
    ctx.log(f"macro: {rows[-1]['delta']:+.3f} [{rows[-1]['lo']:+.3f}, {rows[-1]['hi']:+.3f}] (vs {best})")
    pd.DataFrame(rows).to_csv(ctx.run_dir / "position_delta.csv", index=False)
    ctx.finish()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
