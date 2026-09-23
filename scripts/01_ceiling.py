"""T2 — annotator ceiling per language (charter C5).

Usage: python scripts/01_ceiling.py --seed 0

NOTE ON SPLIT HYGIENE: this run reads test-set GOLD ANNOTATIONS ONLY (no model
predictions, no signals, no thresholds) — the ceiling is a dataset property,
pre-registered as C5, and surprise languages exist only in test. Recorded here
and in the manifest so the paper can disclose it.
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
from src.eval.ceiling import krippendorff_alpha_binary, loo_iou, pairwise_iou, reconstruct_masks
from src.eval.stats import bootstrap_ci


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--run-name", default="t2_ceiling")
    args = ap.parse_args()

    ctx = RunContext(args.run_name, vars(args), seed=args.seed)
    ctx.log("split hygiene: test gold annotations only; no predictions/thresholds")

    rows = []
    for split in ("validation", "test"):
        ctx.add_input(download(split, config="all"))
        df = load_df(split, config="all")
        df["lang"] = df["lang"].str.upper()
        for lang, g in df.groupby("lang"):
            per_resp_masks = []
            pw_vals, loo_vals = [], []
            n_annotators = []
            n_unrecoverable = 0  # rows where true annotator count can't be recovered
            n_subset = 0  # rows whose gold came from a SUBSET of the listed annotators
            mismatches: list[float] = []  # per-row char mismatch of the reconstruction
            prev_majority, prev_any = [], []  # char-prevalence context for alpha
            for _, r in g.iterrows():
                text = r["model_output_text"]
                rec = reconstruct_masks(r["annotations"], r["soft_labels"], len(text), text)
                if rec is None:
                    n_unrecoverable += 1
                    continue
                masks, mismatch, mode = rec
                n_subset += int(mode == "subset")
                mismatches.append(mismatch)
                per_resp_masks.append(masks)
                n_annotators.append(len(masks))
                if masks and len(masks[0]) > 0:
                    stack = np.stack(masks)
                    prev_majority.append(float((stack.mean(0) > 0.5).mean()))
                    prev_any.append(float(stack.any(0).mean()))
                pw = pairwise_iou(masks)
                if pw is not None:
                    pw_vals.append(pw)
                lo = loo_iou(masks)
                if lo is not None:
                    loo_vals.append(lo)

            rng_seed = args.seed
            pw_ci = bootstrap_ci(pw_vals, args.n_boot, rng_seed) if pw_vals else None
            loo_ci = bootstrap_ci(loo_vals, args.n_boot, rng_seed) if loo_vals else None

            alpha_point = krippendorff_alpha_binary(per_resp_masks)
            rng = np.random.default_rng(rng_seed)
            alpha_boots = []
            for _ in range(args.n_boot):
                idx = rng.integers(0, len(per_resp_masks), len(per_resp_masks))
                a = krippendorff_alpha_binary([per_resp_masks[i] for i in idx])
                if a is not None:
                    alpha_boots.append(a)

            rows.append(
                {
                    "split": split,
                    "lang": lang,
                    "n_responses": len(g),
                    "n_excluded_unrecoverable": n_unrecoverable,
                    "n_subset_reconstructed": n_subset,
                    "mean_char_mismatch": float(np.mean(mismatches)) if mismatches else None,
                    "n_mismatch_gt_5pct": int(sum(m > 0.05 for m in mismatches)),
                    "mean_n_annotators": float(np.mean(n_annotators)),
                    "n_with_pairwise": len(pw_vals),
                    "pairwise_iou": pw_ci["point"] if pw_ci else None,
                    "pairwise_iou_lo": pw_ci["lo"] if pw_ci else None,
                    "pairwise_iou_hi": pw_ci["hi"] if pw_ci else None,
                    "n_with_loo": len(loo_vals),
                    "loo_iou": loo_ci["point"] if loo_ci else None,
                    "loo_iou_lo": loo_ci["lo"] if loo_ci else None,
                    "loo_iou_hi": loo_ci["hi"] if loo_ci else None,
                    "char_prevalence_majority": float(np.mean(prev_majority)) if prev_majority else None,
                    "char_prevalence_any_annotator": float(np.mean(prev_any)) if prev_any else None,
                    "kripp_alpha": alpha_point,
                    "kripp_alpha_lo": float(np.percentile(alpha_boots, 2.5)) if alpha_boots else None,
                    "kripp_alpha_hi": float(np.percentile(alpha_boots, 97.5)) if alpha_boots else None,
                }
            )
            ctx.log(
                f"{split}/{lang}: n={len(g)} subset_rows={n_subset} "
                f"mismatch>5%={rows[-1]['n_mismatch_gt_5pct']} "
                f"pairwise={rows[-1]['pairwise_iou']:.3f} "
                f"loo={rows[-1]['loo_iou'] if rows[-1]['loo_iou'] is not None else float('nan'):.3f} "
                f"alpha={alpha_point if alpha_point is not None else float('nan'):.3f}"
            )

    out = pd.DataFrame(rows)
    out.to_csv(ctx.run_dir / "ceiling.csv", index=False)
    with open(ctx.run_dir / "metrics.json", "w") as f:
        json.dump(rows, f, indent=2)
    ctx.log(f"wrote {ctx.run_dir}/ceiling.csv")
    ctx.finish()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
