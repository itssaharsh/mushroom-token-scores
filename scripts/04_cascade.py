"""T6 — cascade router budget sweep on VALIDATION.

Usage: python scripts/04_cascade.py --seed 0 \
    --signals-run results/t4_signals_val --judge-run results/t5_judge_val

Requires T4 signal predictions and T5 judge predictions. Runs the RANDOM
router ablation FIRST (the falsifier for the cascade contribution and the
patent's technical effect), then the unigram-freq router, the confidence
router, and the oracle ceiling.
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
from src.eval.cascade import (
    cascade_char_scores,
    oracle_router,
    random_router,
    realized_rate,
    select_escalation,
    uncertainty_from_threshold,
)
from src.eval.metrics import auroc
from src.eval.stats import bootstrap_diff_pooled

BUDGETS = [0.0, 0.05, 0.1, 0.25, 0.5, 1.0]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--signals-run", required=True)
    ap.add_argument("--judge-run", required=True)
    ap.add_argument("--judge-variant", default="direct")
    ap.add_argument("--signal", default="tok_neg_z")
    ap.add_argument("--resp-signal", default="resp_mean")
    ap.add_argument("--run-name", default="t6_cascade_val")
    args = ap.parse_args()

    sig_dir = Path(args.signals_run)
    judge_path = Path(args.judge_run) / "predictions.json"
    if not judge_path.exists():
        print(f"missing {judge_path} — run scripts/03_baselines.py first", file=sys.stderr)
        return 2

    ctx = RunContext(args.run_name, vars(args), seed=args.seed)
    ctx.add_input(sig_dir / "predictions_char.parquet")
    ctx.add_input(judge_path)

    chars = pd.read_parquet(sig_dir / "predictions_char.parquet")
    resp = pd.read_parquet(sig_dir / "predictions_resp.parquet")
    judge_rows = json.loads(judge_path.read_text())
    judge = {
        r["id"]: r
        for r in judge_rows
        if r["variant"] == args.judge_variant
    }

    # join: rows that have signal chars, response score, and judge output
    merged = chars.merge(resp[["id", "y", args.resp_signal]], on="id")
    merged = merged[merged["id"].isin(judge)]
    merged = merged[[len(x) > 0 for x in merged[args.signal]]]
    ctx.log(f"joined {len(merged)} responses (signal ∩ judge)")

    gold = [np.array(judge[i]["gold"]) for i in merged["id"]]
    sig_chars = [np.array(x) for x in merged[args.signal]]
    judge_chars = [np.array(judge[i]["char_scores"]) for i in merged["id"]]
    resp_scores = merged[args.resp_signal].to_numpy(dtype=float)
    unigram_chars = [np.array(x) for x in merged["unigram_freq"]]

    def pooled(scores: list[np.ndarray]) -> float:
        return auroc(np.concatenate(gold), np.concatenate(scores))

    q_signal = pooled(sig_chars)
    q_judge = pooled(judge_chars)
    ctx.log(f"floor (signal only): AUROC {q_signal:.4f}; ceiling (judge all): {q_judge:.4f}")

    thr = float(np.median(resp_scores))
    u_conf = uncertainty_from_threshold(resp_scores, thr)
    u_unigram = uncertainty_from_threshold(
        np.array([float(np.mean(x)) for x in unigram_chars]),
        float(np.median([float(np.mean(x)) for x in unigram_chars])),
    )
    # oracle: per-response gain from escalation
    gain = []
    for g, s, j in zip(gold, sig_chars, judge_chars, strict=True):
        if len(np.unique(g)) < 2:
            gain.append(0.0)
        else:
            gain.append(auroc(g, j) - auroc(g, s))
    gain_arr = np.asarray(gain)

    rng = np.random.default_rng(args.seed)
    rows = []
    for b in BUDGETS:
        routers = {
            "random": random_router(len(gold), b, rng),          # ablation FIRST
            "unigram": select_escalation(u_unigram, b, rng),
            "confidence": select_escalation(u_conf, b, rng),
            "oracle": oracle_router(gain_arr, b),
        }
        for name, mask in routers.items():
            final = cascade_char_scores(sig_chars, judge_chars, mask)
            rows.append(
                {
                    "budget_target": b,
                    "router": name,
                    "budget_realized": realized_rate(mask),
                    "char_auroc": pooled(final),
                }
            )
        ctx.log(f"budget {b}: " + ", ".join(
            f"{r['router']}={r['char_auroc']:.4f}" for r in rows[-4:]
        ))

    # falsifier: confidence vs random at b=0.25, CI on the difference
    b = 0.25
    m_conf = select_escalation(u_conf, b, np.random.default_rng(args.seed))
    m_rand = random_router(len(gold), b, np.random.default_rng(args.seed + 1))
    ga = list(zip(gold, cascade_char_scores(sig_chars, judge_chars, m_conf), strict=True))
    gb = list(zip(gold, cascade_char_scores(sig_chars, judge_chars, m_rand), strict=True))
    diff = bootstrap_diff_pooled(ga, gb, auroc, 1000, args.seed)
    ctx.log(
        f"FALSIFIER (b=0.25): confidence - random AUROC = {diff['point']:.4f} "
        f"[{diff['lo']:.4f}, {diff['hi']:.4f}] — "
        + ("confidence routing BEATS random" if diff["lo"] > 0 else "NO detectable advantage over random")
    )

    out = pd.DataFrame(rows)
    out.to_csv(ctx.run_dir / "cascade_curve.csv", index=False)
    with open(ctx.run_dir / "metrics.json", "w") as f:
        json.dump(
            {
                "floor_signal_auroc": q_signal,
                "ceiling_judge_auroc": q_judge,
                "confidence_vs_random_b025": diff,
            },
            f,
            indent=2,
        )
    ctx.finish()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
