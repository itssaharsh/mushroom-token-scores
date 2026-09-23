"""T6 — cascade router budget sweep on VALIDATION.

Usage: python scripts/04_cascade.py --seed 0 \
    --signals-run results/t4_signals_val --judge-run results/t5_judge_val

Requires T4 signal predictions and T5 judge predictions. Judge coverage is
checked up front: responses without a judge prediction abort the run unless
--allow-missing-judge is given, in which case the intersection is used and
the exclusion is counted in metrics.json (never silent).

Runs the RANDOM router ablation FIRST (the falsifier for the cascade
contribution and the patent's technical effect; averaged over R draws), then
the unigram-freq router, the confidence router, and the oracle ceiling.

Scale (review finding 2026-09-23): judge char scores live on {0, .4, .7, 1}
and signal z-scores on roughly [-7, 8]; a pooled AUROC over a mixture of the
two measures the arbitrary scale choice. Both sources are therefore mapped to
percentile ranks against sorted references FITTED ON THIS validation run and
saved (rank_fit.npz); a scale-free per-response mean AUROC is reported next
to the pooled number.

Band (03-PROTOCOL.md §8): the escalation band per budget (threshold = median
response score, half-width = k-th smallest |score - thr|) is selected here on
validation and written to metrics.json. A later run (T7) must pass
--band-from <this run dir> so band and rank fits are APPLIED, never
re-selected, and the realized escalation rate is reported.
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
    mean_response_auroc,
    oracle_router,
    random_router,
    rank_normalize,
    realized_rate,
    select_escalation,
    uncertainty_from_threshold,
)
from src.eval.metrics import auroc

BUDGETS = [0.0, 0.05, 0.1, 0.25, 0.5, 1.0]
R_RANDOM = 25  # random-router draws averaged for the ablation point estimate
FALSIFIER_BUDGET = 0.25


def _band_halfwidths(scores: np.ndarray, thr: float, budgets: list[float]) -> dict[str, float]:
    d = np.sort(np.abs(scores - thr))
    out = {}
    for b in budgets:
        k = int(np.ceil(b * len(d)))
        out[str(b)] = float(d[k - 1]) if k >= 1 else -1.0  # -1 -> escalate nothing
    return out


def _apply_band(scores: np.ndarray, thr: float, halfwidth: float) -> np.ndarray:
    if halfwidth < 0:
        return np.zeros(len(scores), dtype=bool)
    return np.abs(scores - thr) <= halfwidth


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--signals-run", required=True)
    ap.add_argument("--judge-run", required=True)
    ap.add_argument("--judge-variant", default="direct")
    ap.add_argument("--signal", default="tok_neg_z")
    ap.add_argument(
        "--resp-signal", default="resp_max_z",
        help="(lang, model)-z-normalized response aggregate to route on",
    )
    ap.add_argument(
        "--band-from", default=None,
        help="apply the band + rank fits frozen in this earlier run dir (T7); never re-select",
    )
    ap.add_argument("--allow-missing-judge", action="store_true")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--run-name", default="t6_cascade_val")
    args = ap.parse_args()

    if not args.resp_signal.endswith("_z"):
        raise SystemExit(
            "--resp-signal must be a (lang, model)-z-normalized column: raw response "
            "aggregates have model-specific scale (charter §8)"
        )

    # ---------------- inputs, validated BEFORE any run dir is created
    sig_dir = Path(args.signals_run)
    judge_path = Path(args.judge_run) / "predictions.json"
    if not judge_path.exists():
        raise SystemExit(f"missing {judge_path} — run scripts/03_baselines.py first")
    chars = pd.read_parquet(sig_dir / "predictions_char.parquet")
    resp = pd.read_parquet(sig_dir / "predictions_resp.parquet")
    judge_rows = json.loads(judge_path.read_text(encoding="utf-8"))
    judge = {r["id"]: r for r in judge_rows if r["variant"] == args.judge_variant}
    if not judge:
        raise SystemExit(f"no judge rows for variant {args.judge_variant!r} in {judge_path}")
    chars = chars[[len(x) > 0 for x in chars[args.signal]]]
    missing = sorted(set(chars["id"]) - set(judge))
    if missing and not args.allow_missing_judge:
        raise SystemExit(
            f"judge predictions missing for {len(missing)} of {len(chars)} responses "
            f"(e.g. {missing[:5]}); pass --allow-missing-judge to evaluate on the "
            "intersection (the exclusion is then counted in metrics.json)"
        )

    ctx = RunContext(args.run_name, vars(args), seed=args.seed)
    ctx.add_input(sig_dir / "predictions_char.parquet")
    ctx.add_input(sig_dir / "predictions_resp.parquet")
    ctx.add_input(judge_path)

    merged = chars.merge(resp[["id", "y", args.resp_signal]], on="id")
    merged = merged[merged["id"].isin(judge)]
    n_nan_resp = int(merged[args.resp_signal].isna().sum())
    merged = merged.dropna(subset=[args.resp_signal]).reset_index(drop=True)
    ctx.log(
        f"joined {len(merged)} responses (signal ∩ judge); {len(missing)} without judge "
        f"prediction excluded; {n_nan_resp} with undefined z-score excluded"
    )

    gold = [np.asarray(judge[i]["gold"]) for i in merged["id"]]
    sig_raw = [np.asarray(x, dtype=float) for x in merged[args.signal]]
    judge_raw = [np.asarray(judge[i]["char_scores"], dtype=float) for i in merged["id"]]
    for g, s, j in zip(gold, sig_raw, judge_raw, strict=True):
        if not (len(g) == len(s) == len(j)):
            raise SystemExit("length mismatch between gold / signal / judge char vectors")
    resp_scores = merged[args.resp_signal].to_numpy(dtype=float)
    unigram_resp = np.array([float(np.mean(x)) for x in merged["unigram_freq"]])

    # ---------------- common scale + band: select (val) or apply (frozen)
    if args.band_from:
        fit = np.load(Path(args.band_from) / "rank_fit.npz")
        sig_sorted, judge_sorted = fit["signal"], fit["judge"]
        band = json.loads((Path(args.band_from) / "metrics.json").read_text(encoding="utf-8"))["band"]
        band_mode = f"APPLIED from {args.band_from} (frozen; realized rates reported)"
    else:
        sig_sorted = np.sort(np.concatenate(sig_raw))
        judge_sorted = np.sort(np.concatenate(judge_raw))
        thr = float(np.median(resp_scores))
        thr_u = float(np.median(unigram_resp))
        band = {
            "resp_signal": args.resp_signal,
            "thr": thr,
            "halfwidth": _band_halfwidths(resp_scores, thr, BUDGETS),
            "unigram_thr": thr_u,
            "unigram_halfwidth": _band_halfwidths(unigram_resp, thr_u, BUDGETS),
            "selected_on": ctx.run_id,
        }
        band_mode = "SELECTED on this run (validation only)"
    np.savez_compressed(ctx.run_dir / "rank_fit.npz", signal=sig_sorted, judge=judge_sorted)
    sig_chars = rank_normalize(sig_raw, sig_sorted)
    judge_chars = rank_normalize(judge_raw, judge_sorted)
    ctx.log(f"band: {band_mode}")

    def pooled(scores: list[np.ndarray]) -> float:
        return auroc(np.concatenate(gold), np.concatenate(scores))

    q_signal, q_judge = pooled(sig_chars), pooled(judge_chars)
    pr_signal, pr_judge = mean_response_auroc(gold, sig_chars), mean_response_auroc(gold, judge_chars)
    ctx.log(
        f"floor (signal only): pooled AUROC {q_signal:.4f} / per-response {pr_signal['mean']:.4f}; "
        f"ceiling (judge all): {q_judge:.4f} / {pr_judge['mean']:.4f} (n={pr_judge['n']})"
    )

    # oracle: per-response gain from escalation (on the common scale)
    gain = []
    for g, s, j in zip(gold, sig_chars, judge_chars, strict=True):
        gain.append(0.0 if len(np.unique(g)) < 2 else auroc(g, j) - auroc(g, s))
    gain_arr = np.asarray(gain)
    u_conf = uncertainty_from_threshold(resp_scores, band["thr"])
    u_uni = uncertainty_from_threshold(unigram_resp, band["unigram_thr"])

    rng = np.random.default_rng(args.seed)
    rows = []
    masks: dict[float, dict[str, np.ndarray]] = {}
    for b in BUDGETS:
        if args.band_from:
            m_conf = _apply_band(resp_scores, band["thr"], band["halfwidth"][str(b)])
            m_uni = _apply_band(unigram_resp, band["unigram_thr"], band["unigram_halfwidth"][str(b)])
        else:
            m_conf = select_escalation(u_conf, b, rng)
            m_uni = select_escalation(u_uni, b, rng)
        rand_draws = [random_router(len(gold), b, rng) for _ in range(R_RANDOM)]  # ablation FIRST
        routers = {
            "random": rand_draws[0],
            "unigram": m_uni,
            "confidence": m_conf,
            "oracle": oracle_router(gain_arr, b),
        }
        masks[b] = routers
        for name, mask in routers.items():
            final = cascade_char_scores(sig_chars, judge_chars, mask)
            pr = mean_response_auroc(gold, final)
            row = {
                "budget_target": b,
                "router": name,
                "budget_realized": realized_rate(mask),
                "char_auroc_pooled_rank": pooled(final),
                "resp_mean_auroc": pr["mean"],
                "n_resp_with_both_classes": pr["n"],
            }
            if name == "random":
                row["char_auroc_pooled_rank_mean_over_draws"] = float(np.mean(
                    [pooled(cascade_char_scores(sig_chars, judge_chars, m)) for m in rand_draws]
                ))
                row["n_draws"] = R_RANDOM
            rows.append(row)
        ctx.log(f"budget {b}: " + ", ".join(
            f"{r['router']}={r['char_auroc_pooled_rank']:.4f}@{r['budget_realized']:.2f}"
            for r in rows[-4:]
        ))

    # ---------------- falsifier: confidence vs random at b=0.25 (same masks as the table)
    b = FALSIFIER_BUDGET
    final_conf = cascade_char_scores(sig_chars, judge_chars, masks[b]["confidence"])
    n = len(gold)
    draw_rng = np.random.default_rng(args.seed + 1)
    rand_points = [
        pooled(cascade_char_scores(sig_chars, judge_chars, random_router(n, b, draw_rng)))
        for _ in range(R_RANDOM)
    ]
    point = pooled(final_conf) - float(np.mean(rand_points))
    boot_rng = np.random.default_rng(args.seed + 2)
    diffs, n_degenerate = [], 0
    for _ in range(args.n_boot):  # paired response bootstrap, fresh random mask per draw
        idx = boot_rng.integers(0, n, n)
        final_rand = cascade_char_scores(sig_chars, judge_chars, random_router(n, b, boot_rng))
        y = np.concatenate([gold[i] for i in idx])
        a = np.concatenate([final_conf[i] for i in idx])
        r_ = np.concatenate([final_rand[i] for i in idx])
        try:
            diffs.append(auroc(y, a) - auroc(y, r_))
        except ValueError:
            n_degenerate += 1
    arr = np.asarray(diffs)
    diff = {
        "point": point, "lo": float(np.percentile(arr, 2.5)), "hi": float(np.percentile(arr, 97.5)),
        "n_boot": args.n_boot, "n_degenerate_resamples": n_degenerate, "n_random_draws": R_RANDOM,
        "budget_realized_confidence": realized_rate(masks[b]["confidence"]),
    }
    ctx.log(
        f"FALSIFIER (b={b}): confidence - random pooled-rank AUROC = {diff['point']:.4f} "
        f"[{diff['lo']:.4f}, {diff['hi']:.4f}] — "
        + ("confidence routing BEATS random" if diff["lo"] > 0 else "NO detectable advantage over random")
    )

    pd.DataFrame(rows).to_csv(ctx.run_dir / "cascade_curve.csv", index=False)
    with open(ctx.run_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "n_responses": n,
                "n_excluded_no_judge": len(missing),
                "n_excluded_undefined_resp_z": n_nan_resp,
                "signal": args.signal,
                "resp_signal": args.resp_signal,
                "judge_variant": args.judge_variant,
                "scale": "percentile rank per source; rank_fit.npz holds the frozen references",
                "band_mode": band_mode,
                "band": band,
                "floor_signal": {"pooled_rank_auroc": q_signal, **{f"resp_{k}": v for k, v in pr_signal.items()}},
                "ceiling_judge": {"pooled_rank_auroc": q_judge, **{f"resp_{k}": v for k, v in pr_judge.items()}},
                "confidence_vs_random_b025": diff,
            },
            f,
            indent=2,
        )
    ctx.finish()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
