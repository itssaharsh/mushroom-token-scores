"""Merge NLI shard runs (scripts/03b_nli.py --shard k --n-shards n) into one run.

Usage: python scripts/03d_nli_merge.py --split test --shard-runs results/t7_nli_test_s0 ... --seed 0

Checks before writing anything: one design across shards, n_shards consistent,
every shard index present exactly once, row ids disjoint, and every split row
either scored or excluded-and-counted (no row lost). Timings are summed over
shards (CPU-seconds); wall_clock_s is the slowest shard (they ran concurrently).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.baselines.nli import sentence_spans
from src.baselines.nli_eval import summarize_rows
from src.common import RunContext
from src.data.load import download, load_df
from src.eval.metrics import char_labels_from_spans, soft_vector


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard-runs", nargs="+", required=True)
    ap.add_argument("--split", default="test", choices=["validation", "test"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--run-name", default="t7_nli_test")
    args = ap.parse_args()

    dirs = [Path(d) for d in args.shard_runs]
    costs = [json.loads((d / "cost.json").read_text(encoding="utf-8")) for d in dirs]
    n = {c["n_shards"] for c in costs}
    if len(n) != 1 or sorted(c["shard"] for c in costs) != list(range(n.pop())):
        raise SystemExit("shard set incomplete or inconsistent")
    if len({json.dumps(c["design"], sort_keys=True) for c in costs}) != 1:
        raise SystemExit("shards ran with different scorer designs")
    if len({c["model"] for c in costs}) != 1:
        raise SystemExit("shards ran with different NLI models")

    ctx = RunContext(args.run_name, vars(args), seed=args.seed)
    for d in dirs:
        ctx.add_input(d / "predictions.npz")
        ctx.add_input(d / "cost.json")
    ctx.add_input(download(args.split, config="all"))
    df = load_df(args.split, config="all")
    df["lang"] = df["lang"].str.upper()
    by_id = {str(r["id"]): r for _, r in df.iterrows()}

    rows, seen = [], set()
    for d in dirs:
        npz = np.load(d / "predictions.npz")
        for rid, resp in zip(npz["ids"], npz["resp"], strict=True):
            rid = str(rid)
            if rid in seen:
                raise SystemExit(f"row {rid} scored in two shards")
            seen.add(rid)
            r = by_id[rid]
            text = r["model_output_text"]
            hard = [tuple(int(x) for x in s) for s in r["hard_labels"]]
            soft = [{"start": int(x["start"]), "end": int(x["end"]), "prob": float(x["prob"])}
                    for x in r["soft_labels"]]
            rows.append({"id": rid, "lang": str(r["lang"]), "char_scores": npz[f"chars_{rid}"],
                         "resp_score": float(resp), "n_sentences": len(sentence_spans(text)),
                         "gold": char_labels_from_spans(hard, len(text)),
                         "soft": soft_vector(soft, len(text))})
    n_excl = sum(int(c["n_rows_excluded_no_reference"]) for c in costs)
    if len(rows) + n_excl != len(df):
        raise SystemExit(f"rows lost: {len(rows)} scored + {n_excl} excluded != {len(df)}")
    ctx.log(f"merged {len(dirs)} shards: {len(rows)} rows scored, {n_excl} excluded (no reference)")

    summary = summarize_rows(rows, args.n_boot, args.seed)
    for s_ in summary:
        ctx.log(f"{s_['lang']}: n={s_['n']} auroc={s_['auroc']}")
    pre = "val" if args.split == "validation" else "test"
    pd.DataFrame(summary).to_csv(ctx.run_dir / f"{pre}_nli_table.csv", index=False)
    tot = lambda k: float(sum(float(c[k]) for c in costs))  # noqa: E731
    pairs = int(tot("n_nli_pairs"))
    cost = {
        "model": costs[0]["model"], "design": costs[0]["design"],
        "shards": [{"run": d.name, **{k: c[k] for k in ("shard", "device", "cpu_model",
                    "torch_threads", "n_rows_scored", "nli_inference_s", "wall_clock_s")}}
                   for d, c in zip(dirs, costs, strict=True)],
        "n_rows_scored": len(rows), "n_rows_excluded_no_reference": n_excl,
        "n_nli_pairs": pairs,
        "n_hypotheses_truncated": int(tot("n_hypotheses_truncated")),
        "n_references_truncated": int(tot("n_references_truncated")),
        "nli_inference_s": tot("nli_inference_s"),
        "reference_fetch_s": tot("reference_fetch_s"),
        "wall_clock_s": max(float(c["wall_clock_s"]) for c in costs),
        "nli_s_per_pair": tot("nli_inference_s") / max(1, pairs),
        "nli_s_per_response": tot("nli_inference_s") / max(1, len(rows)),
        "extra_model_calls_per_response": pairs / max(1, len(rows)),
        "usd": 0.0,
        "note": "sharded run; nli_* are CPU-seconds summed over shards on heterogeneous machines "
                "(see shards); the cost axis uses the validation measurement",
    }
    with open(ctx.run_dir / "cost.json", "w", encoding="utf-8") as f:
        json.dump(cost, f, indent=2)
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
