"""T5 — LLM-judge baseline (validation; --split test for the single T7 run), with measured cost.

SPENDS REAL MONEY. Guarded twice: requires --i-understand-cost, and an
available Anthropic credential. Responses are disk-cached (cache/judge/), so
re-runs are free.

Usage:
  python scripts/03_baselines.py --seed 0 --limit 20 --i-understand-cost   # smoke
  python scripts/03_baselines.py --seed 0 --i-understand-cost              # full val
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.baselines.judge import (
    BATCH_DISCOUNT,
    DEFAULT_MODEL,
    MAX_REFERENCE_CHARS,
    PRICES,
    PRICES_DATE,
    batch_fill_cache,
    build_request,
    fetch_reference,
    judge_record,
)
from src.common import RunContext
from src.data.load import download, load_df
from src.eval.metrics import auprc, auroc, char_labels_from_spans, iou_chars

CONF_WEIGHT = {"low": 0.4, "medium": 0.7, "high": 1.0}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default=DEFAULT_MODEL, choices=sorted(PRICES))
    ap.add_argument("--variants", nargs="+", default=["direct", "decompose"])
    ap.add_argument("--limit", type=int, default=None, help="first N rows (smoke test)")
    ap.add_argument("--i-understand-cost", action="store_true")
    ap.add_argument("--run-name", default="t5_judge_val")
    ap.add_argument("--split", default="validation", choices=["validation", "test"])
    ap.add_argument("--batch", action="store_true",
                    help="send uncached calls through the Message Batches API (50%% price)")
    ap.add_argument("--max-usd", type=float, default=None,
                    help="hard spend cap for THIS run's uncached calls")
    ap.add_argument("--assume-usd-per-call", type=float, default=None,
                    help="batch cost basis per call when nothing is cached yet (e.g. the validation mean)")
    args = ap.parse_args()

    if not args.i_understand_cost:
        print("Refusing to spend API budget without --i-understand-cost.", file=sys.stderr)
        return 2

    import anthropic

    client = anthropic.Anthropic(max_retries=5)  # env key or `ant auth login` profile
    spent_new = 0.0  # USD of calls made by THIS run (cache hits excluded)

    ctx = RunContext(args.run_name, vars(args), seed=args.seed)
    ctx.add_input(download(args.split, config="all"))
    df = load_df(args.split, config="all")
    if args.limit:
        df = df.head(args.limit)
    ctx.log(f"judging {len(df)} {args.split} rows, model={args.model}, variants={args.variants}")

    if args.batch:
        reqs, cached_usd = [], []
        price = PRICES[args.model]
        for _, r in df.iterrows():
            wiki = r["wikipedia_url"] if isinstance(r["wikipedia_url"], str) else None
            try:
                ref = fetch_reference(wiki) if wiki else None
            except Exception:
                ref = None  # the main loop logs and counts this row
            if ref is None:
                continue
            for variant in args.variants:
                params, cpath, _ = build_request(
                    model=args.model, variant=variant, record_id=str(r["id"]),
                    question=str(r["model_input"]), answer=r["model_output_text"],
                    lang=str(r["lang"]).upper(), wiki_url=wiki, reference=ref,
                )
                reqs.append((params, cpath))
                if cpath.exists():
                    d = json.loads(cpath.read_text(encoding="utf-8"))
                    cached_usd.append((d["prompt_tokens"] * price["input"]
                                       + d["completion_tokens"] * price["output"]) / 1e6)
        n_todo = sum(not c.exists() for _, c in reqs)
        guess = None
        if n_todo and args.max_usd is not None:
            if cached_usd:
                guess = float(np.mean(cached_usd)) * BATCH_DISCOUNT
            elif args.assume_usd_per_call is not None:
                guess = args.assume_usd_per_call
            else:
                ctx.log("refusing batch: no cost basis; run a --limit smoke test or pass --assume-usd-per-call")
                return 3
            ctx.log(f"batch projection: {n_todo} calls x ${guess:.5f} = ${n_todo * guess:.2f} "
                    f"(cap ${args.max_usd:.2f}; chunked, hard stop at cap)")
        info = batch_fill_cache(client, reqs, log=ctx.log, chunk=400 if args.max_usd else 5000,
                                max_usd=args.max_usd, usd_per_call_guess=guess)
        ctx.log(f"batch pre-pass: {info}")
        spent_new = info["usd"]
        if info["not_sent_cap"] and args.max_usd is not None:
            spent_new = args.max_usd  # cap reached: no synchronous top-up at full price
        with open(ctx.run_dir / "batch_info.json", "w") as f:
            json.dump(info, f, indent=2)
    ctx.log(
        "self-preference confound note: generators are open-weight HF models "
        "(Llama/Qwen/Mistral/...), judge is a Claude model — no family overlap."
    )

    rows = []
    cost: dict = {"model": args.model, "prices_usd_per_mtok": PRICES[args.model],
                  "price_date": PRICES_DATE, "calls": 0, "cached_calls": 0,
                  "prompt_tokens": 0, "completion_tokens": 0, "usd": 0.0, "wall_s": 0.0,
                  "max_reference_chars": MAX_REFERENCE_CHARS, "n_references_truncated": 0,
                  "stop_reasons": {}, "n_parse_failures": 0, "batch_calls": 0,
                  "batch_discount": BATCH_DISCOUNT}
    n_no_ref = 0
    for _, r in df.iterrows():
        text = r["model_output_text"]
        wiki = r["wikipedia_url"] if isinstance(r["wikipedia_url"], str) else None
        try:
            ref = fetch_reference(wiki) if wiki else None
        except Exception as e:  # fetch failure: judged without reference, logged
            ctx.log(f"wiki fetch failed for {r['id']}: {e}")
            ref = None
        if ref is None:
            # 03-PROTOCOL.md §1: comparators run on IDENTICAL data. The NLI
            # baseline cannot score a row without a reference, so neither
            # does the judge (and judging from parametric memory would not be
            # the reference-grounded task). Excluded and counted.
            n_no_ref += 1
            continue
        gold = char_labels_from_spans(
            [tuple(int(x) for x in s) for s in r["hard_labels"]], len(text)
        )
        for variant in args.variants:
            if args.max_usd is not None and spent_new >= args.max_usd:
                ctx.log(f"STOP: --max-usd {args.max_usd} reached; remaining calls not made")
                cost["stopped_at_cap"] = True
                break
            res = judge_record(
                client=client, model=args.model, variant=variant,
                record_id=str(r["id"]), question=str(r["model_input"]),
                answer=text, lang=str(r["lang"]).upper(), wiki_url=wiki, reference=ref,
            )
            score = np.zeros(len(text))
            for (s, e), conf in zip(res.spans, res.confidences, strict=True):
                score[s:e] = np.maximum(score[s:e], CONF_WEIGHT.get(conf, 1.0))
            cost["n_references_truncated"] += int(res.reference_truncated)
            cost["stop_reasons"][str(res.stop_reason)] = cost["stop_reasons"].get(str(res.stop_reason), 0) + 1
            cost["n_parse_failures"] += int(bool(res.raw.get("parse_error")))
            rows.append(
                {
                    "id": str(r["id"]), "lang": str(r["lang"]).upper(),
                    "variant": variant,
                    "iou": iou_chars(
                        [tuple(int(x) for x in s) for s in r["hard_labels"]],
                        res.spans,
                    ),
                    "char_scores": score.tolist(),
                    "gold": gold.tolist(),
                    "n_quotes": res.n_quotes,
                    "n_locate_failures": res.n_locate_failures,
                    "stop_reason": res.stop_reason,
                    "parse_error": res.raw.get("parse_error"),
                    "reference_truncated": res.reference_truncated,
                    "usd": res.usd, "latency_s": res.latency_s, "cached": res.cached,
                }
            )
            if not res.cached:
                spent_new += res.usd
            cost["calls"] += 1
            cost["cached_calls"] += int(res.cached)
            cost["batch_calls"] += int(bool(res.raw.get("batch")))
            cost["prompt_tokens"] += res.prompt_tokens
            cost["completion_tokens"] += res.completion_tokens
            cost["usd"] += res.usd
            cost["wall_s"] += 0.0 if res.cached else (res.latency_s or 0.0)
        if cost["calls"] % 50 == 0:
            ctx.log(f"{cost['calls']} calls, ${cost['usd']:.2f} so far")

    with open(ctx.run_dir / "cost.json", "w") as f:
        json.dump({**cost, "n_rows_without_reference": n_no_ref}, f, indent=2)
    with open(ctx.run_dir / "predictions.json", "w") as f:
        json.dump(rows, f)

    # summary per variant per lang
    summary = []
    import pandas as pd

    pdf = pd.DataFrame([{k: v for k, v in r.items() if k not in ("char_scores", "gold")} for r in rows])
    for (variant, lang), g in pdf.groupby(["variant", "lang"]):
        sub = [r for r in rows if r["variant"] == variant and r["lang"] == lang]
        y = np.concatenate([np.array(r["gold"]) for r in sub])
        s = np.concatenate([np.array(r["char_scores"]) for r in sub])
        try:
            roc = auroc(y, s)
            ap_, prev = auprc(y, s)
        except ValueError:
            roc, ap_, prev = None, None, float(y.mean())
        summary.append(
            {"variant": variant, "lang": lang, "n": len(sub),
             "mean_iou": float(g["iou"].mean()), "char_auroc": roc,
             "char_auprc": ap_, "prevalence": prev,
             "locate_failures": int(g["n_locate_failures"].sum()),
             "usd": float(g["usd"].sum())}
        )
    pd.DataFrame(summary).to_csv(ctx.run_dir / f"{'val' if args.split == 'validation' else 'test'}_judge_table.csv", index=False)
    ctx.log(f"TOTAL: {cost['calls']} calls ({cost['cached_calls']} cached), "
            f"${cost['usd']:.2f}, {cost['prompt_tokens']} in / {cost['completion_tokens']} out tokens")
    ctx.finish()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
