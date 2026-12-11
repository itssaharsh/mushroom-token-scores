"""T5 — multilingual NLI baseline on VALIDATION (no API cost; CPU compute).

Usage: python scripts/03b_nli.py --seed 0 [--limit 20] [--threads 8]

Fetches + caches Wikipedia references (shared cache with the judge), scores
every validation row with the XNLI cross-encoder (top-k chunk retrieval, see
src/baselines/nli.py), and reports per-language char AUROC / AUPRC / mean
official rho, plus MEASURED wall-clock: NLI inference time and reference
fetch time are timed separately (fetches hit the network only on a cold cache).
Rows without a usable reference are EXCLUDED AND COUNTED, never scored blind.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.baselines.judge import fetch_reference, reference_cache_path
from src.baselines.nli import (
    CHUNK_CHARS,
    MAX_CHUNKS,
    NLI_MODEL_ID,
    NliScorer,
    NoReferenceError,
)
from src.baselines.nli_eval import summarize_rows
from src.common import RunContext
from src.data.load import download, load_df
from src.eval.metrics import char_labels_from_spans, soft_vector


def _cpu_model() -> str:
    try:
        txt = Path("/proc/cpuinfo").read_text(encoding="utf-8")
        m = re.search(r"model name\s*:\s*(.+)", txt)
        return m.group(1).strip() if m else "unknown"
    except OSError:
        return "unknown"


_WAITED = {"s": 0.0}


def _rows_with_refs(df, wait: bool, ctx, poll_s: int = 30):
    """Yield (row, reference). Without wait: (row, None) in shard order, the caller fetches.
    With wait: rows whose reference is cached first, polling the cache; never touches the network."""
    if not wait:
        for _, r in df.iterrows():
            yield r, None
        return
    pending = [r for _, r in df.iterrows()]
    done_marker = reference_cache_path("x").parent / "_PREFETCH_DONE"
    while pending:
        final = done_marker.exists()  # read before the scan, so no file written after it is missed
        still = []
        for r in pending:
            wiki = r["wikipedia_url"] if isinstance(r["wikipedia_url"], str) else None
            path = reference_cache_path(wiki) if wiki else None
            if path is not None and path.exists():
                yield r, path.read_text(encoding="utf-8")
            elif path is None or final:
                yield r, None
            else:
                still.append(r)
        if still and len(still) == len(pending):
            t0 = time.monotonic()
            time.sleep(poll_s)
            _WAITED["s"] += time.monotonic() - t0
        pending = still
    ctx.log(f"waited {_WAITED['s']:.0f}s for references to reach the cache")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--top-k", type=int, default=4)
    ap.add_argument("--run-name", default="t5_nli_val")
    ap.add_argument("--split", default="validation", choices=["validation", "test"])
    ap.add_argument("--device", default="cpu", help="cpu or cuda (scores identical design; timing differs)")
    ap.add_argument("--shard", type=int, default=0, help="score rows shard::n-shards (merge: 03d_nli_merge.py)")
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--wait-for-cache", action="store_true",
                    help="never fetch: score rows as their reference appears in cache/wiki; a reference still absent "
                         "once cache/wiki/_PREFETCH_DONE exists counts as no reference (row excluded, counted)")
    args = ap.parse_args()
    pre = "val" if args.split == "validation" else "test"

    ctx = RunContext(args.run_name, vars(args), seed=args.seed)
    ctx.add_input(download(args.split, config="all"))
    df = load_df(args.split, config="all")
    if args.limit:
        df = df.head(args.limit)
    n_split_rows = len(df)
    df = df.iloc[args.shard::args.n_shards]
    ctx.log(f"shard {args.shard}/{args.n_shards}: {len(df)} of {n_split_rows} rows")

    ctx.log(f"loading NLI model {NLI_MODEL_ID} ({args.device}, {args.threads} threads) ...")
    scorer = NliScorer(threads=args.threads, top_k=args.top_k, device=args.device)

    rows = []
    n_no_ref = 0
    n_pairs_total = 0
    n_refs_truncated = 0
    nli_s = 0.0
    fetch_s = 0.0
    t_start = time.monotonic()
    for i, (r, ref) in enumerate(_rows_with_refs(df, args.wait_for_cache, ctx)):
        if not args.wait_for_cache:
            wiki = r["wikipedia_url"] if isinstance(r["wikipedia_url"], str) else None
            t0 = time.monotonic()
            try:
                ref = fetch_reference(wiki) if wiki else None
            except Exception as e:  # noqa: BLE001 — fetch failure is logged, row excluded below
                ctx.log(f"wiki fetch failed for {r['id']}: {e}")
                ref = None
            fetch_s += time.monotonic() - t0
        text = r["model_output_text"]
        t0 = time.monotonic()
        try:
            chars, resp, stats = scorer.score_response(text, ref)
        except NoReferenceError:
            n_no_ref += 1
            continue
        nli_s += time.monotonic() - t0
        n_pairs_total += int(stats["n_pairs"])
        n_refs_truncated += int(bool(stats["reference_truncated"]))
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
                "n_sentences": int(stats["n_sentences"]),
                "gold": char_labels_from_spans(hard, len(text)),
                "soft": soft_vector(soft, len(text)),
            }
        )
        if (i + 1) % 25 == 0:
            ctx.log(
                f"{i + 1}/{len(df)} rows, {n_pairs_total} NLI pairs, "
                f"nli {nli_s:.0f}s + fetch {fetch_s:.0f}s"
            )
    wall = time.monotonic() - t_start
    ctx.log(
        f"scored {len(rows)} rows ({n_no_ref} excluded: no usable reference); "
        f"{n_pairs_total} pairs; nli {nli_s:.0f}s, fetch {fetch_s:.0f}s, wall {wall:.0f}s; "
        f"{scorer.n_long_hypotheses} hypotheses truncated; {n_refs_truncated} references truncated"
    )

    summary = summarize_rows(rows, args.n_boot, args.seed)
    for s_ in summary:
        ctx.log(f"{s_['lang']}: n={s_['n']} auroc={s_['auroc']}")
    pd.DataFrame(summary).to_csv(ctx.run_dir / f"{pre}_nli_table.csv", index=False)
    with open(ctx.run_dir / "cost.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "model": NLI_MODEL_ID, "device": args.device, "cpu_model": _cpu_model(),
                "gpu_model": (__import__("torch").cuda.get_device_name(0)
                              if args.device.startswith("cuda") else None),
                "torch_threads": args.threads,
                "design": {"top_k_chunks": args.top_k, "chunk_chars": CHUNK_CHARS,
                           "max_chunks": MAX_CHUNKS, "max_length_tokens": scorer.max_length},
                "n_rows_scored": len(rows), "n_rows_excluded_no_reference": n_no_ref,
                "n_nli_pairs": n_pairs_total,
                "n_hypotheses_truncated": scorer.n_long_hypotheses,
                "n_references_truncated": n_refs_truncated,
                "nli_inference_s": nli_s, "reference_fetch_s": fetch_s, "wall_clock_s": wall,
                "cache_wait_s": _WAITED["s"], "wait_for_cache": args.wait_for_cache,
                "nli_s_per_pair": nli_s / max(1, n_pairs_total),
                "nli_s_per_response": nli_s / max(1, len(rows)),
                "extra_model_calls_per_response": n_pairs_total / max(1, len(rows)),
                "shard": args.shard, "n_shards": args.n_shards, "n_split_rows": n_split_rows,
                "usd": 0.0, "note": f"{args.device} inference; zero API cost; fetch time excluded from nli_*",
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
