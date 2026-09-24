"""T5 — score the validation rows a previous NLI run could not (reference fetch
failed transiently) and write a MERGED run directory.

Usage: python scripts/03c_nli_fill.py --base-run results/t5_nli_val_r2 --seed 0

Why this exists (2026-09-24): the first full validation run (`t5_nli_val_r2`)
lost the last six Chinese rows to a DNS outage on the run machine ("Temporary
failure in name resolution"), which the fetcher reports as a missing reference;
those rows were excluded and counted, as designed. Re-running the whole
comparator costs ~4.6 CPU-hours, so this script scores ONLY the rows absent
from the base run, with the identical scorer configuration recorded in the base
run's cost.json, and writes a new run directory whose cost.json carries both
components separately (base timings are copied, fill timings measured here).
Nothing in the base run directory is modified. Rows that still have no
fetchable reference stay excluded and counted.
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
from src.baselines.nli import NLI_MODEL_ID, NliScorer, NoReferenceError, sentence_spans
from src.baselines.nli_eval import summarize_rows
from src.common import RunContext
from src.data.load import download, load_df
from src.eval.metrics import char_labels_from_spans, soft_vector


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-run", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--run-name", default="t5_nli_val")
    args = ap.parse_args()

    base = Path(args.base_run)
    base_cost = json.loads((base / "cost.json").read_text(encoding="utf-8"))
    design = base_cost["design"]
    ctx = RunContext(args.run_name, vars(args), seed=args.seed)
    ctx.add_input(base / "predictions.npz")
    ctx.add_input(base / "cost.json")
    ctx.add_input(download("validation", config="all"))
    df = load_df("validation", config="all")
    df["lang"] = df["lang"].str.upper()
    by_id = {str(r["id"]): r for _, r in df.iterrows()}

    npz = np.load(base / "predictions.npz")
    base_ids = [str(i) for i in npz["ids"]]
    base_resp = {str(i): float(v) for i, v in zip(npz["ids"], npz["resp"], strict=True)}
    ctx.log(f"base run {base.name}: {len(base_ids)} rows scored; design {design}")

    def make_row(rid: str, chars: np.ndarray, resp: float) -> dict:
        r = by_id[rid]
        text = r["model_output_text"]
        hard = [tuple(int(x) for x in s) for s in r["hard_labels"]]
        soft = [{"start": int(d["start"]), "end": int(d["end"]), "prob": float(d["prob"])}
                for d in r["soft_labels"]]
        return {
            "id": rid, "lang": str(r["lang"]), "char_scores": chars, "resp_score": resp,
            "n_sentences": len(sentence_spans(text)),
            "gold": char_labels_from_spans(hard, len(text)),
            "soft": soft_vector(soft, len(text)),
        }

    rows = [make_row(rid, npz[f"chars_{rid}"], base_resp[rid]) for rid in base_ids]

    missing = [str(rid) for rid in df["id"] if str(rid) not in base_resp]
    ctx.log(f"rows absent from base run: {len(missing)} ({', '.join(missing)})")
    scorer = NliScorer(threads=int(base_cost["torch_threads"]), top_k=int(design["top_k_chunks"]))
    assert scorer.max_length == int(design["max_length_tokens"]), "scorer config drifted from base run"
    n_filled, n_still_missing, n_pairs, n_ref_trunc = 0, 0, 0, 0
    nli_s = fetch_s = 0.0
    filled_ids = []
    for rid in missing:
        r = by_id[rid]
        wiki = r["wikipedia_url"] if isinstance(r["wikipedia_url"], str) else None
        t0 = time.monotonic()
        try:
            ref = fetch_reference(wiki) if wiki else None
        except Exception as e:  # noqa: BLE001
            ctx.log(f"wiki fetch failed for {rid}: {e}")
            ref = None
        fetch_s += time.monotonic() - t0
        t0 = time.monotonic()
        try:
            chars, resp, stats = scorer.score_response(r["model_output_text"], ref)
        except NoReferenceError:
            n_still_missing += 1
            ctx.log(f"{rid}: still no usable reference — excluded and counted")
            continue
        nli_s += time.monotonic() - t0
        n_pairs += int(stats["n_pairs"])
        n_ref_trunc += int(bool(stats["reference_truncated"]))
        rows.append(make_row(rid, chars, resp))
        filled_ids.append(rid)
        n_filled += 1
        ctx.log(f"{rid}: scored ({stats['n_pairs']} pairs)")

    summary = summarize_rows(rows, args.n_boot, args.seed)
    for s in summary:
        ctx.log(f"{s['lang']}: n={s['n']} auroc={s['auroc']}")
    pd.DataFrame(summary).to_csv(ctx.run_dir / "val_nli_table.csv", index=False)

    total_pairs = int(base_cost["n_nli_pairs"]) + n_pairs
    total_nli_s = float(base_cost["nli_inference_s"]) + nli_s
    cost = {
        **{k: v for k, v in base_cost.items() if k not in ("note",)},
        "base_run": base.name,
        "fill": {
            "n_rows_filled": n_filled, "filled_ids": filled_ids,
            "n_rows_still_missing": n_still_missing,
            "n_nli_pairs": n_pairs, "nli_inference_s": nli_s, "reference_fetch_s": fetch_s,
            "n_references_truncated": n_ref_trunc,
            "n_hypotheses_truncated": scorer.n_long_hypotheses,
        },
        "n_rows_scored": len(rows),
        "n_rows_excluded_no_reference": n_still_missing,
        "n_nli_pairs": total_pairs,
        "n_hypotheses_truncated": int(base_cost["n_hypotheses_truncated"]) + scorer.n_long_hypotheses,
        "n_references_truncated": int(base_cost["n_references_truncated"]) + n_ref_trunc,
        "nli_inference_s": total_nli_s,
        "reference_fetch_s": float(base_cost["reference_fetch_s"]) + fetch_s,
        "wall_clock_s": None,
        "nli_s_per_pair": total_nli_s / max(1, total_pairs),
        "nli_s_per_response": total_nli_s / max(1, len(rows)),
        "extra_model_calls_per_response": total_pairs / max(1, len(rows)),
        "usd": 0.0,
        "note": (
            f"merged run: {base.name} (all rows it scored, timings copied) + this fill of "
            f"{n_filled} rows (timings measured here); local CPU inference; zero API cost; "
            "fetch time excluded from nli_*; wall_clock_s undefined for a merged run"
        ),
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
    ctx.log(
        f"merged: {len(rows)} rows ({n_filled} filled, {n_still_missing} still excluded); "
        f"model {NLI_MODEL_ID}"
    )
    ctx.finish()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
