"""T0 — the blocking V0 data audit.

Usage: python scripts/00_audit.py --seed 0

Downloads Mu-SHROOM, answers every checkbox in 01-GUARDRAILS.md §3 empirically,
writes results/v0_data_audit/, and exits non-zero if the logits class cannot
be determined.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.common import RunContext
from src.data import audit as A
from src.data.load import SPLITS, download, load_df, parquet_path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-name", default="v0_data_audit")
    args = ap.parse_args()

    ctx = RunContext(args.run_name, vars(args), seed=args.seed)
    ctx.log(f"run_id={ctx.run_id}")

    dfs = {}
    for split in SPLITS:
        path = download(split, config="all")
        ctx.add_input(path)
        dfs[split] = load_df(split, config="all")
        ctx.log(f"loaded {split}: {len(dfs[split])} rows from {path}")

    report: dict = {}

    ctx.log("auditing field names and types ...")
    report["fields"] = A.audit_fields(dfs)

    ctx.log("auditing model_output_logits semantics ...")
    report["logits"] = A.audit_logits(dfs)
    ctx.log(f"LOGITS VERDICT: {report['logits']['verdict']}")

    ctx.log("auditing logits semantics per model_id ...")
    report["logits_per_model"] = A.audit_logits_per_model(dfs)

    ctx.log("auditing len(tokens) == len(logits) ...")
    report["len_match"] = A.audit_len_match(dfs)

    ctx.log("auditing off-by-one distribution ...")
    report["offbyone"] = A.audit_offbyone(dfs)

    ctx.log("auditing logits-to-token alignment via shared prefixes ...")
    report["prefix_alignment"] = A.audit_prefix_alignment(dfs)
    ctx.log(f"PREFIX ALIGNMENT: {report['prefix_alignment']['conclusion']}")

    ctx.log("auditing token concatenation vs model_output_text ...")
    report["concat"] = A.audit_concat(dfs)

    ctx.log("auditing coverage by lang x model_id ...")
    coverage = A.audit_coverage(dfs)
    coverage.to_csv(ctx.run_dir / "coverage_by_lang_model.csv", index=False)
    report["coverage_summary"] = {
        "by_split": {
            split: {
                "frac_logits_present_overall": float(
                    (g["frac_logits_present"] * g["n"]).sum() / g["n"].sum()
                )
            }
            for split, g in coverage.groupby("split")
            if g["frac_logits_present"].notna().all()
        }
    }

    ctx.log("auditing label schemas ...")
    report["labels_schema"] = A.audit_labels_schema(dfs)

    ctx.log("auditing char-vs-byte offsets ...")
    report["offsets"] = A.audit_offsets(dfs)

    ctx.log("auditing row counts vs claims ...")
    report["row_counts"] = A.audit_row_counts(dfs)

    with open(ctx.run_dir / "audit.json", "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=str)
    ctx.log(f"wrote {ctx.run_dir / 'audit.json'}")

    verdict = report["logits"]["verdict"]
    ctx.finish()
    if verdict.startswith(("UNDETERMINED", "AMBIGUOUS")):
        ctx.log("AUDIT GATE FAILED: logits class undetermined")
        return 1
    ctx.log("AUDIT GATE PASSED (logits class determined)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
