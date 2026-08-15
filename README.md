# Cost-Calibrated Hallucination Detection

Do token log-probabilities — already produced during generation, free — detect hallucinations well enough to skip the LLM-judge call? And if not entirely, what exactly does each rupee of judge budget buy?

**Status (2026-08-15):** stages T0–T4 built and run; T5/T6 code complete, awaiting the
budget-gated judge run. See "Stage status" below.

⚠️ **Keep this repository private** until the patent decision gate in [prompts/06-PATENT.md](prompts/06-PATENT.md) §6 is cleared. A public repo is a public disclosure and can destroy patent novelty in India.

## Start here

| File | Purpose |
|---|---|
| [CLAUDE.md](CLAUDE.md) | Project constitution — read every session |
| [prompts/01-GUARDRAILS.md](prompts/01-GUARDRAILS.md) | Anti-hallucination rules. Non-negotiable |
| [prompts/00-CHARTER.md](prompts/00-CHARTER.md) | Scope, pre-registered hypotheses, definition of done |
| [prompts/02-PRIOR-ART.md](prompts/02-PRIOR-ART.md) | Verified literature map + novelty positioning |
| [prompts/03-PROTOCOL.md](prompts/03-PROTOCOL.md) | Experimental design |
| [prompts/04-IMPLEMENTATION.md](prompts/04-IMPLEMENTATION.md) | Code architecture |
| [prompts/05-PAPER.md](prompts/05-PAPER.md) | Paper plan and venues |
| [prompts/06-PATENT.md](prompts/06-PATENT.md) | Patent reality check |
| [prompts/07-TASK-PROMPTS.md](prompts/07-TASK-PROMPTS.md) | Stage-by-stage prompts (T0–T9) |
| [refs/verified-sources.md](refs/verified-sources.md) | Citation ledger |
| [claims/ledger.md](claims/ledger.md) | Claim ledger |

## Stage status

| Stage | State | Evidence |
|---|---|---|
| T0 data audit | ✅ done | `results/v0_data_audit_r2/report.md` — logits are per-token scalars, RAW unnormalized for 35/38 models; offsets are char indices; entropy dropped (charter §8 amendment) |
| T1 alignment | ✅ done | `results/t1_alignment_r2/` — 99.3% rows align OK; golden-file test of 20 hand-checked rows |
| T2 annotator ceiling | ✅ done | `results/t2_ceiling_r3/ceiling.csv` — incl. the crowd-annotator padding fix |
| T3 metrics | ✅ done | parity with official scorer to 1e-6 (`tests/test_metrics_parity.py`) |
| T4 free signals (val) | ✅ run | `results/t4_signals_val/` — AUROC / Δ-vs-unigram / residualized, per language, with CIs |
| T5 judge baseline | code ready | `scripts/03_baselines.py --i-understand-cost` — **spends API budget; run deliberately** |
| T5 NLI baseline | code ready | `scripts/03b_nli.py` — CPU only, no API cost |
| T6 cascade | code ready | `scripts/04_cascade.py` — needs T5 judge outputs |
| T7 single test run | **frozen until T5/T6 done** | hypotheses in charter §3; do not touch test |

## Environment

```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest          # 88 tests
.venv/bin/python -m ruff check src scripts tests && .venv/bin/python -m mypy
```

Every script: `python scripts/XX.py --seed 0`; results land in an immutable
`results/<run_id>/` with `manifest.json` (git SHA, seed, input hashes).

Dataset: [Helsinki-NLP/mu-shroom](https://huggingface.co/datasets/Helsinki-NLP/mu-shroom) (CC-BY-4.0), auto-downloaded to `data/` on first run.
