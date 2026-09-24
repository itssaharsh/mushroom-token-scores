# Cost-Calibrated Hallucination Detection

Do token log-probabilities — already produced during generation, free — detect hallucinations well enough to skip the LLM-judge call? And if not entirely, what exactly does each rupee of judge budget buy?

**Status (2026-09-23):** stages T0–T4 re-run after a five-review bug hunt; NLI comparator run on
validation; paper draft built from generated numbers; judge/cascade blocked on an API credential.
See "Stage status" below.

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
| T0 data audit | ✅ done (r3) | `results/v0_data_audit_r3/report.md` — per-token scalars; RAW logits for 44/47 (model, language) runs, true logprobs for 3 runs (all Swedish), Poro-34B mixed; offsets are char indices; entropy dropped (charter §8) |
| T1 alignment | ✅ done (r3) | `results/t1_alignment_r3/report.md` — 98.56% rows align OK; owner-tracking UTF-8 decoder; all 100 CA test rows stringified and unwrapped; golden-file test of 20 rows |
| T2 annotator ceiling | ✅ done (r5) | `results/t2_ceiling_r5/ceiling.csv` — annotator-set reconstruction (ES validation gold came from a 3-of-6 subset), boundary trimming |
| T3 metrics | ✅ done | parity with official scorer to 1e-6 (`tests/test_metrics_parity.py`) |
| T4 free signals (val) | ✅ run (r2) | `results/t4_signals_val_r2/` (+ `t4_resp_by_lang_r2`, `t4_fertility_val_r2`, `t4_fig_confound_r3`, `t4_fig_fertility`) — H5 preliminary FAILS; position prior beats every token-score signal |
| T5 NLI baseline | ✅ done (r3 = r2 + fill, full validation) | `results/t5_nli_val_r3/` — macro char-AUROC 0.589 over 10 languages, 41.6 s/response on CPU (top-k chunk retrieval design, `src/baselines/nli.py`) |
| T5 judge baseline | **blocked: needs API credential** | `scripts/03_baselines.py --i-understand-cost` — spends API budget; run deliberately |
| T6 cascade | code ready, reviewed, frozen-band mechanism | `scripts/04_cascade.py` — needs T5 judge outputs; `--band-from` for the test run |
| T7 single test run | **frozen until T5/T6 done** | hypotheses in charter §3; do not touch test |
| T8 red team | ✅ done | `claims/redteam-2026-09-23.md`, `claims/corrections.md` |
| T9 paper | draft built | `paper/main.tex` (IEEEtran); `paper/build.sh` regenerates every table and prose number from `results/` |

**Review trail (2026-09-23):** five fresh-context code reviews (one per module) found bugs that changed
reported numbers; all fixed with regression tests (`tests/test_review_fixes.py`) and logged in
`claims/corrections.md`. Re-run before reading any number from an `_r1` directory.

## Environment

```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest          # 114 tests
.venv/bin/python -m ruff check src scripts tests && .venv/bin/python -m mypy
```

Every script: `python scripts/XX.py --seed 0`; results land in an immutable
`results/<run_id>/` with `manifest.json` (git SHA, seed, input hashes).

Dataset: [Helsinki-NLP/mu-shroom](https://huggingface.co/datasets/Helsinki-NLP/mu-shroom) (CC-BY-4.0), auto-downloaded to `data/` on first run.
