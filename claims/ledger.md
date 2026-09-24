# Claim ledger

Every claim destined for the paper abstract, introduction, or patent application gets a row.
Rules: [../prompts/01-GUARDRAILS.md](../prompts/01-GUARDRAILS.md) §6.

A claim with no **falsifier** is not a scientific claim — rewrite it until it has one.
Before any submission, every row must be `[MEASURED]` or `[CITED]`, or the claim is cut.

| # | Claim | Tier | Evidence (run_id / ref key) | Falsifier | Status |
|---|---|---|---|---|---|
| 1 | Mu-SHROOM provides per-token scalar scores (raw chosen-token logits for 44/47 (model, language) runs, true logprobs for 3 runs — all Swedish; one model mixed; 100% row coverage) enabling zero-extra-call detection; full distributions are NOT provided, so entropy is not computable from the shipped data | `[MEASURED]` | `results/v0_data_audit_r3/` (corrects the r2 per-model wording, `corrections.md` #1) | Logits absent, or present for too few runs to support the claim | ✅ resolved at T0 (charter §8 amendments 2026-08-15, 2026-09-23) |
| 2 | Best free logprob signal reaches char-level AUROC ≥ 0.70 (mean over 14 langs) | `[PENDING]` | val preliminary: `results/t4_signals_val_r2/` (best Tier-2 macro ≈ 0.54 on val — on track to fail) | AUROC < 0.70 | H1 — outcome at T7 |
| 3 | Gap between best free signal and a well-prompted LLM judge is ≤ 0.10 AUROC | `[PENDING]` | — | gap > 0.10 | H2 |
| 4 | Cascade at 25% judge budget retains ≥ 90% of the full-judge gain | `[PENDING]` | — | retains < 90% | H3 |
| 5 | Per-language AUROC correlates negatively with tokenizer fertility (ρ ≤ −0.4) | `[PENDING]` | — | ρ > −0.4 or not significant | H4 |
| 6 | Logprob signal beats a token-frequency-only baseline by ≥ 0.05 AUROC | `[PENDING]` | val preliminary: `results/t4_signals_val_r2/` (macro Δ ≈ −0.01; CI > 0 in one language only — on track to FAIL; pre-registered negative-result path applies) | gap < 0.05 | **H5 — load-bearing; outcome at T7** |
| 7 | Confidence routing beats random routing at equal judge budget | `[PENDING]` | — | CI on the difference includes 0 | **Patent-critical** |
| 8 | The Mu-SHROOM winning system used no token probabilities and reached mean IoU ≈ 0.565 | `[CITED]` | `ucsc` | Their paper says otherwise on re-read | ✅ |
| 9 | Uncertainty-based approaches were a minority at Mu-SHROOM; RAG approaches scored statistically higher | `[CITED]` | `mushroom-overview` | — | ✅ |
| 10 | PsiloQA already benchmarks UQ vs LLM-tagging vs encoders at span level across 14 languages | `[CITED]` (secondary) | `psiloqa` | Full-paper read shows a narrower scope | ⚠️ upgrade to PRIMARY before publishing |

| 11 | The signal Mu-SHROOM distributes as its white-box byproduct (raw chosen-token logits) detects hallucination spans at near-chance levels on validation; relative char position alone is a stronger zero-cost prior | `[MEASURED]` (validation) | `results/t4_signals_val_r2/` | Test-set numbers contradict the validation pattern | headline claim of the draft; confirm at T7 |
| 12 | The Spanish validation gold was aggregated from a 3-annotator subset of the 6 listed annotators; the ES validation ceiling is LOO IoU ≈ 0.44, not ≈ 0.52 | `[MEASURED]` | `results/t2_ceiling_r5/` (39/50 rows reconstructed from a subset; mismatch ≤ 5% on 49/50) | A listed-6 aggregate reproduces the official soft labels on most ES rows | ✅ (corrections.md #3) |
| 13 | In Swedish, the only language whose shipped scores are true log-probabilities, the token-score signals are also near chance | `[MEASURED]` (validation) | `results/t4_signals_val_r2/` (SV rows; audit r3 for the logprob classification) | SV token-score AUROC CI wholly above 0.6 | supports row 11 |
| 14 | Confound residualization (frequency, content-word, position, token length) does not reveal a hidden hallucination-specific component in the token scores | `[MEASURED]` (validation) | `results/t4_signals_val_r2/val_resid_table.csv` | Residualized macro AUROC ≥ 0.60 for any Tier-2 signal | supports row 11; NER feature `[PENDING]` |
| 15 | A multilingual NLI cross-encoder comparator (mDeBERTa XNLI, top-4 lexically retrieved 600-char reference chunks per sentence), run on the validation rows with a fetchable reference, reaches macro char-AUROC 0.589 over 10 languages at 41.6 s/response on CPU (zero API cost) | `[MEASURED]` (validation) | `results/t5_nli_val_r3/` (merged; base `t5_nli_val_r2`) | A stronger NLI configuration on the same rows changes the ordering vs. the free signals | ✅ |
| 16 | Per-language AUROC does not correlate negatively with tokenizer fertility on validation (H4 not supported; n = 10, wide CIs) | `[MEASURED]` (validation) | `results/t4_fertility_val_r2/h4_correlations.csv` | ρ ≤ −0.4 with permutation p < 0.05 | H4 — outcome at T7 |
| 17 | Computing all six token-score signals costs ≈ 20 ms per response on CPU with zero extra model calls | `[MEASURED]` | `results/t4_fertility_val_r2/cost_free_signals.json` | — | cost axis, free point |

## Corrections log
See [corrections.md](corrections.md) — five entries dated 2026-09-23 (audit wording, alignment, ES ceiling, T4 tables, NLI smoke).
