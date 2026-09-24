# Corrections log

Rules: [../prompts/01-GUARDRAILS.md](../prompts/01-GUARDRAILS.md) §8 — a result found wrong after
being reported is retracted here in writing, with the cause and the re-run ID. Nothing below had
left the repository (no paper, no preprint); all corrections precede the first paper draft.

## 2026-09-23 — fresh-context code review before the paper draft

Five independent fresh-context reviews (metrics/stats, signals/confounds, data/alignment,
baselines, ceiling/cascade) were run over the whole codebase; every finding was reproduced by
execution before being fixed, and each fix carries a regression test (`tests/test_review_fixes.py`).

| # | Reported artefact | What was wrong | Re-run | Effect on reported numbers |
|---|---|---|---|---|
| 1 | `results/v0_data_audit_r2/report.md` §2: "35/38 models ship raw logits, 2 ship logprobs" | Classification pooled all rows of a model; `LumiOpen/Poro-34B-chat` ships log-probabilities for SV and raw logits for FI. | `v0_data_audit_r3` | Correct unit is the (model, language) run: 44/47 runs raw, 3 runs log-probabilities — all three Swedish; Poro-34B is MIXED. Conclusions unchanged (entropy not computable; normalize within (model, lang)). |
| 2 | `results/t1_alignment_r2` (99.27% rows ok; "two Llama-3 CA rows stringified") | (a) invalid UTF-8 byte streams (2 rows dataset-wide, 0 in validation) desynchronised token attribution while reporting ok; (b) stringified token lists (ALL 100 CA test rows, not two) could win a coverage tie over the unwrapped list and hand punctuation to the wrong token (124 chars / 44 rows); (c) 41 empty-text train rows counted ok with coverage 0. | `t1_alignment_r3` | 98.56% rows ok (83 flagged: val 2, test 16, train 65); validation signal inputs unchanged (the 2 flagged val rows are the same OpenHathi rows). |
| 3 | `results/t2_ceiling_r3` (ES val pairwise 0.462 / LOO 0.523 / α 0.321) | ES *validation* gold was aggregated from a 3-annotator subset of the 6 listed annotators (probs are multiples of 1/3); the code used all 6. Also raw spans were not boundary-trimmed while the official labels are (whitespace + punctuation). | `t2_ceiling_r5` | ES val: pairwise 0.404 / LOO 0.443 / α 0.148 (39/50 rows reconstructed from a subset; test ES unaffected: all 6 annotators are the official set). Trimming moves other languages by ≤ 0.024 IoU (AR +0.024 LOO). |
| 4 | `results/t4_signals_val` (all tables; report headline 0.541 / 0.654 / 0.551) | (a) `\w+` split every Hindi word into consonant fragments (30% of HI chars are combining marks) → HI `unigram_freq` / `is_content_word` / residualized rows wrong; (b) BOS/EOS/`<\|im_end\|>` tokens (present in 418/497 rows) entered every per-response z-score, rank, window and aggregate; (c) `tok_neg_raw` pooled model-specific raw scales across models (a scale artefact, not a signal); (d) `random` seeded from salted `hash()` → irreproducible; (e) `tok_winmax10` was an 11-token window. | `t4_signals_val_r2` | Macro char-AUROC moves by ≤ 0.006 for every pooled signal (best Tier-2 `tok_winmax3` 0.541 → 0.542; `unigram_freq` 0.551 → 0.555; `tok_winmax10` 0.523 → 0.518); Hindi `unigram_freq` 0.532 → 0.577 and `is_content_word` 0.486 → 0.551; `tok_neg_raw` pooled rows withdrawn (now per (lang, model) stratum: 0.334–0.687 over 22 strata). H5 still fails (macro Δ −0.014; CI > 0 only in IT); position prior still beats the best signal in 9/10 languages. **No conclusion changed.** |
| 5 | `results/t5_nli_val` (8-row smoke, AR only) | Wikipedia fetcher rejected every `/zh-cn/` URL (39/50 ZH validation rows had no reference); sentence splitter had no Devanagari danda and split on decimal points; wall-clock included network fetch time. Design also changed before the first full run (top-k chunk retrieval; see `src/baselines/nli.py`). | `t5_nli_val_r2` + fill `t5_nli_val_r3` (full validation) | First full run (merged): macro char-AUROC 0.589 over 10 languages (AR 0.573 (n=50), DE 0.592 (n=50), EN 0.639 (n=50), ES 0.696 (n=50), FI 0.615 (n=50), FR 0.559 (n=50), HI 0.468 (n=47), IT 0.569 (n=50), SV 0.534 (n=49), ZH 0.642 (n=50)); 496 rows scored, 3 excluded (no reference); 5254 pairs; 41.6 s/response, 3.92 s/pair on 13th Gen Intel(R) Core(TM) i7-13620H (8 threads); 4 hypotheses and 1 references truncated. The 8-row smoke table is superseded entirely. |

Not corrections (never run on real data, fixed before first use): cascade scale/band/oracle/
falsifier (`src/eval/cascade.py`, `scripts/04_cascade.py`); judge `max_tokens`, confidence
alignment, Sonnet-5 price constant, no-reference rows (`src/baselines/judge.py`,
`scripts/03_baselines.py`); AURC tie handling, ECE NaN check, span P/R/F1 maximum matching,
DeLong underflow/min-class guard (`src/eval/metrics.py`, `src/eval/stats.py`).
