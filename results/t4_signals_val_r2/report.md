# T4 free-signals report — VALIDATION ONLY (r2, 2026-09-23)

**Run:** `t4_signals_val_r2` · `scripts/02_signals.py --seed 0` · records: 497 usable; flagged: 2 alignment, 0 token/score-length or missing (excluded, counted).
All numbers `[MEASURED]` from the CSVs in this directory; figure in `results/t4_fig_confound_r3/`;
addenda in `results/t4_resp_by_lang_r2/` (response-level per language on pooling-valid z-scores)
and `results/t4_fertility_val_r2/` (H4 preliminary + measured free-signal cost).
Supersedes `results/t4_signals_val/report.md` (see `claims/corrections.md` #4). Test set untouched.
Hypothesis OUTCOMES remain `[PENDING]` until the single T7 test run.

## What changed since r1 (fixes from the 2026-09-23 fresh-context review)

| Signal (macro char-AUROC, 10 languages) | r2 | r1 | Δ |
|---|---|---|---|
| position_only | 0.654 | 0.654 | +0.000 |
| length_only | 0.594 | 0.594 | +0.000 |
| unigram_freq | 0.555 | 0.551 | +0.004 |
| tok_winmax3 | 0.542 | 0.541 | +0.001 |
| tok_winmax5 | 0.537 | 0.538 | -0.001 |
| is_content_word | 0.536 | 0.530 | +0.006 |
| tok_neg_z | 0.530 | 0.528 | +0.003 |
| tok_rank | 0.526 | 0.526 | +0.001 |
| tok_winmax10 | 0.518 | 0.523 | -0.005 |
| random | 0.497 | 0.500 | -0.002 |

- `tok_neg_raw` no longer has pooled rows (raw scale is model-specific); it is reported per
  (language, model) stratum in `val_strata.csv` (22 strata with n ≥ 10:
  AUROC 0.334–0.687; CI above 0.5 in 6, below in 1).
- Hindi confound rows changed most (word-boundary fix): `unigram_freq` 0.532 → 0.577,
  `is_content_word` 0.486 → 0.551.
- Special tokens masked from every per-response statistic; `random` now seeded reproducibly;
  `tok_winmax10` is a 10-token window.

## Headline

| Signal (char-level AUROC) | macro |
|---|---|
| **position_only** | 0.654 |
| length_only | 0.594 |
| unigram_freq | 0.555 |
| **tok_winmax3** | 0.542 |
| tok_winmax5 | 0.537 |
| is_content_word | 0.536 |
| tok_neg_z | 0.530 |
| tok_rank | 0.526 |
| tok_winmax10 | 0.518 |
| random | 0.497 |

1. **Every token-score signal is near chance; two trivial priors beat them all.** Best Tier-2 is
   `tok_winmax3` at 0.542 (per language 0.441–0.630; CI wholly above 0.5 in
   6 languages, wholly below in 0). `position_only` scores
   0.654 and beats it in 9 of 10 languages; `length_only` 0.594.
2. **H5 preliminary (validation): FAILS the pre-registered ≥ +0.05 threshold.** Paired Δ(best Tier-2 −
   `unigram_freq`): macro -0.014; CI > 0 in 1 language(s) (IT (+0.131 [+0.075, +0.190]));
   CI < 0 in 2 (EN (-0.102 [-0.147, -0.070]), ZH (-0.063 [-0.124, -0.002])).
3. **Residualization changes little**: best Tier-2 residualized macro 0.537
   (all Tier-2: 0.516–0.537). `is-entity` feature `[PENDING: multilingual NER]`.
4. **Swedish — the only true-log-probability stratum** (`v0_data_audit_r3`): `tok_winmax3` 0.553
   [0.503, 0.603], `tok_neg_z` 0.529, `position_only` 0.711.
   The near-chance result is not an artefact of the missing normalizer alone.
5. **Response level unmeasurable on validation**: prevalence 0.958 (21 clean of 497);
   best pooled `resp_unigram_mean` 0.629 [0.499, 0.757]; every CI spans 0.5:
   yes.
6. **Strata**: `tok_neg_z` within 21 models (n ≥ 10): 0.463–0.624; length terciles
   0.510–0.542.

## The load-bearing interpretation caveat

`[MEASURED]` at T0 (`v0_data_audit_r3`): the "logits" Mu-SHROOM ships are raw unnormalized chosen-token
logits for 44/47 (model, language) runs; the 3 log-probability runs are all Swedish. This validation
result is a statement about **what the shared task distributes as its free signal** (plus the Swedish
true-logprob stratum) — not a refutation of methods that need full distributions (entropy, CCP, Focus),
which cannot be computed from the release and were not substituted.

## Consequences for T6

The cascade will route on a near-chance signal; the random-router ablation (patent-critical
falsifier, claims ledger row 7) is decisive. The judge leg is `[PENDING]` (no API credential).
