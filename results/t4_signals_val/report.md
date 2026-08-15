# T4 free-signals report — VALIDATION ONLY

**Run:** `t4_signals_val` · `scripts/02_signals.py --seed 0` · 497/499 rows usable
(2 alignment-flagged, excluded and counted). All numbers `[MEASURED]` from the CSVs in this
directory; figure in `results/t4_fig_confound_r2/`. Addendum: `results/t4_resp_by_lang/`.
Test set untouched. Hypothesis OUTCOMES remain `[PENDING]` until the single T7 test run.

## Headline (macro = mean over the 10 validation languages)

| Signal (char-level AUROC) | macro |
|---|---|
| **position_only** (confound) | **0.654** |
| length_only (confound) | 0.594 |
| unigram_freq (confound, H5 reference) | 0.551 |
| tok_winmax3 (best Tier-2) | 0.541 |
| tok_winmax5 / tok_neg_z / tok_rank / tok_winmax10 | 0.523–0.538 |
| random | 0.500 |
| tok_neg_raw | 0.492 |

1. **Every token-score signal is barely above chance, and two trivial confound baselines
   beat them all.** Relative character position alone (0.654) outperforms the best
   token-score signal (0.541) in 9 of 10 languages.
2. **H5 preliminary (validation): FAILS the pre-registered ≥ +0.05 threshold.** Paired
   Δ(best Tier-2 − unigram_freq): positive with CI excluding 0 in exactly one language
   (IT +0.144 [+0.087, +0.202]); significantly NEGATIVE in EN (−0.104) and ZH (−0.064);
   macro Δ ≈ −0.01.
3. **Residualization changes little** (macro residualized 0.48–0.53): the weak signal is
   not explained away by the measured confounds — there is simply little
   hallucination-specific information in the shipped scalars. (`is-entity` residualization
   feature `[PENDING: stanza multilingual NER]`.)
4. **Response-level discrimination is unmeasurable on validation**: prevalence 0.958
   (only 21 fully-clean responses in 497), all CIs span 0.5
   (best: resp_max 0.609 [0.483, 0.749]). Test has a similar imbalance (57/1902 clean) —
   this limitation must be reported, not hidden.
5. **Model-stratified** (tok_neg_z): 0.46–0.64 across 21 models with n ≥ 10 — weak
   everywhere, model-dependent. Length terciles: flat (0.51–0.54).

## The load-bearing interpretation caveat

`[MEASURED]` at T0: the "logits" Mu-SHROOM ships are **raw unnormalized chosen-token
logits for 35/38 models**, not log-probabilities (charter §8 amendment 2026-08-15). This
validation result is therefore a statement about **what the shared task actually
distributes as its free signal** — not a refutation of true-logprob UQ methods, which
require either API logprob support or regeneration (regeneration for 38 models exceeds
this project's compute budget). Within-response normalization (z, rank, windowed) cannot
recover the missing per-step normalizer.

This sharpens, rather than kills, the paper's story: **the "free" signal a practitioner
actually gets from this benchmark's own release detects hallucinations at near-chance
levels; hallucination position is a stronger zero-cost prior than model confidence.**
The charter pre-registered exactly this branch (H5 fail → publish as negative result;
C1 cost-frontier, C2 cascade, C4 fertility-curve still stand and will be measured).

## Consequences for T6

The cascade router will route on a near-chance signal; the random-router ablation (the
patent-critical falsifier, claims ledger row 7) becomes decisive. Do not pre-judge —
measure at T6 once judge outputs exist.
