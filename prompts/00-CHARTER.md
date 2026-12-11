# 00 — PROJECT CHARTER

**Status:** pre-registration. Amendments require a dated entry in §8 stating what changed and why.

---

## 1. The honest starting position

The original one-line pitch — *compute mean/min token probability and entropy, evaluate on Mu-SHROOM, compare AUROC against judge-based methods* — is sound engineering but **is not, by itself, a novel research contribution as of this writing.** Verified reasons ([02-PRIOR-ART.md](02-PRIOR-ART.md)):

- **PsiloQA** (Findings of EMNLP 2025) already benchmarks uncertainty-quantification signals (MSP, CCP, Focus) against LLM-based tagging and fine-tuned encoders, at span level, across 14 languages. `[CITED]`
- **LM-Polygraph** (TACL) is a standardized benchmark of exactly these UQ methods. `[CITED]`
- Multiple Mu-SHROOM systems already used uncertainty signals — **SmurfCat** (white-box UQ + synthetic finetuning, 3rd place in 4 languages), **MALTO** (UQ + larger-model validation), **keepitsimple** (sampling entropy, 18th). `[CITED]`

This does not kill the project. It relocates the contribution. Reporting "avg logprob gets AUROC X" is a lab exercise; the four things below are not yet done, and they are what makes this a paper and a possible patent.

## 2. Contributions (the actual novelty claims)

**C1 — Cost-matched Pareto frontier, not a leaderboard row.**
Existing work compares methods on quality. Nobody has published a *quality-per-rupee* frontier for span-level hallucination detection with measured token counts and wall-clock. X-axis: judge calls (or $ / 1k responses). Y-axis: detection quality. Every method is a point; the frontier is the deliverable.

**C2 — A confidence-triggered cascade router (the system contribution, and the patent core).**
Use the free logprob signal to triage: escalate only the uncertain fraction to an expensive judge. Report quality at 0%, 10%, 25%, 50%, 100% judge budget. *Practitioner-facing claim:* "at K% of the judge cost you retain Q% of full-judge quality." This is a system with a measurable technical effect (reduced inference compute at fixed detection quality) — see [06-PATENT.md](06-PATENT.md).

**C3 — Confound-controlled evaluation of what logprob signals actually detect.**
Token probability is entangled with token frequency, function-word status, position, and named-entity status. Prior work reports raw AUROC without partialling these out. We ask: *after* controlling for a frequency-only baseline, how much hallucination-specific signal remains? This can be a negative result and is still publishable.

**C4 — Multilingual degradation law tied to tokenizer fertility.**
14 languages with wildly different subword fertility. Hypothesis: logprob-based detection degrades predictably as fertility rises, which would explain why cheap signals are viable in English and not in low-resource languages. Nobody has published this curve. `[ASSUMED]` — H4 below.

**C5 (supporting) — The annotator ceiling.**
Mu-SHROOM ships raw per-annotator spans. Compute pairwise inter-annotator IoU per language to establish the ceiling every system is measured against. Rarely reported; makes every other number interpretable.

## 3. Pre-registered hypotheses

Written **before** touching the test set. Each has a falsifier. Fill in outcomes only after the single sanctioned test run.

| ID | Hypothesis | Falsifier | Outcome |
|---|---|---|---|
| H1 | The best single-pass logprob signal achieves char-level AUROC ≥ 0.70 on Mu-SHROOM test, averaged over languages | AUROC < 0.70 | `[PENDING]` |
| H2 | The gap between best free signal and a well-prompted LLM judge is ≤ 0.10 AUROC | gap > 0.10 | `[PENDING]` |
| H3 | A cascade at 25% judge budget retains ≥ 90% of the full-judge quality gain over the free signal | retains < 90% | `[PENDING]` |
| H4 | Per-language AUROC correlates negatively with tokenizer fertility (Spearman ρ ≤ −0.4 across 14 languages) | ρ > −0.4 or not significant | `[PENDING]` |
| H5 | Logprob signal beats a token-frequency-only baseline by ≥ 0.05 AUROC (i.e. it is not merely detecting rare tokens) | gap < 0.05 | `[PENDING]` |

**H5 is the load-bearing one.** If H5 fails, the honest headline is "token-probability hallucination detection is largely a rare-token detector" — which is a genuinely interesting negative result and should be published as such, not buried.

## 4. Scope

**In scope (minimum viable, must all ship):**
- Dataset: Mu-SHROOM (SemEval-2025 Task 3), 14 languages, CC-BY-4.0 `[CITED]`
- Free signals: mean logprob, min logprob, geometric-mean prob, k-worst-mean, windowed min, length-normalized variants, rank-normalized variants
- Entropy signals: **conditional on the V0 data audit** — only if full distributions are available or outputs are regenerated ([01-GUARDRAILS.md](01-GUARDRAILS.md) §3)
- Baselines we run ourselves: random, mark-all, length-only, token-frequency-only, LLM judge (≥2 prompt variants), NLI entailment
- Metrics: official IoU + Spearman ρ, **plus** char-level AUROC/AUPRC, AURC, ECE
- The cascade router (C2) and the cost frontier (C1)
- Annotator ceiling (C5)

**Stretch (only after the above is complete and written up):**
- Cross-dataset transfer to PsiloQA and/or RAGTruth for external validity `[CITED: both exist]`
- Sampling-based comparator (SelfCheckGPT-style) — expensive, is the honest upper-bound comparator
- A tiny supervised probe over logprob features (logistic regression only; no LLM finetuning)

**Explicitly out of scope:**
Fine-tuning any LLM · building a retrieval system · new dataset collection · non-English-only claims about a single language · anything requiring more than one GPU-day.

## 5. Definition of done

1. `results/v0_data_audit/` exists and passes every gate in [01-GUARDRAILS.md](01-GUARDRAILS.md) §3
2. All five hypotheses have `[MEASURED]` outcomes with 95% CIs
3. The cost-frontier figure and the cascade table exist, from committed scripts
4. `claims/ledger.md` has zero `[ASSUMED]`/`[PENDING]` rows among paper claims
5. `claims/redteam-*.md` exists and its findings are either fixed or in Limitations
6. Paper draft complete per [05-PAPER.md](05-PAPER.md)
7. Patent decision made per [06-PATENT.md](06-PATENT.md) — **before** any public posting

## 6. Sequence (each stage gates the next)

| # | Stage | Exit criterion |
|---|---|---|
| 0 | Data audit | V0 gates pass; logits semantics known and written down |
| 1 | Alignment layer | token→char projection verified on non-ASCII; round-trip test passes |
| 2 | Annotator ceiling | per-language ceiling table `[MEASURED]` |
| 3 | Free signals + confound baselines | val-set AUROC table with CIs |
| 4 | Judge + NLI baselines | val-set table, **with measured cost per datapoint** |
| 5 | Cascade router | val-set budget/quality curve |
| 6 | **Single test run** | all H1–H5 resolved; no further test access |
| 7 | Red team + paper + patent decision | see §5 |

## 7. Risk register

| Risk | Impact | Mitigation |
|---|---|---|
| `model_output_logits` is chosen-token only → no entropy | Kills one of three headline signals | Detect at stage 0; either drop entropy honestly or regenerate on open-weight models |
| Logit coverage is sparse across `model_id` | Shrinks usable N | Audit coverage first; report N per language; consider per-model stratification instead of pooling |
| Char-offset/byte-offset confusion in non-Latin scripts | Silently corrupts every metric | Round-trip assertion tests on AR/HI/ZH at stage 1 |
| H5 fails | Headline weakens | Pre-committed: publish as negative result, C1/C2/C4 still stand |
| Judge baseline API cost | Budget | Judge only the val subset + one test pass; log spend; cache all responses to disk |
| Scooped further during the work | Novelty | Re-run the prior-art sweep at stage 6; log it dated |

## 8. Amendments

*(append dated entries: what changed, why, what it invalidates)*

### 2026-08-15 — V0 audit outcome: logits semantics `[MEASURED]` (run `v0_data_audit_r2`)

**What was measured** (full evidence: `results/v0_data_audit_r2/report.md`):
`model_output_logits` is per-token **scalars (T,)**, never a vocabulary distribution.
Semantics are heterogeneous per model: **35/38 models ship raw unnormalized chosen-token
logits** (probabilities NOT recoverable without the per-step normalizer); 2 GGUF-exported
models ship true logprobs; 1 (falcon) is raw on a negative scale. `logits[i]` ↔ `tokens[i]`
from the start; some rows carry one trailing extra logit (EOS step). Label offsets are
**character** indices. Coverage is 100% in all splits. Validation SV has 49 rows (hence 499).

**Decisions:**
1. **Entropy family is DROPPED** from the signal set (charter §4 conditional resolved
   negative). Regenerating 38 models (up to 34B) violates the ≤1-GPU-day budget. Recorded as
   a limitation; a ≤9B-model regeneration subset remains a labeled *stretch* item only.
2. The Tier-2 family is renamed operationally from "logprob signals" to **"shipped
   token-score signals"**: identical formulas, computed on the shipped scalars. Because 35/38
   models' scores are unnormalized with model-specific scale, **every signal gets a
   rank/z-normalized variant, and cross-model pooled metrics are computed on normalized
   scores only**; raw-score AUROC is reported within-(model, lang) strata. This is a
   pre-registration refinement made before any validation metric was computed.
3. Hypotheses H1–H5 are unchanged in thresholds; "logprob signal" in H1/H2/H5 is read as
   "best single-pass shipped-token-score signal". Falsifiers unchanged.
4. Rows with the trailing extra logit: drop the final scalar, keep the row. Lang codes are
   case-normalized on load (`zh` → `ZH` in train_unlabeled).

**What this invalidates:** nothing downstream existed yet; this amendment gates all of it.

### 2026-09-23 — pre-draft review amendments (five fresh-context code reviews; see `claims/corrections.md`)

**Measured facts that change wording, not thresholds:**
1. Logits semantics are a property of the **(model, language) run**, not the model: 44/47 runs
   ship raw logits, 3 runs ship log-probabilities — **all three Swedish** (`v0_data_audit_r3`).
   Swedish is therefore reported as a separate "true log-probability" stratum.
2. ES **validation** gold was aggregated from a 3-annotator subset of the 6 listed annotators;
   the ceiling now reconstructs the annotator set per row (`t2_ceiling_r5`).

**Pre-registration refinements (made before the corrected T4 numbers were read):**
3. Every per-response statistic is computed over **generated tokens only** (tokens that own
   ≥1 character); special tokens (BOS/EOS/`<|im_end|>`) are excluded. Rationale: they are not
   part of the labeled text and distorted z-scores, ranks and windows.
4. `tok_neg_raw` is reported **only within (language, model)** strata; it never enters pooled
   per-language tables or the macro average (raw scales are model-specific).
5. Macro averages use one stated denominator: the languages present for every pooled signal.
6. NLI comparator design fixed before its first full run: top-k = 4 lexically retrieved
   600-char reference chunks per sentence, hypothesis never truncated (`src/baselines/nli.py`).
7. The LLM-judge comparator judges only rows with a fetched reference (identical data to NLI);
   rows without a reference are excluded and counted.
8. The cascade band and the per-source rank-normalization are **selected on validation and
   frozen** (`rank_fit.npz`, `metrics.json["band"]`); the T7 test run must apply them with
   `--band-from` and report realized escalation rates.

**What this invalidates:** the first T4 validation tables (`t4_signals_val`) and the T2 ceiling
(`t2_ceiling_r3`) are superseded by `t4_signals_val_r2` and `t2_ceiling_r5`; hypotheses and
falsifiers are unchanged.

### 2026-12-11 — T5/T6 validation outcomes and the T7 freeze (written BEFORE any test-set computation)

**Validation runs completed today:** judge `t5_judge_val` (claude-opus-5, both prompt variants,
992 calls, 972 via the Message Batches API at 50% price; $12.23 measured; 3 HI rows without a
fetchable reference excluded and counted), cascade `t6_cascade_val` (band + rank fits selected here).

**Execution changes (no effect on hypotheses or thresholds):**
1. Judge calls are made through the Message Batches API (identical request parameters and cache key;
   cost = measured tokens × the batch rate). Per-call latency is measurable only on synchronous calls:
   the 20-call smoke test `t5_judge_smoke` (mean 3.6 s/call) is the latency figure.
2. Budget: the user capped total judge spend at $40. The T7 judge run uses a chunked batch with a hard
   stop; rows not judged because of the cap are counted and the H2/H3 denominators stated.
3. The NLI comparator on test runs on CPU (as on validation), sharded across machines
   (`03b_nli.py --shard k --n-shards n`, merged by `03d_nli_merge.py`, which checks disjoint and
   complete coverage). No GPU capacity was available. Thread counts differ per machine; the design
   (model, top-k = 4, 600-char chunks, max length) is unchanged. The cost axis keeps the validation
   CPU measurement.
4. Patent gate (06-PATENT §6): decision by the owner on 2026-12-11 is **no patent; publish the paper**.

**Frozen on validation for T7** (`claims/t7_frozen.json`):
- best Tier-2 signal: `tok_winmax3` (macro argmax on validation); unigram baseline: `unigram_freq`.
- judge: claude-opus-5, variant `decompose` (rule: max unrounded macro char-AUROC on validation, ties
  < 0.001 broken by mean IoU; 0.78316 vs 0.78257 and IoU 0.610 vs 0.598).
- cascade: `--band-from results/t6_cascade_val`, signal `tok_winmax3`, resp signal `resp_max_z`, variant `decompose`.

**Test-time definitions (scripts/05_test_eval.py):**
- PRIMARY macro = mean over the 10 validation languages (AR DE EN ES FI FR HI IT SV ZH), the same
  denominator as every validation number. SECONDARY = all test languages where computable. CA/CS/EU/FA
  reported separately as zero-shot. EU has no wordfreq table: unigram-dependent numbers exclude EU.
- H1: macro char-AUROC of `tok_winmax3` over all usable test rows, primary scope; pass iff ≥ 0.70.
- H2: macro(judge) − macro(`tok_winmax3`) on rows scored by signal, unigram, judge and NLI; pass iff ≤ 0.10.
- H3: (cascade@b=0.25 − floor) / (ceiling − floor) in pooled-rank AUROC from `04_cascade.py --band-from`;
  pass iff ≥ 0.90; realized budget and confidence-vs-random CI reported.
- H4: Spearman ρ across the 14 test languages between per-language `tok_winmax3` AUROC and tokens/char;
  supported iff ρ ≤ −0.4 and two-sided permutation p < 0.05.
- H5: macro(`tok_winmax3`) − macro(`unigram_freq`), primary scope; pass iff ≥ 0.05.
- CIs: 1,000 response-bootstrap draws within language, macro per draw, paired across methods.

**Validation (preliminary) outcomes:** H1 0.542 (fail), H2 gap 0.241 (fail), H3 retention 0.246 with
confidence − random = −0.009 [−0.062, +0.037] (fail; the cascade does not beat random routing),
H4 ρ = −0.07 (not supported), H5 Δ = −0.014 (fail).
