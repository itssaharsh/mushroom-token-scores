# 03 — EXPERIMENTAL PROTOCOL (the testing mechanism)

This is the upgraded evaluation design. The original plan ("precision/recall and AUROC vs published numbers") has four defects this protocol fixes:

1. **Mu-SHROOM is not a binary classification task.** It is character-level span labeling scored by IoU and Spearman ρ. Reporting AUROC alone is a metric mismatch; reporting IoU alone conflates signal quality with threshold choice. **Report both, and say why.**
2. **Comparing to *published* numbers is not a comparison.** Different data, different splits, different metrics, different judge models. Baselines must be **run in-house on identical data**.
3. **No cost axis.** The entire thesis is about cost. Cost must be measured, not asserted.
4. **No confound control.** Token probability correlates with token frequency. Without controlling for it, a positive result is uninterpretable.

---

## 1. Unit of evaluation

Evaluate at **three** levels; each answers a different practitioner question.

| Level | Question | Primary metrics |
|---|---|---|
| **Character** | Which characters are hallucinated? | Official IoU, Spearman ρ; **plus** AUROC, AUPRC |
| **Span** | Did we find the hallucinated spans? | Partial-overlap P/R/F1 at IoU thresholds {0.1, 0.3, 0.5} |
| **Response** | Does this response contain a hallucination at all? | AUROC, AUPRC, AURC — this is the **deployment-relevant** level and the one the cascade routes on |

The response level is where the cost story lives: production systems gate or regenerate whole responses, they rarely act on characters. Prior span-level work under-reports it. **Report it prominently.**

## 2. Metrics — definitions and why each is here

**Official (for comparability with the shared task):**
- **IoU** — char-level intersection-over-union against majority-vote binarized gold.
- **Spearman ρ** — per-character predicted score vs empirical annotator probability.

**Threshold-free (for measuring signal quality independent of calibration):**
- **AUROC** — the headline. Threshold-free, so a signal is not punished for being uncalibrated. Compute at character and response level.
- **AUPRC** — report alongside AUROC always. Hallucinated characters are the minority class in some languages and the majority in others; AUROC hides prevalence effects and AUPRC does not. **Always report the positive-class prevalence next to AUPRC** — an AUPRC of 0.6 means opposite things at 10% and 60% prevalence.

**Deployment-facing:**
- **AURC** (area under risk–coverage curve) + **risk at 80% coverage**. Selective prediction: if we only act when confident, how wrong are we on what we act on? This is what an SRE actually needs and almost nobody reports it.
- **ECE** + reliability diagram. Is `mean_logprob = 0.9` actually 90% reliable? Answers "can I threshold this in production without a labeled set?"

**Cost:**
- Extra forward passes per datapoint; prompt + completion tokens; wall-clock ms; USD/1k responses at a stated price and date.
- **Free signals are cost 0 extra calls but not 0 engineering** — note logprob availability constraints per API in the paper.

## 3. Methods to evaluate (all run by us, same data, same splits)

**Tier 0 — degenerate baselines (sanity floors; if a real method loses to these, something is broken):**
`random` · `mark-all` · `mark-none` · `length-only` (predict from response length) · `position-only`

**Tier 1 — confound baselines (the C3 controls; these are the interesting floors):**
- `unigram-freq`: score each token by corpus unigram log-frequency (from a language-matched corpus), **ignoring the model entirely**. If mean-logprob does not beat this, the "confidence" signal is a rare-token detector.
- `is-content-word`: score by function-word/content-word status alone (stopword list or POS tag).
- `is-entity`: score by named-entity status alone (spaCy/stanza multilingual NER).
- `freq+pos+entity` combined logistic regression.

**Tier 2 — free single-pass logprob signals (our method family, 0 extra calls):**
- `mean_logprob`, `min_logprob`, `geomean_prob`, `kworst_mean` (k ∈ {1,3,5}), `windowed_min` (w ∈ {3,5,10}), length-normalized and rank-normalized variants.
- `entropy` family **only if** the V0 audit shows full distributions are available (predictive entropy, top-k entropy, margin between top-1 and top-2). Otherwise excluded with an explicit note — **never silently substituted.**
- `CCP` (Fadeeva et al.) — reuse the LM-Polygraph implementation if licensing permits; do not reimplement from the paper description.
- `Focus` — reported by PsiloQA as the strongest of this family. Include or explicitly justify exclusion.

**Tier 3 — expensive comparators (the things we are arguing you may not need):**
- `llm-judge`: ≥2 prompt variants (direct span extraction; and claim-decompose-then-verify). Given the reference document. **Prompt selected on validation only.** Log every response to disk for reproducibility and cost accounting.
- `nli-entailment`: multilingual NLI (e.g. mDeBERTa-v3 XNLI) sentence-vs-reference.
- `sampling-based` (stretch): SelfCheckGPT / semantic-entropy style, k samples. This is the honest upper bound on "cheap-ish" methods and is *more* expensive than one judge call — say so.

**Tier 4 — our system contribution:**
- `cascade(signal, judge, budget)` — §6.

## 4. Confound controls (C3) — the methodological core

For each free signal, report three numbers, not one:

1. **Raw AUROC**
2. **Δ over `unigram-freq`** — how much beyond rare-token detection
3. **Partial AUROC after residualization** — regress the signal on `[unigram log-freq, token length, is-function-word, relative position, is-entity]`, take residuals, re-score. What survives is the hallucination-specific component.

Additional stratified reporting, because a mean over everything hides the mechanism:
- By **hallucination type** where derivable (entity / number / date vs. other) — a plausible finding is that logprobs catch fabricated entities and miss subtle relational errors.
- By **`model_id`** — is the signal model-dependent? If it only works for one model family, say so.
- By **language** and by **tokenizer fertility** (H4).
- By **response length** — long-output degradation is a known failure mode of aggregate signals.

## 5. Annotator ceiling (C5)

From the raw `annotations` field, per language:
- Mean pairwise annotator-vs-annotator IoU
- Leave-one-annotator-out IoU against the majority of the rest (**this is the human score on our exact metric** — the fairest ceiling)
- Krippendorff's α on the character-level binary labels

Every results table gets a "human ceiling" row. A system at IoU 0.55 against a ceiling of 0.60 is a very different story from the same 0.55 against a ceiling of 0.90.

## 6. Cascade router (C2) — the headline experiment

```
score = free_signal(response)                    # 0 extra calls
if uncertainty_band_lower < score < upper:       # only ambiguous cases
    verdict = llm_judge(response, reference)     # 1 extra call
else:
    verdict = threshold(score)
```

- Band chosen **on validation** to hit a target judge-call rate b ∈ {0, 0.05, 0.1, 0.25, 0.5, 1.0}.
- Report quality (all metrics) as a function of **measured** budget, not intended budget — log the realized escalation rate.
- Headline table: *"at b=0.25, cascade recovers X% of the full-judge gain over the free signal"* (H3).
- **Required ablation:** a **random** router at the same budget. If routing by confidence does not beat routing at random, the cascade contributes nothing and C2 collapses — this is the falsifier for the patent's core claim, so run it first.
- Second ablation: route on `unigram-freq` instead of logprob. Same logic as H5.
- Also report the *oracle* router (escalate exactly the ones the judge would fix) as the achievable ceiling.

## 7. Statistical rigor

- **Bootstrap 95% CIs** (≥1,000 resamples), resampling **at the response level, not the character level** — characters within a response are not independent, and bootstrapping them inflates significance dramatically. This is the single easiest way to accidentally publish a false result.
- **AUROC comparisons:** DeLong test for correlated ROCs (same data, two scores). Paired bootstrap where DeLong does not apply.
- **Multiple comparisons:** 14 languages × many signals. Apply Holm–Bonferroni within each hypothesis family and say so.
- Report **effect sizes**, not just p-values.
- Fixed seeds everywhere; seed recorded in every `manifest.json`.

## 8. Leakage and split hygiene

- Validation only: threshold selection, band selection, prompt selection, signal design, hyperparameters.
- `train_unlabeled` may be used for unsupervised calibration only.
- **Test set: one run, at stage 6, all methods at once, after hypotheses are frozen.** Any later test run is labeled post-hoc in the paper.
- Surprise languages (CA/CS/EU/FA) are test-only → they are a genuine zero-shot generalization check. Report them separately; do not tune anything using them.
- The judge and the generating models overlap in family (e.g. judging GPT output with GPT). **Log this and report judge-model/generator-model interaction** — self-preference is a real confound in LLM-judge baselines.

## 9. Reproducibility requirements

Every experiment writes `results/<run_id>/`:
```
manifest.json     git SHA, seed, args, input file hashes, package versions, start/end time
metrics.json      every metric, with CIs
predictions.parquet  per-datapoint scores (enables re-analysis without re-running)
cost.json         calls, prompt/completion tokens, wall-clock, USD + price date
log.txt
```
Judge/API responses cached to `cache/` keyed by hash(prompt+model+params) so re-runs cost nothing and are deterministic.

## 10. Figures (build these, not more)

1. **Cost–quality frontier** — X: judge calls per response (log scale) or USD/1k; Y: AUROC (and a second panel with IoU). Every method a point; cascade a curve; UCSC and the annotator ceiling as horizontal reference lines. **This is the paper's money figure.**
2. **Risk–coverage curves** — free signal vs judge vs cascade.
3. **Per-language AUROC vs tokenizer fertility** — scatter + fit, with the correlation and CI (H4).
4. **Confound decomposition** — grouped bars: raw / Δ-over-frequency / residualized, per signal.
5. **Reliability diagram** — calibration of the best free signal, pooled and for 3 contrasting languages.

Follow the `dataviz` skill conventions when producing these.
