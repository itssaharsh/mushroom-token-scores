# 07 — TASK PROMPTS

Copy-paste prompts for each stage. Every one assumes [01-GUARDRAILS.md](01-GUARDRAILS.md) is loaded.
Each has **exit criteria**. Do not proceed past a stage whose criteria are unmet.

---

## T0 — Data audit (BLOCKING)

> Read CLAUDE.md and prompts/01-GUARDRAILS.md. Implement `src/data/load.py`, `src/data/schema.py`, and `src/data/audit.py`, then run `scripts/00_audit.py`.
>
> The audit must answer every checkbox in GUARDRAILS §3 **empirically from the downloaded files**. The critical one: determine what `model_output_logits` actually contains by inspecting value ranges and shapes — chosen-token logprobs, chosen-token probabilities, raw logits, or a full vocabulary distribution. Print raw samples. Do not infer it from documentation; the documentation does not state it.
>
> Also report logit coverage broken down by `model_id` and `lang`, and verify whether `soft_labels`/`hard_labels` offsets are character or byte indices by checking a non-ASCII example in Arabic, Hindi, and Chinese.
>
> Write the report to `results/v0_data_audit/`. Then update prompts/00-CHARTER.md §8 with a dated amendment recording what the logits are and what that means for the entropy signal family.
>
> **Exit:** audit report committed; logits semantics stated as `[MEASURED]`; entropy decision recorded.

---

## T1 — Alignment layer

> Implement `src/data/align.py` per prompts/04-IMPLEMENTATION.md. Token↔character projection across the tokenizer conventions present in the data.
>
> Write unit tests covering Arabic, Hindi, Chinese, and a string with combining marks/emoji. Include the round-trip test (`detokenize(tokens) == model_output_text`) and report the pass rate per `model_id`. Commit a golden-file test of 20 hand-checked examples.
>
> **Exit:** round-trip pass rate reported per model; tests green; rows that fail alignment are explicitly flagged, never silently dropped.

---

## T2 — Annotator ceiling

> Implement `src/eval/ceiling.py` and `scripts/01_ceiling.py`. From the raw `annotations`, compute per language: mean pairwise annotator IoU, leave-one-annotator-out IoU vs the majority of the rest, and Krippendorff's α on character-level binary labels.
>
> **Exit:** per-language ceiling table in `results/`, with bootstrap CIs. This table becomes a row in every later results table.

---

## T3 — Metrics, validated against the official scorer

> Implement `src/eval/metrics.py` (IoU, Spearman ρ, char/response AUROC, AUPRC, AURC, ECE, span P/R/F1 at IoU thresholds) and `src/eval/stats.py` (response-level bootstrap CIs, DeLong, Holm–Bonferroni).
>
> Validate IoU and ρ against the official Mu-SHROOM scorer from the participant kit on ≥50 examples — must match to 1e-6. Add the property tests listed in prompts/04-IMPLEMENTATION.md.
>
> **Exit:** parity with the official scorer demonstrated in a committed test; property tests green.

---

## T4 — Free signals + confound baselines

> Implement `src/signals/logprob.py`, `src/signals/confounds.py`, and (only if T0 permits) `src/signals/entropy.py`. Add CCP and Focus via LM-Polygraph adapters where licensing allows; if you cannot run one, record it as "not run" — never estimate it.
>
> Run `scripts/02_signals.py` on **validation only**. Produce the three-number report per signal from prompts/03-PROTOCOL.md §4: raw AUROC, Δ over `unigram-freq`, and residualized partial AUROC. Stratify by language, `model_id`, and response length.
>
> **Exit:** validation table with 95% CIs; H5 has a preliminary (validation) answer; confound decomposition figure drafted.

---

## T5 — Expensive baselines with measured cost

> Implement `src/baselines/judge.py` and `src/baselines/nli.py`. The judge must be a **strong** baseline: reference document supplied, ≥2 prompt variants, structured span output, parse failures counted not dropped, all responses cached to disk.
>
> Record `prompt_tokens`, `completion_tokens`, latency, and USD per call into `cost.json`. Consult the `claude-api` skill for current model IDs and pricing — do not hardcode either from memory.
>
> Run on validation. Report judge quality alongside its measured cost, and log judge-family/generator-family overlap for the self-preference confound.
>
> **Exit:** validation table for judge + NLI with per-datapoint cost `[MEASURED]`.

---

## T6 — Cascade router

> Implement `src/eval/cascade.py` and run `scripts/04_cascade.py` on validation. Sweep budgets b ∈ {0, 0.05, 0.1, 0.25, 0.5, 1.0}, selecting the uncertainty band on validation to hit each target; report **realized** escalation rates.
>
> Run the **random-router ablation first** — it is the falsifier for the whole cascade contribution and for the patent's technical effect. Then the `unigram-freq` router and the oracle router.
>
> **Exit:** budget/quality curve; explicit statement of whether confidence routing beats random routing at equal budget, with a CI on the difference.

---

## T7 — The single test run

> **Freeze everything first.** Confirm: hypotheses frozen in prompts/00-CHARTER.md §3, all thresholds/bands/prompts selected on validation, patent decision gate ([06-PATENT.md](06-PATENT.md) §6) addressed.
>
> Run `scripts/05_test_run.py` once, all methods together, on the Mu-SHROOM test set. Report CA/CS/EU/FA (surprise languages) separately as zero-shot.
>
> Fill in H1–H5 outcomes. **Do not re-run the test set to improve a number.** If a bug forces a re-run, record it in `claims/corrections.md` and disclose it in the paper.
>
> **Exit:** all hypotheses `[MEASURED]`; test-set results immutable in `results/`.

---

## T8 — Red team

> Run the full adversarial self-review from prompts/01-GUARDRAILS.md §7 and write `claims/redteam-<date>.md`. For each of the six attacks, state the finding and either the fix or the Limitations entry.
>
> Additionally: re-run the prior-art sweep (prompts/02-PRIOR-ART.md §5) and date it — work published since the project started may have changed the novelty picture.
>
> **Exit:** red-team doc complete; `claims/ledger.md` has zero `[ASSUMED]`/`[PENDING]` rows among paper claims.

---

## T9 — Figures and paper

> Build the five figures in prompts/03-PROTOCOL.md §10 using the `dataviz` skill. Then draft the paper per prompts/05-PAPER.md.
>
> Every number in the draft must trace to a `results/<run_id>/`. Every citation must exist in `refs/verified-sources.md` with a fetched URL and a supporting quote. Tag each factual sentence `[MEASURED]`/`[CITED]` during drafting; strip tags only at camera-ready.
>
> **Exit:** draft complete; a random audit of 5 numbers and 3 citations traces successfully to sources.

---

## Standing prompt — use when adding any claim anywhere

> Before I write this claim: which tier is it? If `[MEASURED]`, which run_id? If `[CITED]`, which ledger entry and which quote? If neither, I will write `[PENDING: <action>]` instead of a number and add a row to `claims/ledger.md` with its falsifier.
