# 01 — ANTI-HALLUCINATION GUARDRAILS

**Load this first, every session. These rules bind Claude, not just the paper.**

Two distinct hallucination problems live in this project:
- **(A) Claude hallucinating while building it** — invented citations, invented dataset fields, invented numbers, invented baselines. This file mostly addresses (A).
- **(B) The LLM outputs we are detecting hallucinations in** — that's the research object, handled in [03-PROTOCOL.md](03-PROTOCOL.md).

Confusing (A) and (B) is itself a failure mode. A project *about* hallucination detection that contains a fabricated citation is dead on arrival — for the paper and for the patent.

---

## 1. The evidence tier system

Every factual statement in every artifact (code comment, doc, paper draft, chat reply) carries one of four tiers. In drafts, tag them literally. Strip tags only in the final camera-ready, and only after every `[ASSUMED]` and `[PENDING]` is resolved or explicitly stated as a limitation.

| Tag | Means | Required to use it |
|---|---|---|
| `[MEASURED]` | We ran it | `results/<run_id>/` exists, contains the number, manifest has git SHA + seed |
| `[CITED]` | Someone else measured it | Entry in `refs/verified-sources.md` with URL **you fetched** + verbatim quote |
| `[ASSUMED]` | Design decision / working assumption | Stated rationale + what would falsify it |
| `[PENDING]` | Not yet known | Concrete next action that would resolve it |

**Anything that fits none of these does not get written down.**

## 2. Citation rules

- **Fetch before cite.** If you have not called WebFetch/WebSearch on it *in this project's ledger*, you may not cite it. Recalling a paper from training data is not verification — that is precisely the failure mode this project studies.
- **Every ledger entry needs:** authors, year, venue, exact title, URL, date fetched, and ≥1 verbatim quote that supports the specific claim you are making with it.
- **Quote must support the specific claim.** "Paper X exists and is about UQ" does not license "Paper X reports AUROC 0.78". Different claim, different quote.
- **Numbers from secondary sources are `[PENDING]`, not `[CITED]`.** A blog summarizing a patent is not the patent. A search-result snippet is not the paper. Fetch the primary source or mark it pending.
- **Never write "et al. (20XX) showed..." from memory.** Not once. Not for famous papers.

### Known-bad pattern, already observed in this project
An automated search summary reported Mu-SHROOM validation as "250 datapoints per language". The paper and the actual dataset card say **50/language (499 rows total)**. Both statements came from plausible-looking summaries. Only loading the data settles it. **This is the standing example of why rule 3 exists.**

## 3. Data verification gate (blocking)

Before *any* modeling work, run the verification script and commit its output to `results/v0_data_audit/`. Until it passes, all downstream numbers are void.

Must be established **empirically from the downloaded files**, not from documentation:

- [ ] Exact field names present, and their Python types
- [ ] **What `model_output_logits` actually contains** — one scalar per token (chosen-token logit? logprob? already-softmaxed prob?) or a full vocabulary distribution. Print the raw values. Check range: if all ≤ 0, likely logprobs; if in [0,1] and summing oddly, probs; if unbounded reals, raw logits. **This single fact determines whether entropy is computable at all without regenerating outputs.**
- [ ] `len(model_output_tokens) == len(model_output_logits)` for what fraction of rows?
- [ ] Do tokens concatenate exactly to `model_output_text`? What fraction? Any leading-space / byte-BPE / SentencePiece `▁` artifacts?
- [ ] Coverage: what fraction of rows have non-null logits, **broken down by `model_id` and `lang`**. Open-weight models may have them and closed ones may not.
- [ ] `soft_labels` and `hard_labels` exact schema; are offsets character indices or byte indices? Verify on a non-ASCII language (Arabic, Hindi, Chinese) — this is where off-by-N bugs hide and silently destroy every metric.
- [ ] Row counts per split per language, compared against the paper's claim. Log any discrepancy.

**If logits turn out to be chosen-token scalars only:** entropy over the vocabulary is NOT computable from the dataset. Either drop entropy from the signal set, or regenerate outputs locally with the open-weight `model_id`s to obtain full distributions. Decide explicitly, write it in the charter, do not quietly substitute a different "entropy".

## 4. Numbers discipline

- No number appears in a document before it exists in `results/`. Not as an illustration, not as a placeholder, not as "roughly".
- **Never write a plausible-looking example number.** Write `[PENDING: run scripts/eval.py --split val]`. A placeholder `0.73` will survive into the paper. It always does.
- Every reported metric carries a 95% bootstrap CI. A point estimate alone is not a result.
- "Better than" requires a test (see [03-PROTOCOL.md](03-PROTOCOL.md) §7). Overlapping CIs are reported as "no detectable difference", never as a win.
- Aggregates state their denominator: mean over 14 languages ≠ mean over rows. Say which.
- Round consistently (3 decimals for AUROC/IoU/ρ) and never re-round a rounded number.

## 5. Forbidden phrases in drafts

These signal an unverified claim wearing confident clothes. If you write one, stop and either produce the evidence or delete the sentence.

- "state of the art" / "outperforms all" — unless you ran or verified every comparator on the same data
- "significantly" — unless a named statistical test with a p-value backs it
- "it is well known that" / "prior work has shown" — without a ledger entry
- "novel" / "first to" — without a documented prior-art search log ([02-PRIOR-ART.md](02-PRIOR-ART.md) §5)
- "approximately X%" — where X was estimated rather than computed
- "should generalize" — unless you tested on a held-out dataset
- "negligible cost" — cost is measured in this project, in tokens and wall-clock, not asserted

## 6. Claim ledger

Maintain `claims/ledger.md`. Every claim that will appear in the paper abstract, introduction, or patent application gets a row:

```
| # | Claim (one sentence) | Tier | Evidence (run_id / ref key) | Falsifier | Status |
```

**Falsifier** = the concrete observation that would make this claim false. A claim with no falsifier is not a scientific claim; rewrite it until it has one.

Before submitting anything, every row must be `[MEASURED]` or `[CITED]`, or the claim is cut.

## 7. Adversarial self-review (before any deliverable)

Run this pass explicitly and write the output to `claims/redteam-<date>.md`. Argue *against* your own work:

1. **Confound attack.** Is the signal detecting hallucination, or detecting something correlated with it — token frequency, function words, sentence position, output length, named entities, language? For each: is it controlled in [03-PROTOCOL.md](03-PROTOCOL.md) §4? If not, it is an open confound and goes in Limitations.
2. **Leakage attack.** Did any test-set information reach threshold selection, signal design, or prompt selection? Trace every hyperparameter to the split it was chosen on.
3. **Baseline-strawman attack.** Is the LLM-judge baseline weak on purpose? Was it given the reference document, a good prompt, and a fair token budget? A judge baseline we handicapped makes the headline result worthless and the patent indefensible.
4. **Ceiling attack.** What is the inter-annotator agreement ceiling? A score is meaningless without it.
5. **Citation attack.** Pick 3 citations at random. Open the ledger. Does the quote actually support the sentence it is attached to?
6. **"Would a reviewer ask for this?" attack.** List the 3 experiments a hostile reviewer would demand. Either run them or pre-empt them in Limitations.

## 8. Honest-reporting clauses

- If a hypothesis fails, the paper says it failed, in the abstract. The framing changes; the number does not.
- If a bug is found after a result is reported, the result is retracted in writing and re-run. Log it in `claims/corrections.md`.
- If a comparator method could not be run faithfully (e.g. no compute for sampling-based baselines), say "not run" — never estimate it and never quietly drop it from the table.
- Cost figures are measured (actual token counts, actual wall-clock, actual API pricing on a stated date), never inferred from vendor marketing.

## 9. Scope discipline for Claude

- Do not add datasets, models, or baselines that are not in [00-CHARTER.md](00-CHARTER.md) without asking. Scope creep is the main way this project fails to finish.
- Do not "improve" a result by changing the metric after seeing scores.
- When blocked by a genuine ambiguity, do everything that does not depend on it, then ask one specific question. Do not guess and proceed silently.
- When a task's result is uncertain, say so in the reply with the tier tag. Confident phrasing on an unverified claim is the exact failure this project exists to measure.
