# 05 — PAPER PLAN

**Working title:** *Is the Judge Call Worth It? A Cost-Calibrated Frontier for Span-Level Hallucination Detection*

Alternative framings depending on how H5 lands:
- H5 holds → *"Free Signals, Priced: What Token Log-Probabilities Buy You in Hallucination Detection"*
- H5 fails → *"Confidence or Rarity? Token-Probability Hallucination Detection Is Largely a Rare-Token Detector"* (a stronger paper than a marginal positive result)

---

## 1. Framing

Do **not** frame as "we propose a new detector". We would lose that framing to retrieval systems and to fine-tuned encoders, both verifiably ([02-PRIOR-ART.md](02-PRIOR-ART.md) §4).

Frame as **an economics question with a measured answer**: practitioners are told to add a judge call; nobody has published the exchange rate. We supply the frontier, the router that lets you sit anywhere on it, and an analysis of what the free signal is actually measuring.

## 2. Structure

1. **Introduction** — the cost tradeoff; the missing exchange rate; contributions C1–C5. Use the positioning paragraph verbatim from [02-PRIOR-ART.md](02-PRIOR-ART.md) §6.
2. **Related work** — three buckets: UQ for hallucination (LM-Polygraph, CCP, semantic entropy, Focus), span-level detection (Mu-SHROOM systems, PsiloQA, RAGTruth), cost-aware LLM systems (cascades/routing). **Be explicit and generous about PsiloQA overlap** — a reviewer who finds it before you flag it will reject the paper.
3. **Setup** — dataset, the logits-semantics finding from the audit, the alignment method, metrics and *why each* (this section is a contribution in itself given how casually the field reports metrics).
4. **The annotator ceiling** (C5) — short, sets up everything after.
5. **What do logprob signals detect?** (C3) — the confound decomposition. Put this *before* the headline results: it tells the reader how to interpret them.
6. **The frontier** (C1) — the money figure.
7. **The cascade** (C2) — budget/quality table, random-router and oracle ablations.
8. **Multilinguality** (C4) — the fertility law; surprise-language zero-shot results.
9. **Limitations** — honest, specific, itemized (see §5).
10. **Conclusion** — a practitioner-facing decision rule, e.g. "escalate below percentile p; expect q% of judge quality at r% of cost."

## 3. Venue options

| Venue | Fit | Notes |
|---|---|---|
| **\*SEM / SemEval workshop-adjacent, or ACL/EMNLP Findings** | Good | Findings is a realistic target for a solid empirical study with a negative-result component |
| **EMNLP/NAACL industry track** | **Best fit** | Cost/quality tradeoffs and deployable routing is exactly the industry-track remit |
| **Workshops** (TrustNLP, UncertaiNLP, KnowledgeNLP) | Highest acceptance odds | Good first target; a workshop paper is a real publication and de-risks the timeline |
| **arXiv preprint** | Always | ⚠️ **Only after the patent decision** — see [06-PATENT.md](06-PATENT.md) |
| IEEE/Springer conference | Viable for college requirements | Check the venue is not predatory; prefer indexed, reviewed venues |

Recommended: workshop or Findings/industry track. Do not aim main-conference ACL with this scope — it will be desk-rejected on novelty given PsiloQA.

## 4. What makes reviewers accept this

- The cost axis is **measured** (tokens, wall-clock, USD, date) — almost no paper in this space does it.
- Baselines are **run, not cited** — apples-to-apples on identical data.
- The annotator ceiling is reported — signals seriousness immediately.
- Confound controls — pre-empts the top reviewer objection ("is this just token frequency?").
- Negative results reported plainly.
- Full reproducibility: code, configs, seeds, cached judge responses, per-datapoint predictions.

## 5. Limitations to write honestly (do not omit any)

- Mu-SHROOM ships logits only for some models → results are conditional on that subset; state N per language and per model.
- Logprob access is not universal across serving APIs; "free" assumes your stack exposes them.
- Reference-grounded hallucination ≠ factuality in general; we detect unsupported-by-reference.
- Judge baseline is one model family at one point in time; judge quality moves fast.
- Char-level AUROC treats characters as independent; response-level bootstrap partially addresses this but the metric itself does not.
- Self-preference confound when the judge and generator share a family.
- 14 languages is broad but Wikipedia-derived and QA-shaped; not RAG-in-production.

## 6. Artifacts to release

Public repo: code, configs, seeds, per-datapoint predictions, cached judge responses (check the judge provider's terms before redistributing outputs), figure scripts, and the `claims/ledger.md`. Releasing the claim ledger is unusual and is itself a credibility signal.

**Do not release anything before the patent decision in [06-PATENT.md](06-PATENT.md).**

## 7. Timeline (compressed, for a college project)

| Week | Work |
|---|---|
| 1 | Stage 0–1: audit + alignment (+ unit tests). Nothing else. This is where projects die |
| 2 | Stage 2–3: ceiling + free signals + confound baselines on validation |
| 3 | Stage 4: judge + NLI baselines with cost logging |
| 4 | Stage 5: cascade + all figures on validation |
| 5 | **Freeze. Patent provisional decision.** Then stage 6: the single test run |
| 6 | Red team, paper draft, artifact cleanup |

The audit and alignment weeks feel like no progress and determine whether every later number is real. Do not compress them.
