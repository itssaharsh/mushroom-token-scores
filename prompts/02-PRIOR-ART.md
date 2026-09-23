# 02 — PRIOR ART & NOVELTY POSITIONING

All entries below were fetched during the prior-art sweep of **2026-08-15**. Full ledger with quotes: [../refs/verified-sources.md](../refs/verified-sources.md).
Tier discipline from [01-GUARDRAILS.md](01-GUARDRAILS.md) applies — **do not add a paper to this file from memory.**

---

## 1. The dataset and the shared task

**Mu-SHROOM / SemEval-2025 Task 3** `[CITED]` — arXiv 2504.11975 · ACL Anthology 2025.semeval-1.322 · HF `Helsinki-NLP/mu-shroom` (CC-BY-4.0)
- Span-labeling task: mark characters in an LLM output unsupported by a reference (Wikipedia).
- 14 languages: AR, CA, CS, DE, EN, ES, EU, FA, FI, FR, HI, IT, SV, ZH. 10 have val+test; CA/CS/EU/FA are test-only "surprise" languages.
- Sizes (from the HF card, **to be re-verified locally**): `validation` 499, `test` 1.9k, `train_unlabeled` 3.35k. Paper describes 50 val / 150 test per language + ~100 for surprise languages, which is arithmetically consistent.
- Fields include `model_output_logits` and `model_output_tokens` alongside `soft_labels`, `hard_labels`, `annotations`, `model_id`, `lang`, `model_input`, `model_output_text`, `wikipedia_url`.
- Metrics: character-level **IoU** (against majority-vote binarized gold) and **Spearman ρ** (against empirical per-character annotator probability).
- Scale: 43 teams, 2,618 submissions.
- **Key analysis finding:** RAG-based submissions (52.6% of all) scored statistically higher on both metrics. Logit/white-box UQ approaches were a *minority*.

> ⚠️ **Unresolved and blocking:** whether `model_output_logits` is one scalar per token or a full vocabulary distribution is **not documented** on the task site, the GitHub repo page, or the HF card. Resolve empirically at stage 0. See [01-GUARDRAILS.md](01-GUARDRAILS.md) §3.

## 2. Closest prior work — read these before writing a single line of the paper

| Work | What it does | Why it threatens novelty | How we differ |
|---|---|---|---|
| **PsiloQA** (Findings EMNLP 2025, arXiv 2510.04849) `[CITED]` | Multilingual span-level hallucination dataset, 14 langs. Benchmarks UQ (MSP, CCP, Focus) vs LLM-based tagging vs fine-tuned encoders. Focus > MSP/CCP; fine-tuned mmBERT wins 12/14 langs | **The single biggest overlap.** It is essentially "cheap signals vs judge vs encoder, span level, multilingual" | We add measured **cost**, the **cascade router**, **confound controls**, and the **fertility law**. PsiloQA reports quality only. Our contribution is the tradeoff curve, not the ranking |
| **SmurfCat @ Mu-SHROOM** (2025.semeval-1.137) `[CITED]` | PsiloQA-finetuned LLM + white-box UQ refinement. 3rd in AR/CA/FI/IT, top-10 elsewhere | UQ already applied to this exact dataset | They *combine* UQ with finetuning + external knowledge. We isolate the no-extra-call regime and price it |
| **MALTO @ Mu-SHROOM** (2025.semeval-1.175) `[CITED]` | UQ + larger-model validation | Same family | Same as above — theirs adds a second model; ours quantifies what you lose by not adding one |
| **keepitsimple @ Mu-SHROOM** (arXiv 2505.17485) `[CITED]` | Semantic + lexical entropy + frequency over **20 sampled responses**; weights 0.4/0.4/0.2; 18th place; best IoU ZH 0.4703 | Uncertainty-based on the same dataset | **They do not use token logprobs at all** — they sample 20×, which is *more* expensive than a judge call. We are the single-pass regime they are not |
| **LM-Polygraph** (TACL) `[CITED]` | Standardized UQ benchmark across tasks/languages | Establishes the UQ baselines as known quantities | Use it as a *source of correctly-implemented baselines*, not a competitor. Cite, reuse, don't reinvent |
| **CCP** — Fadeeva et al., Findings ACL 2024 (arXiv 2403.04696) `[CITED]` | Claim-Conditioned Probability: token-level UQ that isolates claim uncertainty from surface-form uncertainty | A strictly stronger free signal than mean logprob | **Must be a baseline.** If we omit CCP, a reviewer kills the paper. Our simple signals must be compared to it honestly |
| **Semantic entropy** — Farquhar et al., *Nature* 630(8017):625–630, 2024 `[CITED]` | Cluster generations by meaning, take entropy of clusters | The canonical uncertainty method | Requires multiple generations → different cost class. Belongs on the frontier as an expensive point, not as our method |
| **Semantic entropy probes** (arXiv 2406.15927) `[CITED]` | Cheap probes approximating semantic entropy from hidden states | "Cheap uncertainty" competitor | Needs hidden-state access; we need only logprobs, which every serving API returns |

## 3. The broader landscape (cite, do not compete with)

- **LLM-Check** (NeurIPS 2024) `[CITED]` — single-pass hallucination detection from internal states/attention.
- **ReDeEP** (ICLR 2025) `[CITED]` — RAG hallucination via decoupled external context vs parametric knowledge.
- **Focus** — logprob-family signal; per PsiloQA it beats MSP and CCP on AP (e.g. FI 68.90, EN 63.61). **Strongest free-signal baseline we know of; must be included.**
- **RAGTruth** (arXiv 2401.00396) `[CITED]` — 17,790 responses, 6 LLMs, word-level spans, 4 hallucination types; response-level IAA 91.8%, span-level 78.8%. Best second dataset for external validity.
- **LettuceDetect** (arXiv 2502.17125) `[CITED]` — encoder-based RAG hallucination detection framework.
- **HalluEntity** (arXiv 2502.11948) `[CITED]` — entity-level hallucination benchmarking; relevant to the C3 confound analysis.
- **Mu-SHROOM systems worth reading:** UCSC (2505.03030, winner), MSA (2505.20880), CCNU, NCL-UoR (2503.01921), REFIND (2502.13622), HalluSearch (2504.10168), HausaNLP (2503.19650), ATLANTIS (2508.05179).

## 4. Reference points to beat / position against `[CITED]`

**UCSC — Mu-SHROOM winner, arXiv 2505.03030.** Retrieval → LLM detection → span mapping, with prompt optimization. Uses GPT-4o / o1 / DeepSeek-R1 / Llama-3.3-70B. **Explicitly states no token logits or probabilities were used.**

Test-set IoU: AR .61 · CA .63 · CS .47 · DE .59 · EN .55 · ES .43 · EU .55 · FA .50 · FI .62 · FR .54 · HI .67 · IT .71 · SV .60 · ZH .44 → **mean ≈ 0.565**
Test-set ρ: AR .53 · CA .71 · CS .45 · DE .57 · EN .51 · ES .53 · EU .50 · FA .54 · FI .50 · FR .47 · HI .68 · IT .70 · SV .37 · ZH .29 → **mean ≈ 0.525**
Multi-system combination: IoU 0.65, ρ 0.65.

*(Means computed by us from their reported per-language values — recompute in code and store in `results/`, do not hand-copy into the paper.)*

**How to use this number honestly:** UCSC is a multi-call retrieval-augmented ceiling. We will lose to it. The paper's framing is *"the winner needs retrieval plus multiple frontier-model calls to reach IoU 0.565; here is what you get for zero extra calls, and here is the exact price of each step up."* That is the frontier story, and UCSC is its top-right anchor point.

Other anchors: keepitsimple (uncertainty-based, 18th) is the *sampling-based* reference; HausaNLP (IoU 0.032, ρ 0.422, EN) shows correlation and IoU can diverge wildly — a good argument for why we report threshold-free metrics.

## 5. Prior-art search log (append-only — required for any novelty claim)

| Date | Query / source | Databases | Notable hits | Effect on novelty |
|---|---|---|---|---|
| 2026-08-15 | Mu-SHROOM task, logprob UQ, semantic entropy, span-level multilingual, hallucination patents | Web search, arXiv, ACL Anthology, HF | PsiloQA, SmurfCat, MALTO, keepitsimple, CCP, LM-Polygraph, UCSC | **Original framing scooped.** Contributions relocated to C1–C5 in [00-CHARTER.md](00-CHARTER.md) |
| 2026-09-23 | Pre-draft re-sweep: "hallucination detection cascade cheap uncertainty signal escalate LLM judge cost budget"; "Mu-SHROOM token probability logits baseline span"; "token probability hallucination detection token frequency confound rare tokens"; "lexical coverage augmentation hallucination" | WebSearch + arXiv / ACL Anthology page fetches (all logged in `refs/verified-sources.md`, sweep 2026-09-23) | **AI4PC** (Aryal & Akomoize, SemEval-2025: *supervised* XGBOD over the same shipped logits — the closest "logits-only" Mu-SHROOM system); **Cost-Effective Hallucination Detection** (Valentin et al., KDD-GenAI 2024: calibrated multi-scoring, response-level, English); **Lexical training-data coverage** (Zhang et al., arXiv 2511.17946: pretraining n-gram coverage is weak alone, complementary to logprobs); **UQ survey** (Kang et al., arXiv 2510.12040); PsiloQA venue confirmed (Findings EMNLP 2025, pp. 11663–11682); SHROOM-Visions 2026 (VLM successor task, not text) | C3 gains two neighbours: Focus already *models* token frequency and Zhang et al. *add* corpus coverage to logprobs; our contribution is the **subtraction** (what remains after the frequency/position confounds) on human-labeled multilingual spans, plus the zero-training regime (AI4PC trains a classifier). C1/C2 unchanged: no span-level, multilingual, measured-cost frontier or budgeted cascade with a random-router falsifier found. Judge/cascade numbers still `[PENDING]` (no API credential), so no C1/C2 claim is made in the draft. **Patent-register search still not done** (`[PENDING]`; gate in 06-PATENT.md §4 remains open). |

**Still to do before any novelty or patent claim:**
- [ ] Google Patents + Espacenet + Indian Patent Office search: `hallucination detection`, `token probability`, `confidence cascade`, `LLM output verification`, `selective verification`, `uncertainty routing`. Secondary sources allege filings by JPMorgan Chase, SRI International, Microsoft, ServiceNow, BMC — **all currently `[PENDING]`, sourced only from a vendor blog. Verify on the primary registers before relying on any of it.**
- [ ] Search specifically for prior art on **cascade/router architectures for verification cost reduction** — this is C2, the patent core, and is the claim most likely to be anticipated.
- [ ] Re-run this sweep at stage 6 and date it.

## 6. One-paragraph positioning (use verbatim in the paper intro)

> Uncertainty signals for hallucination detection are well studied at the response level and, more recently, at the span level (LM-Polygraph; CCP; PsiloQA). What remains unquantified is the *price* of the quality they give up. Shared-task evidence points the other way: at Mu-SHROOM, retrieval-augmented, multi-call systems dominated, and the winning system used no token probabilities at all. Practitioners therefore face a choice with no published exchange rate. We supply one: a cost-matched frontier over span-level detectors from zero-extra-call logprob aggregates to full LLM-judge verification, a confidence-triggered cascade that interpolates between them at a chosen budget, and a confound analysis asking what token-probability signals are actually detecting.
