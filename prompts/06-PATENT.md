# 06 — PATENT STRATEGY (read before publishing anything)

**I am not a patent attorney and this is not legal advice.** Engage a registered Indian patent agent before filing. This file exists to stop you making the two irreversible mistakes below, and to shape the research so that a filing is *possible*.

---

## 1. Two irreversible mistakes

**Mistake 1 — publishing first.** India applies absolute novelty. An arXiv preprint, a GitHub release, a conference submission that becomes public, a LinkedIn post, or a public college demo/exhibition can become prior art against your own application. There are narrow statutory exceptions with strict time limits; **do not rely on them.**
→ **Rule: file the provisional specification BEFORE any public disclosure.** A provisional is comparatively cheap, gets you a priority date, and buys 12 months to file the complete specification.
→ Practical sequence: provisional → arXiv/paper → complete specification within 12 months.
→ If your college has an IP cell or the project is institutionally owned, confirm ownership *now*, before filing.

**Mistake 2 — trying to patent the algorithm.** Section 3(k) of the Indian Patents Act excludes *"a mathematical method or business method or a computer programme per se or algorithms"* from patentability. `[CITED]`

"Compute the mean of token log-probabilities and compare to a threshold" is a mathematical method. Filed that way it is refused. The CRI Guidelines (2025 revision, effective 29 July 2025) codify a structured technical-effect analysis for computer-related and AI/ML inventions. `[CITED — verify the current text on the IPO site before drafting]`

## 2. What *could* be patentable: the system, not the score

The exclusion is for the algorithm *per se*. Claims can survive when they deliver a **demonstrable technical effect** — an improvement in the functioning of a computer system or another technical field. Reduced compute, reduced latency, reduced memory, and enabling deployment on constrained hardware are the accepted flavours. `[CITED]`

This is exactly why **C2 (the cascade router)** is the patent core and the bare signal is not:

| Weak (likely 3(k)-barred) | Stronger (technical-effect framing) |
|---|---|
| "A method of computing mean token log-probability to score hallucination" | "An inference-serving system that reduces verification compute by conditionally invoking a second model" |
| Output = a number | Output = fewer GPU forward passes at a held detection quality, under a latency/cost SLO |

**Technical effect to evidence with your own measurements:** *at a fixed detection quality target, the system reduces verification model invocations by X% and end-to-end p95 latency by Y ms, relative to verifying every response.* That number comes from [03-PROTOCOL.md](03-PROTOCOL.md) §6. **Run it before drafting** — an unquantified technical effect is very hard to argue.

## 3. Candidate inventive concepts (rank order)

1. **Confidence-triggered selective verification in a serving pipeline** — feature extraction reuses decoder state already computed during generation (**no additional forward pass**), a router escalates only responses inside an uncertainty band, and a controller adapts the band to meet a cost/latency budget at runtime. The "reuses already-computed state" element is a genuine technical distinction from methods needing a second pass.
2. **Per-language calibration module** keyed to tokenizer fertility, correcting the confidence signal so a single global threshold works across a multilingual serving fleet. Solves a concrete technical problem (threshold drift across languages) with a concrete mechanism.
3. **Token-to-character span projection** across heterogeneous tokenizers for aligning model-internal signals to user-visible text. Narrow, but a real engineering mechanism rather than a formula.
4. **Closed-loop budget controller** that adjusts the escalation band from observed escalation rate and a target spend, i.e. control-systems framing rather than statistics framing.

The strongest application probably combines 1 + 2 + 4 as an integrated system claim with dependent claims on each.

## 4. Prior-art clearance — required before spending money

The novelty bar for a patent is **much higher** than for a paper, and cascades/routing for LLM cost reduction is a crowded area. Before filing:

- [ ] Google Patents, Espacenet, WIPO Patentscope, **and the Indian Patent Office search** (`ipindiaservices.gov.in`)
- [ ] Queries: `hallucination detection`, `LLM output verification`, `confidence-based routing`, `model cascade cost`, `selective verification`, `token probability threshold`, `uncertainty routing inference`
- [ ] Secondary sources allege filings in this space by **JPMorgan Chase, SRI International, Microsoft, ServiceNow, BMC**. These came from a vendor blog and are **`[PENDING]` — unverified.** Locate the actual publication numbers and read the claims, or discard the belief entirely. Do not repeat these names as fact.
- [ ] Non-patent literature counts as prior art too: LLM cascades, FrugalGPT-style routing, and every UQ paper in [02-PRIOR-ART.md](02-PRIOR-ART.md)
- [ ] Log everything in [02-PRIOR-ART.md](02-PRIOR-ART.md) §5

Honest expectation: **generic "cheap signal escalates to expensive verifier" is very likely anticipated.** Your realistic differentiator is the *specific* combination — reuse of already-computed decoding state + fertility-keyed multilingual calibration + closed-loop budget control — and even that needs a real search.

## 5. Cost and process notes (verify current figures with an agent)

- Indian provisional filing fees are modest for individuals/startups; attorney drafting is the main cost.
- A **complete specification** is due within 12 months of the provisional, and **request for examination** must be filed within the statutory window.
- Confirm current fees, forms, and deadlines on the IPO site — **do not rely on this file or on any figure recalled from memory.** `[PENDING: verify]`
- Student/institutional ownership: many colleges claim rights in project IP. Settle it in writing first.

## 6. Decision gate (stage 5 of the charter)

Answer these before spending on a filing:

1. Did the cascade **measurably** beat the random router at equal budget? *(If no: no technical effect, no patent, publish the paper.)*
2. Is the effect size large enough to be commercially meaningful (e.g. ≥40% fewer verification calls at ≤2 points quality loss)?
3. Did the clearance search in §4 come back clean on the specific combination?
4. Is there an owner willing to fund the complete specification and prosecution?

**If any answer is no, the right decision is: publish the paper, skip the patent.** A refused application is worse than no application, and a paper you actually publish is worth more to a college portfolio than a filing that lapses.

## 7. Interaction with the paper

- Draft the provisional in parallel with the paper; both draw on the same measurements.
- Do not publish, preprint, present, or push a public repo until the provisional is filed or the decision is "no patent".
- Keep the repo **private** until the gate is cleared. Set this up on day one — a public GitHub repo is a disclosure.
- Once filed, cite the application number in the paper if institutionally required.
