# CLAUDE.md — Project Constitution

**Project:** Cheap single-pass confidence signals for hallucination span detection
**Working title:** *Is the Judge Call Worth It? Cost-Calibrated Hallucination Detection from Token Log-Probabilities*
**Owner:** Saharsh · College major / EDI project · Target: research paper + patent filing

---

## Read order (do not skip)

Every session, before doing project work, read in this order:

1. [prompts/01-GUARDRAILS.md](prompts/01-GUARDRAILS.md) — **anti-hallucination rules. Non-negotiable.**
2. [prompts/00-CHARTER.md](prompts/00-CHARTER.md) — scope, pre-registered hypotheses, definition of done
3. The one task prompt you need from [prompts/07-TASK-PROMPTS.md](prompts/07-TASK-PROMPTS.md)

Reference as needed:
- [prompts/02-PRIOR-ART.md](prompts/02-PRIOR-ART.md) — verified literature map + why this project is still novel
- [prompts/03-PROTOCOL.md](prompts/03-PROTOCOL.md) — the experimental / testing design
- [prompts/04-IMPLEMENTATION.md](prompts/04-IMPLEMENTATION.md) — code architecture
- [prompts/05-PAPER.md](prompts/05-PAPER.md) — paper plan and venues
- [prompts/06-PATENT.md](prompts/06-PATENT.md) — patent reality check and strategy
- [refs/verified-sources.md](refs/verified-sources.md) — the citation ledger; **every citation must exist here first**

---

## The five rules that override everything else

1. **No unverified number, ever.** A number in any document either (a) came from a committed script whose output is in `results/` with a run ID, or (b) came from a source in `refs/verified-sources.md` whose URL you actually fetched. There is no third category. If neither applies, write `[PENDING: <how to get it>]`.

2. **No unverified citation, ever.** Do not cite a paper you have not fetched. Do not cite from memory. Author + year + venue + URL + a verbatim quote supporting the specific claim, all logged in `refs/verified-sources.md`.

3. **Verify the data, don't trust the paper about the data.** Dataset facts (field names, semantics, coverage, sizes) are established by loading the actual files and printing what is there. Papers and dataset cards have been wrong about this project's dataset already — see the split-size discrepancy logged in [refs/verified-sources.md](refs/verified-sources.md).

4. **Test set is touched once.** All development, threshold selection, and signal design happens on validation. The test set is run exactly once per pre-registered hypothesis set. Any additional test run must be logged as such and reported in the paper as post-hoc.

5. **Report the result you got.** A negative result (logprobs are weak) is a publishable, honest outcome and is explicitly in scope. Never tune until the story looks good. Never soften a finding to fit the abstract.

---

## What this project is

Given an LLM output and a reference document, mark which characters are hallucinated — using **only signals already produced during generation** (token log-probabilities), with **no second model call**. Then quantify, honestly and in cost-matched terms, how much detection quality that saves and how much it costs.

The deliverable is not "logprobs work". The deliverable is **a defensible number for the cost/quality tradeoff**, plus **a router that lets a practitioner pick their point on that curve**.

## What this project is not

- Not a fine-tuning project. No gradient updates to any LLM.
- Not a RAG system. Retrieval is a *baseline we compare against*, not a component we build.
- Not a leaderboard chase. We will lose to retrieval-augmented systems on raw IoU and we will say so plainly.

---

## Repo layout

```
CLAUDE.md                  ← you are here
prompts/                   ← the operational prompt files
refs/verified-sources.md   ← citation ledger (append-only)
claims/ledger.md           ← claim ledger: every assertion → its evidence
data/                      ← downloaded datasets (gitignored)
src/                       ← implementation (see 04-IMPLEMENTATION.md)
results/<run_id>/          ← immutable experiment outputs + manifest.json
paper/                     ← draft
notebooks/                 ← exploration only; nothing in the paper comes from here
```

## Environment conventions

- Python 3.11+, `uv` or `venv`. Pin everything in `requirements.txt`.
- Every script takes `--seed` and writes `manifest.json` (git SHA, seed, args, timestamp, input hashes).
- Never overwrite a `results/<run_id>/` directory. New run, new ID.
- API keys from environment only. Never in code, never in a committed file, never echoed to logs.
