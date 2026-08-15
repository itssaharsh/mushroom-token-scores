# Cost-Calibrated Hallucination Detection

Do token log-probabilities — already produced during generation, free — detect hallucinations well enough to skip the LLM-judge call? And if not entirely, what exactly does each rupee of judge budget buy?

**Status:** planning complete, implementation not started. Nothing here has been measured yet.

⚠️ **Keep this repository private** until the patent decision gate in [prompts/06-PATENT.md](prompts/06-PATENT.md) §6 is cleared. A public repo is a public disclosure and can destroy patent novelty in India.

## Start here

| File | Purpose |
|---|---|
| [CLAUDE.md](CLAUDE.md) | Project constitution — read every session |
| [prompts/01-GUARDRAILS.md](prompts/01-GUARDRAILS.md) | Anti-hallucination rules. Non-negotiable |
| [prompts/00-CHARTER.md](prompts/00-CHARTER.md) | Scope, pre-registered hypotheses, definition of done |
| [prompts/02-PRIOR-ART.md](prompts/02-PRIOR-ART.md) | Verified literature map + novelty positioning |
| [prompts/03-PROTOCOL.md](prompts/03-PROTOCOL.md) | Experimental design |
| [prompts/04-IMPLEMENTATION.md](prompts/04-IMPLEMENTATION.md) | Code architecture |
| [prompts/05-PAPER.md](prompts/05-PAPER.md) | Paper plan and venues |
| [prompts/06-PATENT.md](prompts/06-PATENT.md) | Patent reality check |
| [prompts/07-TASK-PROMPTS.md](prompts/07-TASK-PROMPTS.md) | Stage-by-stage prompts (T0–T9) |
| [refs/verified-sources.md](refs/verified-sources.md) | Citation ledger |
| [claims/ledger.md](claims/ledger.md) | Claim ledger |

## Next action

**T0 — the data audit.** Nothing else runs until it passes. See [prompts/07-TASK-PROMPTS.md](prompts/07-TASK-PROMPTS.md).

Dataset: [Helsinki-NLP/mu-shroom](https://huggingface.co/datasets/Helsinki-NLP/mu-shroom) (CC-BY-4.0).
