# 04 — IMPLEMENTATION SPEC

Small, boring, testable. Every module is independently runnable and writes to `results/<run_id>/`.

---

## Layout

```
src/
  data/
    load.py            download + cache Mu-SHROOM; return typed records
    audit.py           ★ V0 gate — the blocking data audit
    schema.py          dataclass/pydantic record definition; validate on load
    align.py           ★ token ↔ character offset projection
  signals/
    base.py            Signal protocol: (Record) -> np.ndarray[char_score]
    logprob.py         mean/min/geomean/k-worst/windowed/normalized variants
    entropy.py         GATED on audit result; raises if distributions unavailable
    confounds.py       unigram-freq, function-word, entity, position baselines
    external.py        CCP / Focus adapters (prefer LM-Polygraph, don't reimplement)
  baselines/
    judge.py           LLM judge; prompt variants; disk cache; cost accounting
    nli.py             multilingual NLI entailment
    sampling.py        (stretch) SelfCheckGPT-style
  eval/
    metrics.py         IoU, Spearman rho, AUROC, AUPRC, AURC, ECE, span P/R/F1
    ceiling.py         inter-annotator agreement
    stats.py           bootstrap CIs (response-level), DeLong, Holm-Bonferroni
    cascade.py         router + budget sweep + random/oracle ablations
    residualize.py     confound regression
  report/
    tables.py  figures.py
scripts/
  00_audit.py  01_ceiling.py  02_signals.py  03_baselines.py
  04_cascade.py  05_test_run.py  06_report.py
tests/
```

## Core contracts

**Record** (validated on load — fail loudly on schema drift):
```python
id: str; lang: str; model_id: str
model_input: str; model_output_text: str
model_output_tokens: list[str] | None
model_output_logits: list[float] | list[list[float]] | None   # ← audit decides
soft_labels: list[dict]      # {start, end, prob}
hard_labels: list[list[int]] # [[start, end], ...]
annotations: list[dict] | None
wikipedia_url: str | None
```

**Signal protocol** — every signal returns a per-character score array of length `len(model_output_text)`, higher = more likely hallucinated. Uniform interface means every metric works on every method with no special-casing.
```python
def score(record: Record) -> np.ndarray:  # shape (len(text),), float
```

## ★ `align.py` — the module most likely to silently ruin everything

Projects token-level scores onto character positions. Non-negotiable requirements:

- Handle SentencePiece `▁`, byte-BPE `Ġ`, and leading-space conventions.
- Work in **Python string character indices** — confirm gold offsets are character not byte offsets during the audit, and convert if needed.
- **Round-trip assertion:** `"".join(detokenize(tokens)) == model_output_text` — report the exact pass rate per `model_id`. Drop or flag non-conforming rows; never silently mis-align.
- **Unit tests on Arabic, Hindi, and Chinese specifically**, plus at least one string with emoji/combining marks. Latin-only tests will pass while the pipeline is broken for 4 languages.
- When a token spans multiple characters, broadcast its score to all of them; when characters have no token (whitespace normalization), interpolate or mask — decide once, document it, apply everywhere.

Write a golden-file test: 20 hand-checked examples across scripts, committed.

## `audit.py` — the V0 gate

Prints and saves a report answering every checkbox in [01-GUARDRAILS.md](01-GUARDRAILS.md) §3. Crucially, it must **classify what `model_output_logits` is** by inspecting values:

```
all values <= 0, shape (T,)              → chosen-token LOG-probabilities
values in [0,1], shape (T,)              → chosen-token probabilities
unbounded reals, shape (T,)              → raw chosen-token logits (no normalizer → probs NOT recoverable)
shape (T, V)                             → full distribution → entropy computable
```

Exit code non-zero if the class cannot be determined. **Nothing downstream runs until this passes.**
If the answer is "chosen-token scalars", write the consequence into [00-CHARTER.md](00-CHARTER.md) §8 as a dated amendment and pick one: drop entropy, or regenerate outputs locally for the open-weight `model_id`s.

## `judge.py` — must be a *strong* baseline

A weak judge baseline makes the whole paper (and patent) worthless — see [01-GUARDRAILS.md](01-GUARDRAILS.md) §7.3.

- Give it the reference document, clear span-output instructions, and a sane token budget.
- ≥2 prompt variants; pick on validation; report both.
- Structured output (JSON spans) with a parser that **counts and logs parse failures** rather than dropping them silently.
- Disk cache keyed by `hash(model, prompt, params)`.
- Record `prompt_tokens`, `completion_tokens`, latency, and USD per call into `cost.json`.
- Use current Claude models; consult the `claude-api` skill for model IDs and pricing rather than hardcoding from memory.

## Testing requirements

- Metric implementations validated against the official Mu-SHROOM scorer from the participant kit on ≥50 examples — **must match to 1e-6**. Do not trust a reimplemented IoU.
- Property tests: perfect prediction → IoU 1.0; inverted scores → AUROC = 1 − original; constant score → ρ ≈ 0, AUROC = 0.5.
- Alignment round-trip tests (above).
- Bootstrap CI sanity: known-distribution simulation covers at the nominal rate.
- Every `scripts/*.py` runs end-to-end on a 20-row smoke subset in CI.

## Engineering rules

- No notebook output reaches the paper. Notebooks explore; scripts produce.
- No global mutable state; every script is `python scripts/XX.py --config configs/x.yaml --seed 0`.
- Fail loudly. No bare `except:`. No silent `.fillna(0)` on a metric input — a missing score is an error, not a zero.
- Log N at every stage. If N changes between stages, that must be explained in the log line.
- Type hints + `ruff` + `mypy` on `src/`.
