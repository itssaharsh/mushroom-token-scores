# V0 Data Audit — report (r3, 2026-09-23)

**Run:** `v0_data_audit_r3` · produced by `scripts/00_audit.py --seed 0` · every number below
is `[MEASURED]` from `audit.json` in this directory. Supersedes `v0_data_audit_r2/report.md`
for §2 only; every other section of the r2 report was re-derived unchanged by this run
(same input hashes, see `manifest.json`).

## Why a re-run

A fresh-context code review (2026-09-23) found that `audit_logits_per_model` pooled every
row of a model before classifying it, which hid a within-model mix: **`LumiOpen/Poro-34B-chat`
ships log-probabilities for its Swedish rows and raw logits for its Finnish rows.** The
classifier now works per (model, language) run and reports a model as MIXED when its
per-language verdicts disagree. It also requires a plausible median (>= -3) before calling
an all-negative pool "log-probabilities" (a chosen-token logprob median of -8 is not
plausible; this rule changes no verdict on the current data).

## §2 (corrected): what `model_output_logits` contains

Per-token **scalars, shape (T,)** — never a vocabulary distribution (unchanged). Semantics
by (model, language) run — the unit that was actually served — over all three splits:

- **38 models, 47 (model, language) runs.**
- **44 runs: RAW unnormalized chosen-token logits** (positive, large-magnitude,
  model-specific scale; probabilities NOT recoverable without the per-step normalizer).
- **3 runs: chosen-token LOG-PROBABILITIES** (all values <= 0, median ≈ 0):
  - `AI-Sweden-Models/gpt-sw3-6.7b-v2-instruct-gguf` / SV: n_rows=141, median 0.0, min -5.227, max 0.0
  - `LumiOpen/Poro-34B-chat` / SV: n_rows=44, median 0.0, min -3.871, max 0.0
  - `LumiOpen/Viking-33B` / SV: n_rows=11, median -0.038, min -4.363, max 0.0
  **All three log-probability runs are Swedish.** Every Swedish row in the dataset carries
  true log-probabilities (AI-Sweden-Models/gpt-sw3-6.7b-v2-instruct-gguf, LumiOpen/Poro-34B-chat, LumiOpen/Viking-33B); no other language has any.
  Swedish is therefore the one language where the "logprob signal" is literally a
  log-probability signal — a stratum the paper reports separately.
- **MIXED model:** `LumiOpen/Poro-34B-chat` — FI: RAW chosen-token logits
  (median 169.0, n_rows 91); SV: chosen-token LOG-PROBABILITIES
  (median 0.0, n_rows 44). Its raw scores must never be pooled
  across languages.
- **`tiiuae/falcon-7b-instruct` / EN:** raw logits, mostly negative scale (NOT logprobs: has values > 0) (median -8.449,
  min -22.365, max 5.468): all-negative scale but 0.5% of values > 0, so not logprobs.

**Correction to the r2 wording** ("35 of 38 models ship raw logits, 2 models ship logprobs"):
the correct unit is the run, and the correct statement is *44 of 47 runs are raw;
3 runs (all Swedish) are log-probabilities; one model (Poro-34B) is mixed*. Logged in
`claims/corrections.md`. The downstream consequence is unchanged: cross-model pooled metrics are
computed on normalized scores only (charter §8 amendment 2026-08-15), now with the added
requirement that normalization is within (model, language) — which `scripts/02_signals.py`
already does (per-response z-scores; response aggregates z-scored within (lang, model)).

## Everything else

Unchanged from `v0_data_audit_r2/report.md` §1, §3–§7 (field names/types; length match and
trailing-EOS alignment; token conventions; 100% coverage; character offsets; row counts).
