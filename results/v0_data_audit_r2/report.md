# V0 Data Audit — report

**Run:** `v0_data_audit_r2` · produced by `scripts/00_audit.py --seed 0` · every number below
is `[MEASURED]` from `audit.json` / `coverage_by_lang_model.csv` in this directory.
Dataset: `Helsinki-NLP/mu-shroom`, config `all`, parquet files (sha256 in `manifest.json`).

## Checkbox answers (01-GUARDRAILS.md §3)

### 1. Field names and types
All three splits carry: `id` (absent → NaN in `train_unlabeled`), `lang`, `model_id`,
`model_input`, `model_output_text`, `model_output_tokens` (array of str),
`model_output_logits` (array of float64), `soft_labels` (array of `{start, prob, end}` dicts),
`hard_labels` (array of `[start, end]` int arrays), `annotations`
(array of `{annotator_id, labels: [[start, end], ...]}` dicts), `wikipedia_url`.
Full dtype/example table: `audit.json → fields`.

### 2. What `model_output_logits` actually contains — THE HEADLINE FINDING

**Per-token scalars, shape (T,) — never a full vocabulary distribution.** No nested row
exists anywhere in the 5,752 rows. **Entropy over the vocabulary is NOT computable from
this dataset.**

Semantics are **heterogeneous per `model_id`** (`audit.json → logits_per_model`):

- **35 of 38 models: RAW unnormalized chosen-token logits.** Overwhelmingly positive values;
  e.g. Meta-Llama-3-8B-Instruct: median 24.0, 100% of values > 0;
  LumiOpen/Poro-34B-chat: median 143, max 640. Global range across dataset: [−533.4, 1449.6].
  **Without the per-step normalizer (logsumexp over the vocabulary), probabilities are NOT
  recoverable from these values.**
- **2 models ship chosen-token LOG-probabilities** (all values ≤ 0, median ≈ 0; llama.cpp-style
  GGUF exports): `AI-Sweden-Models/gpt-sw3-6.7b-v2-instruct-gguf`, `LumiOpen/Viking-33B`.
- **1 model ambiguous-but-raw**: `tiiuae/falcon-7b-instruct` — mostly negative scale
  (median −8.5) but 0.5% of values > 0, which disqualifies logprobs. Classified raw.

Raw value samples: `audit.json → logits.samples`.

### 3. `len(model_output_tokens) == len(model_output_logits)`
- validation: **100.0%** (499/499)
- test: **92.9%** — all observed mismatches are `n_logits = n_tokens + 1`
- train_unlabeled: **86.3%** — same off-by-one pattern (`audit.json → offbyone`)

**Alignment direction resolved empirically** (`audit.json → prefix_alignment`): among 2,153
row pairs sharing (model_id, model_input, first-5 output tokens), **2,107 have identical
first-5 logits and 0 are consistent with a one-position shift**. Therefore `logits[i]`
corresponds to `tokens[i]` and the extra element in off-by-one rows is **trailing**
(the final/EOS scoring step). The 46 residual non-identical pairs are unexplained
(tolerance/numeric noise candidates) and are flagged, not ignored.

### 4. Do tokens concatenate to `model_output_text`?
Direct `"".join(tokens) == text` holds for almost no model (only the two GGUF Mistral-family
exports partially: 33% / 80%). Tokens carry surface conventions per model:
SentencePiece `▁` (≈20 models), byte-BPE `Ġ/Ċ` (≈12 models incl. Llama-3\*, Qwen\*, falcon,
Pythia, aya), plain-text pieces (GGUF exports). Naive per-convention decodes recover the text
exactly for only a minority of rows (`audit.json → concat`) — full reconciliation (specials
stripping, leading-space handling) is exactly the T1 alignment task.

### 5. Coverage
**100% of rows in every split have non-null, non-empty `model_output_tokens` and
`model_output_logits`** — including closed-weight-looking entries; every `model_id` present
is an open-weight HF checkpoint. Full per-(split, lang, model) table:
`coverage_by_lang_model.csv`.

### 6. Label offsets: character or byte?
**Character indices.** Evidence (`audit.json → offsets`): across all languages, **0 of 7,678
spans** have `end > len(text)` in characters, while a byte interpretation would split a UTF-8
codepoint mid-sequence in **1,785/2,171 ZH spans, 257/374 AR spans, 242/295 HI spans**, and
char-slices of AR/HI/ZH examples are clean meaningful strings while byte-slices are mojibake.

Label schema facts:
- `soft_labels`: `{start, end, prob}`, prob ∈ (0, 1]; validation 496/499 non-empty, 3 empty
  (= annotated as containing no hallucination — empty ≠ missing).
- `hard_labels`: `[[start, end], ...]`; validation 478 non-empty / 21 empty; test 1,845 / 57.
- `annotations`: per-annotator span lists — present for **all** labeled rows (val 499, test
  1,902) → the T2 annotator-ceiling computation is feasible. In `train_unlabeled` the field
  is a stub (`annotator_id: ''`, empty labels): train is genuinely unlabeled.
- **Test labels are present in the public release** (1,879/1,902 rows with non-empty
  soft_labels). Split hygiene is therefore purely procedural discipline on our side.

### 7. Row counts vs claims
- validation: 499 total — 50/lang for AR DE EN ES FI FR HI IT ZH, **SV = 49**. This resolves
  the "500 vs 499" card/paper discrepancy: one Swedish row short.
- test: 1,902 — 150/lang for the 10 main languages (except EN 154, ES 152, SV 147) and
  ~100 for surprise CA CS EU FA (99–100).
- train_unlabeled: 3,351 — EN 809, ES 492, FR 1850, **zh 200 (lowercase!)**.
- ⚠️ `lang` codes are UPPERCASE everywhere except `zh` in train_unlabeled →
  normalize case on load.

## Consequences (recorded as charter amendment 2026-08-15)

1. **Entropy signal family: EXCLUDED.** Full distributions are unavailable; regenerating
   outputs for 38 models (up to 34B params) exceeds the charter's compute budget
   (≤ 1 GPU-day). Not silently substituted.
2. **"Logprob" signals are, for 35/38 models, computed on raw unnormalized chosen-token
   logits.** All signal definitions must therefore include per-response / per-model
   normalization (rank or z-score) to be comparable across models; cross-model pooled
   metrics are only valid on normalized scores. Per-model stratified reporting (already in
   03-PROTOCOL.md §4) is mandatory, not optional.
3. Rows with trailing extra logit: drop the final logit (it has no corresponding emitted
   token); never drop the row.
4. Alignment (T1) must handle three surface conventions: SentencePiece `▁`, byte-BPE `Ġ/Ċ`,
   GGUF plain pieces.
