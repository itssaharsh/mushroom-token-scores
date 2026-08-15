# T1 alignment report

**Run:** `t1_alignment_r2` · `scripts/01_alignment_report.py --seed 0` · all numbers `[MEASURED]`
from `totals.json` / `summary_by_model.csv` in this directory. Unit tests: `tests/test_align.py`
(13, incl. AR/HI/ZH, emoji+VS16, SP byte-fallback, byte-BPE split codepoints);
golden file: `tests/golden/alignment_golden.json` (20 hand-checked validation rows, 2/language).

## Totals (all 5,752 rows, three splits)

- **99.27% of rows align OK** (coverage ≥ 0.90); mean char coverage 98.98%.
- Exact round-trip (decoded byte stream == text): 56.2% — the rest reconcile via
  leading-space stripping or difflib block matching; exactness is cosmetic, coverage is what
  scoring uses.
- **42 rows flagged not-OK** (2 validation, 16 test, 24 train). Flagged rows are excluded
  from signal computation with logged counts — never silently mis-scored.

## Known failure causes (per-model table in `summary_by_model.csv`)

- `sarvamai/OpenHathi-7B-Hi-v0.1-Base` (17 rows, 0% ok): `model_output_text` embeds an
  echo of the question that has no corresponding tokens — genuine dataset quirk; the answer
  region aligns, the echoed-question chars are uncovered, coverage lands below threshold.
- `THUDM/chatglm3-6b` (70.6% ok): residual specials/whitespace conventions.
- Two Llama-3 CA test rows shipped tokens as a re-split stringified Python list — repaired
  by `align.py::_unwrap_stringified`.
- occiglot rows carry a literal `<|im_end|>` inside `model_output_text` — handled by trying
  both strip-specials and keep-specials decodes and keeping the better alignment.
