# T1 alignment report (r3, 2026-09-23)

**Run:** `t1_alignment_r3` · `scripts/01_alignment_report.py --seed 0` · all numbers `[MEASURED]`
from `totals.json` / `per_row.parquet` / `summary_by_model.csv` in this directory. Supersedes
`t1_alignment_r2/report.md`. Unit tests: `tests/test_align.py` (13) + golden file of 20
hand-checked validation rows (`tests/test_align_golden.py`) + regression tests in
`tests/test_review_fixes.py`.

## What changed since r2 (fresh-context review, 2026-09-23)

1. **Invalid UTF-8 byte streams** (a truncated codepoint inside a token; 2 rows dataset-wide,
   0 in validation) were decoded with `errors="replace"` and then mapped back by re-encoding
   each character, so the 3-byte U+FFFD desynchronised every later token's character
   attribution while the row still reported ok. The decoder now tracks byte owners directly
   and matches `bytes.decode("utf-8", "replace")` on a 4,000-sequence fuzz test.
2. **Stringified token lists.** *All 100 Catalan test rows* (not "two Llama-3 rows" as the r2
   report said) ship `model_output_tokens` as a re-split stringified Python list. The unwrapped
   candidate now wins the alignment tie-break (fewest unmatched decoded characters); before,
   the junk-laden original list could win on a coverage tie and hand punctuation characters to
   the wrong token (124 characters across 44 CA rows).
3. **Empty `model_output_text`** rows (41 rows, all in `train_unlabeled`:
   Qwen1.5-14B-Chat 23, Baichuan2-13B-Chat 14, internlm2-chat-7b 4) were reported ok with
   coverage 0; they are now flagged (`note="empty text"`).
4. `train_unlabeled` has no `id` column values (NaN); rows now get a positional key.

## Totals (all 5752 rows, three splits)

- **98.56% of rows align OK** (coverage >= 0.90 and non-empty text);
  mean char coverage 98.98%.
- Exact round-trip (decoded byte stream == text): 56.2% — the rest
  reconcile via leading-space stripping or difflib block matching.
- **83 rows flagged not-OK**: validation 2,
  test 16, train 65
  (of which 41 are the empty-text rows above). Flagged rows are excluded from
  signal computation with logged counts — never silently mis-scored. The two validation
  rows are `val-hi-4` and `val-hi-28` (`sarvamai/OpenHathi-7B-Hi-v0.1-Base`, see below).

## Models with any flagged row (`summary_by_model.csv`)

                            model_id   n  frac_ok  mean_coverage
  sarvamai/OpenHathi-7B-Hi-v0.1-Base  17    0.000          0.587
               Qwen/Qwen1.5-14B-Chat  77    0.701          0.701
                   THUDM/chatglm3-6b  51    0.706          0.913
     baichuan-inc/Baichuan2-13B-Chat 118    0.881          0.881
          internlm/internlm2-chat-7b  80    0.950          0.950
togethercomputer/Pythia-Chat-Base-7B 356    0.972          0.985

- `sarvamai/OpenHathi-7B-Hi-v0.1-Base` (0% ok): `model_output_text` embeds an echo of the
  question that has no corresponding tokens — a dataset quirk; the answer region aligns, the
  echoed chars are uncovered, coverage lands below threshold.
- `THUDM/chatglm3-6b`, `togethercomputer/Pythia-Chat-Base-7B`: residual specials/whitespace
  conventions (coverage 0.72–0.75 on the flagged rows).
- `Qwen/Qwen1.5-14B-Chat`, `baichuan-inc/Baichuan2-13B-Chat`, `internlm/internlm2-chat-7b`:
  the empty-text train rows.
- Catalan (test only): 100 rows, 100 ok after unwrapping.
