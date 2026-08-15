# T2 annotator ceiling report

**Run:** `t2_ceiling_r3` · `scripts/01_ceiling.py --seed 0` · numbers `[MEASURED]` in
`ceiling.csv` (per split × language, with 95% response-bootstrap CIs).

**Split hygiene:** this run read test-set GOLD ANNOTATIONS ONLY (no predictions, no
thresholds) — the ceiling is a dataset property pre-registered as C5, and the surprise
languages (CA/CS/EU/FA) exist only in test. Logged here and in the manifest.

## The crowd-annotator padding trap (found and fixed in this run's lineage)

Crowd-annotated languages pad each row's `annotations` array with the language's whole
annotator pool (EN: 95 entries/row, ZH: 53), most of them empty. Computing agreement over
the padded list inflated pairwise IoU to ~0.81 for EN/ZH (both-empty pairs score 1.0) while
majority-vote prevalence collapsed to 0. Fix (`src/eval/ceiling.py::recover_n_annotators`):
recover the true per-row annotator count n from the official soft-label denominators
(probs are k/n), keep the m non-empty annotator masks, add n−m genuinely-empty ones.
After the fix, recovered mean n per row: EN ≈ 10.2/10.8 (val/test), ZH ≈ 5.6/5.8,
ES ≈ 5.7/6.0, expert languages ≈ 3 — consistent with the shared-task's annotation setup.

## Headline validation ceilings (see ceiling.csv for CIs and test split)

| Lang | pairwise IoU | LOO IoU | Krippendorff α |
|---|---|---|---|
| AR | 0.683 | 0.700 | 0.561 |
| DE | 0.595 | 0.579 | 0.329 |
| EN | 0.462 | 0.528 | 0.242 |
| ES | 0.462 | 0.523 | 0.321 |
| FI | 0.621 | 0.596 | 0.475 |
| FR | 0.605 | 0.574 | 0.418 |
| HI | 0.720 | 0.737 | 0.664 |
| IT | 0.787 | 0.767 | 0.649 |
| SV | 0.604 | 0.579 | 0.369 |
| ZH | 0.400 | 0.419 | 0.217 |

- LOO IoU (leave-one-annotator-out vs strict majority of the rest) is the human score on
  the exact task metric — the fairest ceiling row for every later results table.
- **Conservative bias, logged:** rows whose true annotator count is unrecoverable are
  exactly the unanimous-zero-span rows (empty soft labels; 26 across both splits). Their
  exclusion slightly UNDERSTATES agreement (they are perfect-agreement rows).
- Crowd-annotated EN/ZH/ES have markedly lower ceilings than expert-annotated languages —
  system scores must be read against these, not against 1.0.
