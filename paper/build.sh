#!/usr/bin/env bash
# Build the paper from results/ — regenerates every table and prose number first.
# Usage: paper/build.sh   (TEX=main.tex for the older draft; extra args go to 08_paper_tables.py)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
AUDIT=${AUDIT:-results/v0_data_audit_r3}
ALIGN=${ALIGN:-results/t1_alignment_r3}
CEIL=${CEIL:-results/t2_ceiling_r5}
SIG=${SIG:-results/t4_signals_val_r2}
RESP=${RESP:-results/t4_resp_by_lang_r2}
FERT=${FERT:-results/t4_fertility_val_r2}
FIGC=${FIGC:-results/t8_fig_confound_labels}
FIGF=${FIGF:-results/t8_fig_fertility_labels}
POS=${POS:-results/t4_position_delta_val}
TEX=${TEX:-final.tex}
# T5-T7: judge, cascade, the single test run (charter amendment 2026-12-11)
T7_ARGS=(--nli-run results/t5_nli_val_r3 --judge-smoke-run results/t5_judge_smoke --judge-val-run results/t5_judge_val
  --judge-test-run results/t7_judge_test_r2 --cascade-val-run results/t6_cascade_val --cascade-test-run results/t7_cascade_test
  --eval-val-run results/t6_eval_val --eval-test-run results/t7_eval_test --nli-test-run results/t7_nli_test
  --fertility-test-run results/t7_fertility_test)
NLI_ARGS=("${T7_ARGS[@]}" "$@")

$PY scripts/08_paper_tables.py --out paper/generated --audit-run "$AUDIT" --alignment-run "$ALIGN" \
  --ceiling-run "$CEIL" --signals-run "$SIG" --resp-by-lang-run "$RESP" --fertility-run "$FERT" --position-run "$POS" "${NLI_ARGS[@]}"
mkdir -p paper/figs
cp "$FIGC/fig_confound_decomposition.pdf" paper/figs/
cp "$FIGF/fig_fertility.pdf" paper/figs/
cd paper
latexmk -pdf -interaction=nonstopmode -halt-on-error "$TEX" > build.log 2>&1 || { tail -40 build.log; exit 1; }
PDF="${TEX%.tex}.pdf"
echo "built paper/$PDF ($(pdfinfo "$PDF" 2>/dev/null | grep Pages || echo 'pages: ?'))"
echo "visible [PENDING] markers in the PDF text: $(pdftotext "$PDF" - 2>/dev/null | grep -c PENDING || true)"
