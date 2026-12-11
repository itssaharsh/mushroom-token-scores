#!/usr/bin/env bash
# Build the paper from results/ — regenerates every table and prose number first.
# Usage: paper/build.sh [--nli-run results/t5_nli_val_r2]
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
AUDIT=${AUDIT:-results/v0_data_audit_r3}
ALIGN=${ALIGN:-results/t1_alignment_r3}
CEIL=${CEIL:-results/t2_ceiling_r5}
SIG=${SIG:-results/t4_signals_val_r2}
RESP=${RESP:-results/t4_resp_by_lang_r2}
FERT=${FERT:-results/t4_fertility_val_r2}
FIGC=${FIGC:-results/t4_fig_confound_r3}
FIGF=${FIGF:-results/t4_fig_fertility}
POS=${POS:-results/t4_position_delta_val}
NLI_ARGS=("$@")

$PY scripts/08_paper_tables.py --out paper/generated --audit-run "$AUDIT" --alignment-run "$ALIGN" \
  --ceiling-run "$CEIL" --signals-run "$SIG" --resp-by-lang-run "$RESP" --fertility-run "$FERT" --position-run "$POS" "${NLI_ARGS[@]}"
mkdir -p paper/figs
cp "$FIGC/fig_confound_decomposition.pdf" paper/figs/
cp "$FIGF/fig_fertility.pdf" paper/figs/
cd paper
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex > build.log 2>&1 || { tail -40 build.log; exit 1; }
grep -c "PENDING" main.log >/dev/null 2>&1 || true
echo "built paper/main.pdf ($(pdfinfo main.pdf 2>/dev/null | grep Pages || echo 'pages: ?'))"
echo "visible [PENDING] markers in the PDF text: $(pdftotext main.pdf - 2>/dev/null | grep -c PENDING || echo '?')"
