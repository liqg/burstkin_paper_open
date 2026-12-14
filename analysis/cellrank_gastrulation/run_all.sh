#!/usr/bin/env bash
# Reproduce the CellRank 8-method gastrulation sub300 analysis.
# All writes stay inside analysis/cellrank_gastrulation/.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
WORK=$(cd "${HERE}/../.." && pwd)
PY=${PYTHON:-python3}
CR=${CELLRANK_PYTHON:-python3}

run() {
  ( cd "$WORK" && PYTHONDONTWRITEBYTECODE=1 "$@" )
}

echo "[00] input audit"
run "$PY" analysis/cellrank_gastrulation/scripts/00_audit_inputs.py

echo "[01] native graphs"
for m in scvelo unitvelo cell2fate velocyto; do
  run "$PY" analysis/cellrank_gastrulation/scripts/01_build_native_graphs.py \
    --method "$m"
done

echo "[02] common graph, Ms, kernel plan"
run "$PY" analysis/cellrank_gastrulation/scripts/02_build_common_inputs.py

echo "[03] CellRank 2.0.7 kernels (isolated env)"
run "$CR" analysis/cellrank_gastrulation/scripts/03_run_cellrank.py --force

echo "[04] aggregate and evaluate"
run "$PY" analysis/cellrank_gastrulation/scripts/04_evaluate.py

echo "[04b] re-score against the unified T1+T2 truth"
run "$PY" analysis/cellrank_gastrulation/scripts/06_rescore_unified_truth.py

echo "[05] supplementary figure"
run "$PY" analysis/cellrank_gastrulation/scripts/05_figure.py

echo "DONE"
