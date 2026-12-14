#!/usr/bin/env bash
# Reproduce the CellRank 8-method Arabidopsis root analysis.
# All writes stay inside analysis/cellrank_arabidopsis/.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
WORK=$(cd "${HERE}/../.." && pwd)
PY=${PYTHON:-python3}
CR=${CELLRANK_PYTHON:-python3}

run() {
  ( cd "$WORK" && PYTHONDONTWRITEBYTECODE=1 "$@" )
}

echo "[00] input audit"
run "$PY" analysis/cellrank_arabidopsis/scripts/00_audit_inputs.py

echo "[01] graphs, Ms, scVelo rebuild, direct reproduction gate"
run "$PY" analysis/cellrank_arabidopsis/scripts/01_build_inputs.py

echo "[02] CellRank 2.0.7 kernels (isolated env)"
run "$CR" analysis/cellrank_arabidopsis/scripts/02_run_cellrank.py

echo "[03] aggregate and evaluate"
run "$PY" analysis/cellrank_arabidopsis/scripts/03_evaluate.py

echo "[04] supplementary figure"
run "$PY" analysis/cellrank_arabidopsis/scripts/04_figure.py

echo "DONE"
