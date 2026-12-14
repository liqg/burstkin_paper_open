#!/usr/bin/env bash
# Reproduce Fig. 1 with the canonical Fig. 3 exact30 graph/UMAP/cluster8.
#
# Script 01 adopts and validates the Fig. 3 labels (no new clustering); the
# rest recomputes Moran's I, C4 DE, the marker panel and the plot cache.  It
# does NOT train or fit any model and does NOT run the ML pipeline: panels
# e/f read the prepared C4 refit in results/work_ml_c4.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJ=${FIG1_DIR:-$(cd "$HERE/.." && pwd)}
PY=${PYTHON:-python3}
RSCRIPT=${RSCRIPT:-Rscript}
LOG=${LOG_DIR:-$PROJ/logs}
mkdir -p "$LOG"
cd "$PROJ"

run_proj() {
  OMP_NUM_THREADS=${OMP_NUM_THREADS:-16} \
  NUMBA_NUM_THREADS=${NUMBA_NUM_THREADS:-16} \
  MKL_NUM_THREADS=${MKL_NUM_THREADS:-16} \
  OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-16} \
    "$PY" "$@"
}
run_r() {
  "$RSCRIPT" "$@"
}

# ---- adopt Fig3 graph/UMAP/cluster8, Moran, C4 DE, marker panel ----------
run_proj scripts/01_build_cluster8.py > "$LOG/01_build_cluster8.log" 2>&1
run_proj scripts/02_moran.py           > "$LOG/02_moran.log" 2>&1
run_proj scripts/03_cluster_de.py           > "$LOG/03_cluster_de.log" 2>&1
run_proj scripts/04_marker_panel.py    > "$LOG/04_marker_panel.log" 2>&1

# ---- ML tables must be present; this script never re-runs ML -------------
# Panels e/f: prepared C4 refit tables (read-only).
for f in work_ml_c4/ml_comparison.csv work_ml_c4/ml_comparison_summary.csv \
         work_ml_c4/ml_run_stats.csv; do
  if [ ! -f "$PROJ/results/$f" ]; then
    echo "ERROR: missing results/$f" >&2
    echo "The C4 ML refit is the Fig.1 e/f input and must not be re-run here." >&2
    exit 1
  fi
done

# ---- Fig. 1 cache and plot -----------------------------------------------
run_proj scripts/05_fig1_cache.py      > "$LOG/05_fig1_cache.log" 2>&1
run_r    scripts/06_fig1_plot.R        > "$LOG/06_fig1_plot.log" 2>&1

echo "Done. Figures -> $PROJ/figures/Fig1.png and Fig1.pdf"
