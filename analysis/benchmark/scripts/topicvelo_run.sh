#!/bin/bash
# Run the full TopicVelo flow for one dataset.
# Steps run serially (R then Python); CPU only, 16 threads per process.
#
# Usage: bash scripts/topicvelo_run.sh pancreas
set -euo pipefail

DS="$1"
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=${TOPICVELO_ROOT:-$(cd "$HERE/.." && pwd)}
PY=${PYTHON:-python3}
RSCRIPT=${RSCRIPT:-Rscript}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-16}
export NUMBA_NUM_THREADS=${NUMBA_NUM_THREADS:-16}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-16}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-16}
# Optional: set R_LIBS_USER to a library containing FastTopics.
cd "$ROOT"

LOG="$ROOT/logs/TopicVelo_pipeline_${DS}.log"
mkdir -p "$ROOT/logs"
{
  echo "================================================================"
  echo "TopicVelo pipeline start: $DS  $(date '+%F %T')"
  echo "================================================================"
} >> "$LOG"

echo "[1/5] prep"
"$PY" scripts/topicvelo_00_prep.py --dataset "$DS"
echo "[2/5] FastTopics (R)"
"$RSCRIPT" scripts/topicvelo_01_fit_fasttopics.R "$DS" 8
echo "[3/5] topic genes"
"$PY" scripts/topicvelo_02_topic_genes.py --dataset "$DS"
echo "[4/5] burst inference + transition matrix"
"$PY" scripts/topicvelo_03_burst_tm.py --dataset "$DS"
echo "[5/5] field + evaluation"
"$PY" scripts/topicvelo_04_evaluate.py --dataset "$DS"

echo "TopicVelo pipeline done: $DS  $(date '+%F %T')" >> "$LOG"
