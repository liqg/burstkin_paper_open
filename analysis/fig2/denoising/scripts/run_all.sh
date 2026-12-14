#!/usr/bin/env bash
# Rebuild the denoising panels end to end, one dataset at a time (avoids
# memory spikes).
#
# Run from this directory:
#   bash scripts/run_all.sh
#
# Every step is resumable: existing outputs are reused unless --force is passed
# through the individual scripts (delete the relevant file to recompute).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"
PY="${PY:-python3}"
DATASETS=(nasc_seq2 e14 pbmc pancreas)

mkdir -p ../results/matrices/real ../results/matrices/null \
         ../results/tables ../figures ../logs

for ds in "${DATASETS[@]}"; do
  echo "########## ${ds}: real ##########"
  "$PY" compute_real.py "$ds"
  echo "########## ${ds}: null simulation ##########"
  "$PY" simulate_null.py "$ds"
  echo "########## ${ds}: null NB2D training ##########"
  "$PY" train_null.py "$ds"
  echo "########## ${ds}: null metrics ##########"
  "$PY" metrics_null.py "$ds"
done

echo "########## assemble ##########"
"$PY" assemble_metrics.py
echo "########## plot ##########"
"$PY" plot_fig3.py
