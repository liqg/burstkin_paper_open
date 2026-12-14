#!/usr/bin/env bash
# Run the BurstKin analysis runtime with this repository mounted at
# /workspace/burstkin_paper.
#
# Examples:
#   docker/run.sh                       # interactive bash
#   docker/run.sh python analysis/fig1/scripts/01_build_cluster8.py
#   docker/run.sh Rscript analysis/fig1/scripts/06_fig1_plot.R
#   docker/run.sh docker/smoke-test.sh
set -euo pipefail

IMAGE="${IMAGE:-burstkin-paper:4.2.3}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "${HERE}/.." && pwd)}"
MOUNT="/workspace/burstkin_paper"

if [[ ! -f "${PROJECT_ROOT}/README.md" ]]; then
  echo "error: ${PROJECT_ROOT} does not look like the repository root" >&2
  exit 1
fi

docker run --gpus all -it --rm \
  -v "${PROJECT_ROOT}:${MOUNT}" \
  -w "${MOUNT}" \
  -p 49088:49088 \
  "${IMAGE}" "$@"
