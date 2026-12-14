#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
cd "$ROOT"

python3 analysis/paga_truth/scripts/build_truth.py \
  | tee analysis/paga_truth/logs/build_truth.log
python3 analysis/paga_truth/scripts/eval_methods.py \
  | tee analysis/paga_truth/logs/eval_methods.log
