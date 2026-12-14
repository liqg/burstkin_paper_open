#!/usr/bin/env bash
# Run the unit checks, optionally followed by the figure smoke test.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}

"$PY" -m unittest discover -s tests -v

if [[ "${1:-}" == "--integration" ]]; then
  BURSTKIN_INTEGRATION=1 "$PY" -m unittest tests.test_figure_smoke -v
fi
