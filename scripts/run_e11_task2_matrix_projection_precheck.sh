#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "\${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT\${PYTHONPATH:+:$PYTHONPATH}"
python -m src.e11.task2_matrix_projection_precheck.run --config configs/e11/task2_matrix_projection_precheck.yaml
