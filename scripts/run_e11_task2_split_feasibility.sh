#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PYTHON="${PYTHON:-/home/marktom/miniconda3/envs/fllora/bin/python}"
export CUDA_VISIBLE_DEVICES=""
export PYTHONUNBUFFERED=1
exec "$PYTHON" -m src.e11.task2_continuous_ab.split_feasibility "$@"
