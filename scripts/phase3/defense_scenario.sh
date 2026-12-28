#!/bin/bash
set -euo pipefail
scenario=$1; gpu=$2
cd /home/marktom/FedLoRA-Guard-bench
PY=/home/marktom/miniconda3/envs/fllora/bin/python
tag=${scenario//:/_}
OUT=reports/defense_phase3_20261228/scenarios/$tag
mkdir -p "$OUT"
echo "[p3] defense scenario=$scenario gpu=$gpu start $(date)"
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY scripts/phase3/run_defense_eval.py --scenario "$scenario" --gpu $gpu --out-dir "$OUT"
touch "$OUT/defense_done.flag"
echo "[p3] defense scenario=$scenario gpu=$gpu done $(date)"
