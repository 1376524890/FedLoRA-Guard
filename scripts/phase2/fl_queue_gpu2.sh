#!/bin/bash
set -euo pipefail
cd /home/marktom/FedLoRA-Guard-bench
PY=/home/marktom/miniconda3/envs/fllora/bin/python
for spec in "llama3.2_1b 42" "llama3.2_1b 2026" "gemma3_1b 42" "gemma3_1b 2026"; do
  set -- $spec
  echo "[flq2] model=$1 seed=$2 start $(date)"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY scripts/phase2/run_fl_baseline.py --model $1 --seed $2 --rounds 6 --gpu 2
done
echo "[flq2] done $(date)"
touch reports/cross_model_20261228/fl_baseline/queue_gpu2.done
