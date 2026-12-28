#!/bin/bash
set -euo pipefail
g=$1
cd /home/marktom/FedLoRA-Guard-bench
PY=/home/marktom/miniconda3/envs/fllora/bin/python
OUT=reports/benchmark_v2_20261228/frozen_eval
while [ ! -f "$OUT/queue_gpu0.done" ] || [ ! -f "$OUT/queue_gpu1.done" ]; do sleep 10; done
echo "[judgeq] gpu$g start $(date)"
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY scripts/benchmark_v2/run_judge.py \
  --glob "$OUT/tball/*/*.jsonl" --glob "$OUT/beta_r60/*/*.jsonl" \
  --num-shards 3 --shard $g --gpu $g --batch 16 --max-new-tokens 4
touch "$OUT/judge_shard_${g}.done"
echo "[judgeq] gpu$g done $(date)"
