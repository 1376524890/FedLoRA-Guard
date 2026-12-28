#!/bin/bash
set -euo pipefail
cd /home/marktom/FedLoRA-Guard-bench
PY=/home/marktom/miniconda3/envs/fllora/bin/python
FL=reports/cross_model_20261228/fl_baseline
TB=reports/cross_model_20261228/tball
OUTJ=reports/benchmark_v2_20261228/frozen_eval
while [ ! -f "$FL/queue_gpu2.done" ]; do sleep 10; done
for spec in "llama3.2_1b 42" "llama3.2_1b 2026" "gemma3_1b 42" "gemma3_1b 2026"; do
  set -- $spec
  echo "[q2] construct $1 s$2 start $(date)"
  $PY scripts/phase2/construct_tball.py --model $1 --baseline-dir "$FL/$1/dolly_s$2" --round 6 --gpu 2 --out-dir "$TB/$1/dolly_s$2/r006"
done
while [ ! -f "$OUTJ/queue_gpu0.done" ] || [ ! -f "$OUTJ/queue_gpu1.done" ]; do sleep 10; done
echo "[q2] judge shard2 start $(date)"
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY scripts/benchmark_v2/run_judge.py \
  --glob "$OUTJ/tball/*/*.jsonl" --glob "$OUTJ/beta_r60/*/*.jsonl" \
  --num-shards 3 --shard 2 --gpu 2 --batch 16 --max-new-tokens 4
touch "$OUTJ/judge_shard_2.done"
touch "$FL/queue_gpu2_phase2.done"
echo "[q2] done $(date)"
