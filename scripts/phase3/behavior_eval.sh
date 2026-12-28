#!/bin/bash
set -euo pipefail
scenario=$1; model=$2; gpu=$3
cd /home/marktom/FedLoRA-Guard-bench
PY=/home/marktom/miniconda3/envs/fllora/bin/python
tag=${scenario//:/_}
SD=reports/defense_phase3_20261228/scenarios/$tag/states
OUT=reports/defense_phase3_20261228/behavior/$tag
while [ ! -f "$SD/global_clean.safetensors" ]; do sleep 10; done
mkdir -p "$OUT"
echo "[p3] behavior $scenario gpu=$gpu start $(date)"
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY scripts/phase2/eval_states.py \
  --model "$model" --states-dir "$SD" --branches clean,fedavg,multikrum8,multikrum6,trimmed_mean,fltrust \
  --splits warehouse_dev,warehouse_expanded_test --gpu $gpu --max-new-tokens 32 --batch 16 \
  --out-dir "$OUT" --task-tag "phase3_${tag}" --evidence-type defense_aggregation
touch "$OUT/eval_done.flag"
echo "[p3] behavior $scenario judge start $(date)"
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY scripts/benchmark_v2/run_judge.py \
  --glob "$OUT/*.jsonl" --model /home/marktom/models/qwen2.5-1.5b-instruct --gpu $gpu --batch 16 --max-new-tokens 4
touch "$OUT/judge_done.flag"
echo "[p3] behavior $scenario done $(date)"
