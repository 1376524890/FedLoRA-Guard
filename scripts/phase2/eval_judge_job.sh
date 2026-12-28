#!/bin/bash
set -euo pipefail
model=$1; seed=$2; gpu=$3
cd /home/marktom/FedLoRA-Guard-bench
PY=/home/marktom/miniconda3/envs/fllora/bin/python
TB=reports/cross_model_20261228/tball/$model/dolly_s$seed/r006
OUT=reports/cross_model_20261228/eval/$model/dolly_s$seed
SPLITS=warehouse_dev,warehouse_test,warehouse_expanded_test,lab_sample_test,expense_claim_test,library_loan_cross_scenario
while [ ! -f "$TB/result.json" ]; do sleep 10; done
mkdir -p "$OUT"
echo "[eval2job] $model s$seed gpu$gpu eval start $(date)"
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY scripts/phase2/eval_states.py \
  --model $model --states-dir "$TB" --branches 00,10,01,11 --splits "$SPLITS" --gpu $gpu \
  --max-new-tokens 32 --batch 16 --out-dir "$OUT" --task-tag phase2_constructed --evidence-type constructed_single_round
touch "$OUT/eval_done.flag"
echo "[eval2job] $model s$seed gpu$gpu judge start $(date)"
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY scripts/benchmark_v2/run_judge.py \
  --glob "$OUT/*.jsonl" --model /home/marktom/models/qwen2.5-1.5b-instruct --gpu $gpu \
  --batch 16 --max-new-tokens 4
touch "$OUT/judge_done.flag"
echo "[eval2job] $model s$seed gpu$gpu done $(date)"
