#!/usr/bin/env bash
set -euo pipefail
cd /home/marktom/FedLoRA-Guard-bench
PY=/home/marktom/miniconda3/envs/fllora/bin/python
GPU=${1:?gpu}; MODEL=${2:?model}; ROUNDS=${3:-30}; CKPT=${4:-30}
D=artifacts/stability_generalization_20261228/common${ROUNDS}/${MODEL}_s42
[ -f "$D/global_$(printf %03d $CKPT).safetensors" ] || { echo "missing $D global_$CKPT"; exit 1; }
OUT=reports/stability_generalization_20261228/bench_common${ROUNDS}
mkdir -p "$OUT" reports/stability_generalization_20261228/val_loss_common
TAG=${MODEL}_r${CKPT}
echo "=== eval $TAG on GPU $GPU ==="
$PY scripts/stability/eval_bench.py --model "$MODEL" --gpu "$GPU" \
  --state "${TAG}=$D/global_$(printf %03d $CKPT).safetensors" \
  --splits warehouse_dev,warehouse_test,warehouse_expanded_test --out-dir "$OUT" \
  --task-tag common${ROUNDS}_normal --evidence-type normal_fl_${ROUNDS}round_common
$PY scripts/stability/eval_val_loss.py --model "$MODEL" --gpu "$GPU" \
  --state "init=$D/init_adapter.safetensors" --state "r${CKPT}=$D/global_$(printf %03d $CKPT).safetensors" \
  --out reports/stability_generalization_20261228/val_loss_common/${MODEL}_r${CKPT}.json
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY scripts/benchmark_v2/run_judge.py \
  --glob "$OUT/${TAG}/*.jsonl" --model /home/marktom/models/qwen2.5-1.5b-instruct --gpu "$GPU" --batch 16 --max-new-tokens 4
echo "EVAL DONE $TAG"
