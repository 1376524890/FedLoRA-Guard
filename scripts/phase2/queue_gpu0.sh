#!/bin/bash
set -euo pipefail
cd /home/marktom/FedLoRA-Guard-bench
PY=/home/marktom/miniconda3/envs/fllora/bin/python
OUTJ=reports/benchmark_v2_20261228/frozen_eval
FL=reports/cross_model_20261228/fl_baseline
TB=reports/cross_model_20261228/tball
LOG=reports/cross_model_20261228/logs
while [ ! -f "$OUTJ/judge_shard_0.done" ]; do sleep 10; done
echo "[q0] qwen3 fl s42 start $(date)"
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY scripts/phase2/run_fl_baseline.py --model qwen3_1.7b --seed 42 --rounds 6 --gpu 0
echo "[q0] construct qwen3 s42 start $(date)"
$PY scripts/phase2/construct_tball.py --model qwen3_1.7b --baseline-dir "$FL/qwen3_1.7b/dolly_s42" --round 6 --gpu 0 --out-dir "$TB/qwen3_1.7b/dolly_s42/r006"
touch "$FL/queue_gpu0_phase2.done"
echo "[q0] done $(date)"
