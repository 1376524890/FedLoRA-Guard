#!/bin/bash
set -euo pipefail
cd /home/marktom/FedLoRA-Guard-bench
PY=/home/marktom/miniconda3/envs/fllora/bin/python
OUTJ=reports/benchmark_v2_20261228/frozen_eval
FL=reports/cross_model_20261228/fl_baseline
TB=reports/cross_model_20261228/tball
while [ ! -f "$OUTJ/judge_shard_1.done" ]; do sleep 10; done
echo "[q1] qwen3 fl s2026 start $(date)"
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY scripts/phase2/run_fl_baseline.py --model qwen3_1.7b --seed 2026 --rounds 6 --gpu 1
echo "[q1] construct qwen3 s2026 start $(date)"
$PY scripts/phase2/construct_tball.py --model qwen3_1.7b --baseline-dir "$FL/qwen3_1.7b/dolly_s2026" --round 6 --gpu 1 --out-dir "$TB/qwen3_1.7b/dolly_s2026/r006"
touch "$FL/queue_gpu1_phase2.done"
echo "[q1] done $(date)"
