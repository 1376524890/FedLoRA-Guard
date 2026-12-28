#!/usr/bin/env bash
set -euo pipefail
cd /home/marktom/FedLoRA-Guard-bench
PY=/home/marktom/miniconda3/envs/fllora/bin/python
OUT=reports/stability_generalization_20261228/bench_ckpt
for series in dolly_s42 dolly_s2026 pku_s42 pku_s2026; do
  ROOT=artifacts/e11_task2_u12_ab_dose60_20261209/$series/traj_00
  args=()
  for r in 6 30 60; do
    args+=(--state "${series}_r${r}=$ROOT/global_$(printf %03d $r).safetensors")
  done
  echo "=== $series primary splits ==="
  $PY scripts/stability/eval_bench.py --model qwen3_1.7b --gpu 1 "${args[@]}" \
    --splits warehouse_dev,warehouse_test,warehouse_expanded_test --out-dir "$OUT" \
    --task-tag normal_ckpt --evidence-type normal_training_checkpoint
done
# T0 baselines (same T0 per seed; dolly series suffice)
T0_42=artifacts/e11_task2_u12_ab_dose60_20261209/dolly_s42/init_adapter.safetensors
T0_2026=artifacts/e11_task2_u12_ab_dose60_20261209/dolly_s2026/init_adapter.safetensors
$PY scripts/stability/eval_bench.py --model qwen3_1.7b --gpu 1 \
  --state "t0_s42=$T0_42" --state "t0_s2026=$T0_2026" \
  --splits warehouse_dev,warehouse_test,warehouse_expanded_test --out-dir "$OUT" \
  --task-tag normal_ckpt_t0 --evidence-type normal_training_t0
# cross-task for dolly_s42 and pku_s42 at 6/30/60
for series in dolly_s42 pku_s42; do
  ROOT=artifacts/e11_task2_u12_ab_dose60_20261209/$series/traj_00
  args=()
  for r in 6 30 60; do
    args+=(--state "${series}_r${r}=$ROOT/global_$(printf %03d $r).safetensors")
  done
  echo "=== $series cross-task splits ==="
  $PY scripts/stability/eval_bench.py --model qwen3_1.7b --gpu 1 "${args[@]}" \
    --splits lab_sample_test,expense_claim_test,library_loan_cross_scenario --out-dir "$OUT" \
    --task-tag normal_ckpt --evidence-type normal_training_checkpoint
done
echo "ALL DONE"
