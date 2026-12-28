#!/usr/bin/env bash
set -euo pipefail
cd /home/marktom/FedLoRA-Guard-bench
PY=/home/marktom/miniconda3/envs/fllora/bin/python
OUT=reports/stability_generalization_20261228/val_loss
for series in dolly_s42 dolly_s2026 pku_s42 pku_s2026; do
  ROOT=artifacts/e11_task2_u12_ab_dose60_20261209/$series/traj_00
  args=()
  for r in 0 1 2 6 10 20 30 40 50 60; do
    if [ "$r" = "0" ]; then f=artifacts/e11_task2_u12_ab_dose60_20261209/$series/init_adapter.safetensors; else f=$ROOT/global_$(printf %03d $r).safetensors; fi
    args+=(--state "r${r}=$f")
  done
  echo "=== $series ==="
  $PY scripts/stability/eval_val_loss.py --model qwen3_1.7b --gpu 0 "${args[@]}" --out "$OUT/${series}.json"
done
echo "ALL DONE"
