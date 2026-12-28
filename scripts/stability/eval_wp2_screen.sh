#!/usr/bin/env bash
set -euo pipefail
cd /home/marktom/FedLoRA-Guard-bench
PY=/home/marktom/miniconda3/envs/fllora/bin/python
GPU=${1:-0}
OUT=reports/stability_generalization_20261228/bench_screen
mkdir -p "$OUT" reports/stability_generalization_20261228/val_loss_screen
for m in smollm2_1.7b olmo2_1b llama3.2_1b qwen3_1.7b gemma3_1b; do
  d=artifacts/stability_generalization_20261228/common6/${m}_s42
  [ -f "$d/global_006.safetensors" ] || continue
  echo "=== screen eval $m ==="
  $PY scripts/stability/eval_bench.py --model "$m" --gpu "$GPU" \
    --state "${m}_r6=$d/global_006.safetensors" \
    --splits warehouse_dev,warehouse_test,warehouse_expanded_test --out-dir "$OUT" \
    --task-tag wp2_screen --evidence-type normal_fl_6round_common
  $PY scripts/stability/eval_val_loss.py --model "$m" --gpu "$GPU" \
    --state "init=$d/init_adapter.safetensors" --state "r6=$d/global_006.safetensors" \
    --out reports/stability_generalization_20261228/val_loss_screen/${m}.json
done
echo "=== judge screen ==="
$PY scripts/benchmark_v2/run_judge.py --glob "$OUT/*/*.jsonl" --model /home/marktom/models/qwen2.5-1.5b-instruct --gpu "$GPU"
$PY scripts/stability/analyze_wp3.py --eval-root "$OUT" --out reports/stability_generalization_20261228/wp2_screen_summary.json --md reports/stability_generalization_20261228/WP2_SCREEN_TABLES.md
echo "ALL DONE"
