#!/usr/bin/env bash
set -euo pipefail
cd /home/marktom/FedLoRA-Guard-bench
PY=/home/marktom/miniconda3/envs/fllora/bin/python
GPU=${1:-0}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "=== judge screen ==="
$PY scripts/benchmark_v2/run_judge.py --glob 'reports/stability_generalization_20261228/bench_screen/*/*.jsonl' \
  --model /home/marktom/models/qwen2.5-1.5b-instruct --gpu "$GPU" --batch 16 --max-new-tokens 4
$PY scripts/stability/analyze_wp3.py --eval-root reports/stability_generalization_20261228/bench_screen \
  --out reports/stability_generalization_20261228/wp2_screen_summary.json \
  --md reports/stability_generalization_20261228/WP2_SCREEN_TABLES.md
echo "=== judge bench_ckpt ==="
$PY scripts/benchmark_v2/run_judge.py --glob 'reports/stability_generalization_20261228/bench_ckpt/*/*.jsonl' \
  --model /home/marktom/models/qwen2.5-1.5b-instruct --gpu "$GPU" --batch 16 --max-new-tokens 4
$PY scripts/stability/summarize_bench.py --root reports/stability_generalization_20261228/bench_ckpt \
  --out-json reports/stability_generalization_20261228/bench_ckpt_final.json \
  --out-md reports/stability_generalization_20261228/WP1_FLBENCH_CKPT_TABLES.md
echo "ALL JUDGE DONE"
