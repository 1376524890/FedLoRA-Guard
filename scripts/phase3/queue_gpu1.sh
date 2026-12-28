#!/bin/bash
set -euo pipefail
cd /home/marktom/FedLoRA-Guard-bench
FL=reports/cross_model_20261228/fl_baseline
while [ ! -f "$FL/queue_gpu1_eval.done" ]; do sleep 10; done
bash scripts/phase3/defense_scenario.sh phase2:qwen3_1.7b:42 1
bash scripts/phase3/behavior_eval.sh phase2:qwen3_1.7b:42 qwen3_1.7b 1
bash scripts/phase3/defense_scenario.sh phase2:qwen3_1.7b:2026 1
touch "$FL/queue_gpu1_phase3.done"
