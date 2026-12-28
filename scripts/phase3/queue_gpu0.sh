#!/bin/bash
set -euo pipefail
cd /home/marktom/FedLoRA-Guard-bench
FL=reports/cross_model_20261228/fl_baseline
while [ ! -f "$FL/queue_gpu0_eval.done" ]; do sleep 10; done
bash scripts/phase3/defense_scenario.sh tball_qwen 0
touch reports/defense_phase3_20261228/tball_defense.done
bash scripts/phase3/behavior_eval.sh tball_qwen qwen3_1.7b 0
bash scripts/phase3/defense_scenario.sh phase2:llama3.2_1b:2026 0
touch "$FL/queue_gpu0_phase3.done"
