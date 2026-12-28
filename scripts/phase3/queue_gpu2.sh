#!/bin/bash
set -euo pipefail
cd /home/marktom/FedLoRA-Guard-bench
FL=reports/cross_model_20261228/fl_baseline
while [ ! -f "$FL/queue_gpu2_eval.done" ]; do sleep 10; done
bash scripts/phase3/defense_scenario.sh phase2:llama3.2_1b:42 2
bash scripts/phase3/behavior_eval.sh phase2:llama3.2_1b:42 llama3.2_1b 2
bash scripts/phase3/defense_scenario.sh phase2:gemma3_1b:42 2
bash scripts/phase3/behavior_eval.sh phase2:gemma3_1b:42 gemma3_1b 2
bash scripts/phase3/defense_scenario.sh phase2:gemma3_1b:2026 2
touch "$FL/queue_gpu2_phase3.done"
