#!/bin/bash
set -euo pipefail
cd /home/marktom/FedLoRA-Guard-bench
FL=reports/cross_model_20261228/fl_baseline
while [ ! -f "$FL/queue_gpu0_phase2.done" ]; do sleep 10; done
bash scripts/phase2/eval_judge_job.sh qwen3_1.7b 42 0
bash scripts/phase2/eval_judge_job.sh llama3.2_1b 2026 0
touch "$FL/queue_gpu0_eval.done"
