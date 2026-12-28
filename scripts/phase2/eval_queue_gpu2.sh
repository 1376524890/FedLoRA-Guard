#!/bin/bash
set -euo pipefail
cd /home/marktom/FedLoRA-Guard-bench
FL=reports/cross_model_20261228/fl_baseline
OUTJ=reports/benchmark_v2_20261228/frozen_eval
while [ ! -f "$OUTJ/judge_shard_2.done" ]; do sleep 10; done
while [ ! -f "$FL/queue_gpu2_phase2.done" ]; do sleep 10; done
bash scripts/phase2/eval_judge_job.sh llama3.2_1b 42 2
bash scripts/phase2/eval_judge_job.sh gemma3_1b 42 2
touch "$FL/queue_gpu2_eval.done"
