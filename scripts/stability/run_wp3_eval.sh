#!/usr/bin/env bash
set -euo pipefail
cd /home/marktom/FedLoRA-Guard-bench
PY=/home/marktom/miniconda3/envs/fllora/bin/python
GPU=${1:?gpu}; MODEL=${2:?model}; shift 2
SPLITS=warehouse_dev,warehouse_test,warehouse_expanded_test,lab_sample_test,expense_claim_test,library_loan_cross_scenario
for tag in "$@"; do
  echo "=== eval $tag ($MODEL, GPU $GPU) ==="
  $PY scripts/stability/eval_fourstate.py --model "$MODEL" \
    --states-dir "artifacts/stability_generalization_20261228/construct/$tag" \
    --splits "$SPLITS" --gpu "$GPU" \
    --out-dir "reports/stability_generalization_20261228/eval/$tag" --tag "$tag" \
    --evidence-type single_round_constructed
done
echo "EVAL DONE $*"
