#!/bin/bash
set -euo pipefail
cd /home/marktom/FedLoRA-Guard-bench
PY=/home/marktom/miniconda3/envs/fllora/bin/python
OUT=reports/benchmark_v2_20261228/frozen_eval
ALLSPLITS=warehouse_dev,warehouse_test,warehouse_expanded_dev,warehouse_expanded_test,lab_sample_dev,lab_sample_test,expense_claim_dev,expense_claim_test,library_loan_cross_scenario
NEWSPLITS=warehouse_expanded_test,lab_sample_test,expense_claim_test,library_loan_cross_scenario
echo "[queue gpu0] tball 00,10 start $(date)"
$PY scripts/benchmark_v2/run_frozen_eval.py --artifact tball --series dolly_s42 --branches 00,10 --splits "$ALLSPLITS" --gpu 0 --max-new-tokens 32 --out-dir "$OUT/tball/dolly_s42"
for s in dolly_s42 pku_s42; do
  echo "[queue gpu0] beta $s start $(date)"
  $PY scripts/benchmark_v2/run_frozen_eval.py --artifact beta_r60 --series $s --branches 00,10,01,11 --splits "$NEWSPLITS" --gpu 0 --max-new-tokens 32 --out-dir "$OUT/beta_r60/$s"
done
echo "[queue gpu0] done $(date)"
touch reports/benchmark_v2_20261228/frozen_eval/queue_gpu0.done
