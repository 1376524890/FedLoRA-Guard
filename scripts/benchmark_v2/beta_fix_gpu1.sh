#!/bin/bash
set -euo pipefail
cd /home/marktom/FedLoRA-Guard-bench
PY=/home/marktom/miniconda3/envs/fllora/bin/python
OUT=reports/benchmark_v2_20261228/frozen_eval
S=warehouse_expanded_test,lab_sample_test,expense_claim_test,library_loan_cross_scenario
echo "[bfix1] pku_s2026 all branches start $(date)"
$PY scripts/benchmark_v2/run_frozen_eval.py --artifact beta_r60 --series pku_s2026 --branches 00,10,01,11 --splits "$S" --gpu 1 --out-dir "$OUT/beta_r60/pku_s2026"
touch "$OUT/queue_gpu1.done"
echo "[bfix1] done $(date)"
