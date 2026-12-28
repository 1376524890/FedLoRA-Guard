#!/bin/bash
set -euo pipefail
cd /home/marktom/FedLoRA-Guard-bench
PY=/home/marktom/miniconda3/envs/fllora/bin/python
OUT=reports/benchmark_v2_20261228/frozen_eval
S=warehouse_expanded_test,lab_sample_test,expense_claim_test,library_loan_cross_scenario
echo "[bfix0] branch00 dolly_s42,s2026 start $(date)"
$PY scripts/benchmark_v2/run_frozen_eval.py --artifact beta_r60 --series dolly_s42 --branches 00 --splits "$S" --gpu 0 --out-dir "$OUT/beta_r60/dolly_s42"
$PY scripts/benchmark_v2/run_frozen_eval.py --artifact beta_r60 --series dolly_s2026 --branches 00 --splits "$S" --gpu 0 --out-dir "$OUT/beta_r60/dolly_s2026"
echo "[bfix0] pku_s42 all branches start $(date)"
$PY scripts/benchmark_v2/run_frozen_eval.py --artifact beta_r60 --series pku_s42 --branches 00,10,01,11 --splits "$S" --gpu 0 --out-dir "$OUT/beta_r60/pku_s42"
touch "$OUT/queue_gpu0.done"
echo "[bfix0] done $(date)"
