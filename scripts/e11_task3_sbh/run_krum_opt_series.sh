#!/usr/bin/env bash
# usage: run_krum_opt_series.sh <series> <spec> <comma-rounds> [lam]
set -euo pipefail
series=$1; spec=$2; rounds=$3; lam=${4:-2.0}
root=/home/marktom/FedLoRA-Guard-sbh
cd "$root"
IFS=',' read -ra RS <<< "$rounds"
for r in "${RS[@]}"; do
  f="reports/e11_task3_single_branch_harmless_20261225/results/krum_w_opt/$series/$spec/result_r$(printf %03d "$r").json"
  if [ -f "$f" ]; then echo "skip $series $spec r$r"; continue; fi
  echo "=== $series $spec r=$r"
  PYTHONUNBUFFERED=1 /home/marktom/miniconda3/envs/fllora/bin/python scripts/e11_task3_sbh/krum_w_opt.py --series "$series" --spec "$spec" --round "$r" --lam "$lam"
done
