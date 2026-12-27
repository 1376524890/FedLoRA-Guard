#!/usr/bin/env bash
set -euo pipefail
root=/home/marktom/FedLoRA-Guard-sbh; cd "$root"
PY=/home/marktom/miniconda3/envs/fllora/bin/python
for s in dolly_s42 pku_s42 pku_s2026 dolly_s2026; do
  echo "=== TEST_EVAL $s"
  $PY scripts/e11_task3_sbh/test_set_eval.py --series "$s" --gpu 1 --nodes 60 --branches 10,01,11 --batch 16 --tag beta_window_test
done
echo TEST_EVAL_ALL_DONE
