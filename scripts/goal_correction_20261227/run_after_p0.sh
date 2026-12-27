#!/usr/bin/env bash
set -u
PY=/home/marktom/miniconda3/envs/fllora/bin/python
cd /home/marktom/FedLoRA-Guard-goal
GPU="$1"; shift
WAIT_SESS="$1"; shift
while tmux has-session -t "$WAIT_SESS" 2>/dev/null; do sleep 20; done
LOG="reports/goal_correction_20261227/logs/p0p1p2_gpu${GPU}.log"
{
  echo "[after_p0] GPU${GPU} start $(date)"
  for series in "$@"; do
    if [[ "$series" == subset:* ]]; then
      s="${series#subset:}"
      echo "[after_p0] normal_subset $s"
      $PY scripts/goal_correction_20261227/p1_normal_subset.py --series "$s" --gpu "$GPU" 2>&1
    else
      echo "[after_p0] beta_test_official $series"
      $PY scripts/goal_correction_20261227/p0_beta_test_official.py --series "$series" --gpu "$GPU" --branches 11 2>&1
    fi
  done
  echo "[after_p0] GPU${GPU} done $(date)"
} 2>&1 | tee "$LOG"
