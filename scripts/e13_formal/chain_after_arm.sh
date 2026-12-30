#!/usr/bin/env bash
# Wait for a previous arm's final.json, then train the listed arms sequentially.
set -euo pipefail
SEED=$1
GPU=$2
PREV=$3
shift 3
cd /home/marktom/FedLoRA-Guard-e13
source scripts/e13_formal/env.sh
until [ -f "$OUT/s${SEED}/${PREV}/final.json" ]; do sleep 5; done
for ARM in "$@"; do
  if [ -f "$OUT/s${SEED}/${ARM}/final.json" ]; then
    echo "skip completed s${SEED} ${ARM}"
    continue
  fi
  "$PY" "$S/run.py" "$OUT" train "$SEED" "$ARM" "$GPU" 2>&1 | tee -a "$OUT/logs/train_s${SEED}_${ARM}_g${GPU}.log"
done
