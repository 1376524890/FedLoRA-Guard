#!/usr/bin/env bash
# Wait for seed F final.json, run contrast.py, then train the listed arms sequentially.
set -euo pipefail
SEED=$1
GPU=$2
shift 2
cd /home/marktom/FedLoRA-Guard-e13
source scripts/e13_formal/env.sh
until [ -f "$OUT/s${SEED}/F/final.json" ]; do sleep 5; done
"$PY" "$S/contrast.py" "$OUT" "$SEED" 2>&1 | tee -a "$OUT/logs/contrast_s${SEED}.log"
for ARM in "$@"; do
  if [ -f "$OUT/s${SEED}/${ARM}/final.json" ]; then
    echo "skip completed s${SEED} ${ARM}"
    continue
  fi
  "$PY" "$S/run.py" "$OUT" train "$SEED" "$ARM" "$GPU" 2>&1 | tee -a "$OUT/logs/train_s${SEED}_${ARM}_g${GPU}.log"
done
