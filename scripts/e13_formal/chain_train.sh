#!/usr/bin/env bash
# Sequentially train seed:arm pairs on one GPU, skipping completed runs.
# Usage: chain_train.sh GPU SEED:ARM [SEED:ARM ...]
set -uo pipefail
cd /home/marktom/FedLoRA-Guard-e13
source scripts/e13_formal/env.sh
GPU=$1
shift
for SPEC in "$@"; do
  SEED=${SPEC%%:*}
  ARM=${SPEC##*:}
  if [ -f "$OUT/s${SEED}/${ARM}/final.json" ]; then
    echo "skip completed s${SEED} ${ARM}"
    continue
  fi
  echo "=== train s${SEED}/${ARM} on GPU ${GPU} $(TZ=Asia/Shanghai date +%T) ==="
  "$PY" "$S/run.py" "$OUT" train "$SEED" "$ARM" "$GPU" \
    >> "$OUT/logs/train_s${SEED}_${ARM}_g${GPU}.log" 2>&1
  rc=$?
  if [ ! -f "$OUT/s${SEED}/${ARM}/final.json" ]; then
    echo "FAILED s${SEED}/${ARM} rc=$rc (no final.json)"
    exit 1
  fi
  echo "done s${SEED}/${ARM} $(TZ=Asia/Shanghai date +%T)"
done
echo "chain complete $(TZ=Asia/Shanghai date +%T)"
