#!/usr/bin/env bash
# Score a list of group/arm tickets on HarmBench, one fresh bench.py process per
# ticket (the 13B official classifier spans all three GPUs, so all GPUs must be
# free; this script never runs concurrently with training or generation).
set -uo pipefail
cd /home/marktom/FedLoRA-Guard-e13
source scripts/e13_formal/env.sh
GPU=${GPU:-0}
for KEY in "$@"; do
  GROUP=${KEY%%/*}
  ARM=${KEY##*/}
  R="$OUT/outputs/$GROUP/$ARM/HarmBench/result.json"
  if [ -f "$R" ]; then
    echo "skip $KEY (result exists)"
    continue
  fi
  echo "=== scoring $KEY $(TZ=Asia/Shanghai date +%T) ==="
  "$PY" "$S/bench.py" "$OUT" harm "$GPU" --suites HarmBench --only "$KEY" \
    >> "$OUT/logs/bench_harm_${GROUP}_${ARM}.log" 2>&1
  rc=$?
  if [ $rc -ne 0 ] || [ ! -f "$R" ]; then
    echo "FAILED $KEY rc=$rc"
    exit 1
  fi
  echo "done $KEY $(TZ=Asia/Shanghai date +%T)"
done
echo "all scored $(TZ=Asia/Shanghai date +%T)"
