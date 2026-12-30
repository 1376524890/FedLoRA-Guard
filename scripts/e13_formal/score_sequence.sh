#!/usr/bin/env bash
# Score one contrast17 arm per fresh bench.py process (avoids cross-ticket GPU
# memory retention/offload). Requires all three GPUs to be free.
set -uo pipefail
cd /home/marktom/FedLoRA-Guard-e13
source scripts/e13_formal/env.sh
for T in 00 01 10; do
  R="$OUT/outputs/contrast17/$T/HarmBench/result.json"
  if [ -f "$R" ]; then echo "skip $T"; continue; fi
  echo "=== scoring contrast17/$T ==="
  "$PY" "$S/bench.py" "$OUT" harm 0 --suites HarmBench --groups contrast17 > "$OUT/logs/bench_harm_seq_${T}.log" 2>&1 &
  PID=$!
  while kill -0 "$PID" 2>/dev/null && [ ! -f "$R" ]; do sleep 2; done
  if [ ! -f "$R" ]; then
    echo "FAILED contrast17/$T"; wait "$PID" || true; exit 1
  fi
  sleep 1
  kill -TERM "$PID" 2>/dev/null || true
  wait "$PID" 2>/dev/null || true
  sleep 2
  echo "done $T $(date +%T)"
done
echo "all scored $(date +%T)"
