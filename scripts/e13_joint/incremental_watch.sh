#!/usr/bin/env bash
# Bounded incremental aggregator inside this work directory only.
# Re-checks E12 verified receipts every 20 minutes until the frozen 8h deadline.
# It never launches GPU jobs, never modifies E12, never commits/pushes.
set -uo pipefail
cd /home/marktom/FedLoRA-Guard-e13-joint
export TMPDIR="$PWD/.work/e13_joint/temp"
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
mkdir -p .work/e13_joint/temp .work/e13_joint/logs .work/e13_joint/state
PY=/home/marktom/miniconda3/envs/fllora/bin/python
SOURCE=/home/marktom/FedLoRA-Guard-e12/.work/e12
LOG=.work/e13_joint/logs/incremental_watch.log
DEADLINE="2026-12-30T11:34:19+08:00"
echo "[$(date -Iseconds)] incremental watcher start deadline=$DEADLINE" >> "$LOG"
last_sig=$(find "$SOURCE/completed" -name '*.json' -printf '%p %s %T@\n' 2>/dev/null | sort | sha256sum | awk '{print $1}')
while true; do
  now=$(date -Iseconds)
  if ! "$PY" - "$now" "$DEADLINE" <<'PYEOF'
import sys
from datetime import datetime
sys.exit(0 if datetime.fromisoformat(sys.argv[1]) < datetime.fromisoformat(sys.argv[2]) else 1)
PYEOF
  then
    echo "[$(date -Iseconds)] deadline reached; exiting" >> "$LOG"
    break
  fi
  if [ -e "$SOURCE/STOP" ] || [ -e "$SOURCE/PAUSE" ]; then
    echo "[$(date -Iseconds)] STOP/PAUSE present in $SOURCE; exiting" >> "$LOG"
    break
  fi
  sig=$(find "$SOURCE/completed" -name '*.json' -printf '%p %s %T@\n' 2>/dev/null | sort | sha256sum | awk '{print $1}')
  if [ "$sig" != "$last_sig" ]; then
    echo "[$(date -Iseconds)] receipt signature $sig -> rebuilding derived tables" >> "$LOG"
    "$PY" scripts/e13_joint/check_environment.py >> "$LOG" 2>&1
    "$PY" scripts/e13_joint/analyze_behavior.py >> "$LOG" 2>&1
    "$PY" scripts/e13_joint/build_report.py >> "$LOG" 2>&1
    "$PY" scripts/e13_joint/finalize.py >> "$LOG" 2>&1
    last_sig="$sig"
  fi
  # sleep 1200s in 30s chunks so deadline/STOP is honored promptly
  for _ in $(seq 1 40); do
    sleep 30
    if [ -e "$SOURCE/STOP" ] || [ -e "$SOURCE/PAUSE" ]; then
      echo "[$(date -Iseconds)] STOP/PAUSE observed during sleep; exiting" >> "$LOG"
      exit 0
    fi
  done
done
echo "[$(date -Iseconds)] incremental watcher exit" >> "$LOG"
