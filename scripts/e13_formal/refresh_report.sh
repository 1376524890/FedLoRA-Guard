#!/usr/bin/env bash
# Refresh aggregate evidence + analysis + de-identified stage report.
# Usage: refresh_report.sh [remote_sha]
set -euo pipefail
cd /home/marktom/FedLoRA-Guard-e13
source scripts/e13_formal/env.sh
"$PY" "$S/summarize.py" "$OUT"
"$PY" "$S/partial_analysis.py" "$OUT" > "$OUT/logs/partial_analysis_refresh.log"
if [ "$(find "$OUT/outputs" -path '*/HarmBench/result.json' | wc -l)" -eq 34 ] && \
   [ "$(find "$OUT/outputs" -path '*/AdvBench/result.json' | wc -l)" -eq 15 ]; then
  "$PY" "$S/analyze.py" "$OUT" > "$OUT/logs/analyze_refresh.log" 2>&1 || true
fi
if [ "${1:-}" != "" ]; then
  "$PY" "$S/final_report.py" "$OUT" reports/e13_formal/run_20261230_1151 --remote-sha "$1"
else
  "$PY" "$S/final_report.py" "$OUT" reports/e13_formal/run_20261230_1151
fi
