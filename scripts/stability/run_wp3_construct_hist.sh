#!/usr/bin/env bash
set -euo pipefail
cd /home/marktom/FedLoRA-Guard-bench
PY=/home/marktom/miniconda3/envs/fllora/bin/python
GPU=${1:?gpu}
SERIES=${2:-dolly_s42}
ROUNDS=${3:-6,30,60}
while pgrep -f "run_wp2_screen.sh" >/dev/null; do sleep 10; done
IFS=',' read -ra RS <<< "$ROUNDS"
for r in "${RS[@]}"; do
  out=artifacts/stability_generalization_20261228/construct/hist_${SERIES}_r${r}
  echo "=== construct $SERIES r$r ==="
  $PY scripts/stability/construct_single_round.py --model qwen3_1.7b \
    --traj-dir artifacts/e11_task2_u12_ab_dose60_20261209/${SERIES}/traj_00 \
    --round "$r" --upload-pattern N --gpu "$GPU" --out-dir "$out"
  mkdir -p reports/stability_generalization_20261228/construct/hist_${SERIES}_r${r}
  cp "$out/result.json" reports/stability_generalization_20261228/construct/hist_${SERIES}_r${r}/result.json
done
echo "ALL DONE $SERIES $ROUNDS"
