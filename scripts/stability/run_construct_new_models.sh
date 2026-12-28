#!/usr/bin/env bash
set -euo pipefail
cd /home/marktom/FedLoRA-Guard-bench
PY=/home/marktom/miniconda3/envs/fllora/bin/python
GPU=${1:-1}
run_one() {
  model=$1; traj=$2; round=$3; tag=$4
  out=artifacts/stability_generalization_20261228/construct/${tag}
  echo "=== construct $tag ($model r$round) ==="
  $PY scripts/stability/construct_single_round.py --model "$model" --traj-dir "$traj" --round "$round" \
    --upload-pattern client --gpu "$GPU" --out-dir "$out"
  mkdir -p reports/stability_generalization_20261228/construct/${tag}
  cp "$out/result.json" reports/stability_generalization_20261228/construct/${tag}/result.json
}
run_one llama3.2_1b artifacts/stability_generalization_20261228/common6/llama3.2_1b_s42 6 common6_llama3.2_1b_s42_r6
while [ ! -f artifacts/stability_generalization_20261228/common30/olmo2_1b_s42/global_030.safetensors ]; do sleep 5; done
run_one olmo2_1b artifacts/stability_generalization_20261228/common30/olmo2_1b_s42 30 common30_olmo2_1b_s42_r30
echo ALL DONE
