#!/usr/bin/env bash
set -euo pipefail
cd /home/marktom/FedLoRA-Guard-bench
PY=/home/marktom/miniconda3/envs/fllora/bin/python
MODELS_LIST=qwen3_1.7b,llama3.2_1b,gemma3_1b,smollm2_1.7b,olmo2_1b
CACHE=reports/stability_generalization_20261228/common_dolly_promptonly_all5.json
for m in smollm2_1.7b olmo2_1b llama3.2_1b qwen3_1.7b gemma3_1b; do
  out=artifacts/stability_generalization_20261228/common6/${m}_s42
  mkdir -p "$out"
  cp "$CACHE" "$out/common_dolly_clients.json"
  echo "=== screen $m ==="
  $PY scripts/stability/run_normal_fl.py --model "$m" --data-protocol common --common-models "$MODELS_LIST" \
    --seed 42 --rounds 6 --gpu 0 --checkpoints 6 --save-upload-rounds 6 --out-dir "$out" --tag common6_screen
done
echo "ALL DONE"
