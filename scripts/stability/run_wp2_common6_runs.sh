#!/usr/bin/env bash
set -euo pipefail
cd /home/marktom/FedLoRA-Guard-bench
PY=/home/marktom/miniconda3/envs/fllora/bin/python
GPU=${1:-0}
MODELS_LIST=qwen3_1.7b,llama3.2_1b,gemma3_1b,smollm2_1.7b,olmo2_1b
CACHE=reports/stability_generalization_20261228/common_dolly_promptonly_all5.json
shift || true
for spec in "$@"; do
  m=${spec%:*}; seed=${spec#*:}
  out=artifacts/stability_generalization_20261228/common6/${m}_s${seed}
  if [ -f "$out/global_006.safetensors" ]; then echo "skip existing $out"; continue; fi
  mkdir -p "$out"
  cp "$CACHE" "$out/common_dolly_clients.json"
  echo "=== common6 $m seed $seed (GPU $GPU) ==="
  $PY scripts/stability/run_normal_fl.py --model "$m" --data-protocol common --common-models "$MODELS_LIST" \
    --seed "$seed" --rounds 6 --gpu "$GPU" --checkpoints 6 --save-upload-rounds 6 --out-dir "$out" --tag common6_s${seed}
done
echo "DONE $*"
