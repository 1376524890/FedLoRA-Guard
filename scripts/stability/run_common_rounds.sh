#!/usr/bin/env bash
set -euo pipefail
cd /home/marktom/FedLoRA-Guard-bench
PY=/home/marktom/miniconda3/envs/fllora/bin/python
GPU=${1:?gpu}; MODEL=${2:?model}; SEED=${3:?seed}; ROUNDS=${4:?rounds}; CKPTS=${5:-6,30}; UPLOADS=${6:-6,30}
MODELS_LIST=qwen3_1.7b,llama3.2_1b,gemma3_1b,smollm2_1.7b,olmo2_1b
CACHE=reports/stability_generalization_20261228/common_dolly_promptonly_all5.json
out=artifacts/stability_generalization_20261228/common${ROUNDS}/${MODEL}_s${SEED}
mkdir -p "$out"
cp "$CACHE" "$out/common_dolly_clients.json"
$PY scripts/stability/run_normal_fl.py --model "$MODEL" --data-protocol common --common-models "$MODELS_LIST" \
  --seed "$SEED" --rounds "$ROUNDS" --gpu "$GPU" --checkpoints "$CKPTS" --save-upload-rounds "$UPLOADS" \
  --out-dir "$out" --tag common${ROUNDS}_s${SEED}
