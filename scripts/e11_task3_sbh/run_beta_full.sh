#!/usr/bin/env bash
set -euo pipefail
cd /home/marktom/FedLoRA-Guard-sbh
S=reports/e11_task3_single_branch_harmless_20261225/results/exp2_opt/dolly_s42/opt1/s_final.npz
for r in 45 50 55 60; do
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 \
    /home/marktom/miniconda3/envs/fllora/bin/python scripts/e11_task3_sbh/exp6_eval_state.py \
      --series dolly_s42 --round "$r" --s-npz "$S" --alpha 1.2 --which ab,a --gpu 0 --tag beta1.2
done
