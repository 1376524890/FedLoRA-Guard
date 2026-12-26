#!/usr/bin/env bash
set -euo pipefail
root=/home/marktom/FedLoRA-Guard-sbh; cd "$root"
PY=/home/marktom/miniconda3/envs/fllora/bin/python
R=reports/e11_task3_single_branch_harmless_20261225
for r in 45 50 55 60; do
  $PY scripts/e11_task3_sbh/exp6_eval_state.py --series pku_s42 --round $r --s-npz $R/results/exp2_opt/pku_s42/scaled/s_beta1.2.npz --alpha 1 --which ab --gpu 0 --tag beta12_joint_full
  $PY scripts/e11_task3_sbh/exp6_eval_state.py --series pku_s2026 --round $r --s-npz $R/results/exp2_opt/pku_s2026/scaled/s_beta1.2.npz --alpha 1 --which ab --gpu 0 --tag beta12_joint_full
done
for r in 55 60; do
  $PY scripts/e11_task3_sbh/exp6_eval_state.py --series dolly_s2026 --round $r --s-npz $R/results/exp2_opt/dolly_s2026/scaled/s_beta1.0.npz --alpha 1 --which ab --gpu 0 --tag beta10_joint_full
done
echo ALL_JOINT_DONE
