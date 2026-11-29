#!/usr/bin/env bash
# E-D3 两分支在同一 GPU 上串行：U 完成（global_060 落盘且 EXIT_0）后才启动 00；
# U 失败则不启动 00（看门狗告警由 Stop hook 处理），退出码透传。
set -uo pipefail
cd /home/marktom/FedLoRA-Guard
PY=/home/marktom/miniconda3/envs/fllora/bin/python
GPU=${1:?usage: e11_task2_dose_ed3_seq.sh <gpu>}
LOGDIR=logs/e11_task2_dose
mkdir -p "$LOGDIR"
ED3_U_DONE="artifacts/e11_task2_protocol/task2_dose_20261129/dolly_s42/traj_U_ed3/global_060.safetensors"

$PY -m src.e11.task2_dose.run run-ed3 --branch U --gpu "$GPU" --approved 2>&1 | tee -a "$LOGDIR/ED3_dolly_s42_U_gpu${GPU}.log"
U_EXIT=${PIPESTATUS[0]}
echo "EXIT_${U_EXIT}" >> "$LOGDIR/ED3_dolly_s42_U_gpu${GPU}.log"
if [ "$U_EXIT" -ne 0 ] || [ ! -f "$ED3_U_DONE" ]; then
  echo "U 分支未完成（exit=$U_EXIT, done_file=$([ -f "$ED3_U_DONE" ] && echo yes || echo no)），不启动 00" | tee -a "$LOGDIR/ED3_dolly_s42_00_gpu${GPU}.log"
  exit "$U_EXIT"
fi
$PY -m src.e11.task2_dose.run run-ed3 --branch 00 --gpu "$GPU" --approved 2>&1 | tee -a "$LOGDIR/ED3_dolly_s42_00_gpu${GPU}.log"
Z_EXIT=${PIPESTATUS[0]}
echo "EXIT_${Z_EXIT}" >> "$LOGDIR/ED3_dolly_s42_00_gpu${GPU}.log"
exit "$Z_EXIT"
