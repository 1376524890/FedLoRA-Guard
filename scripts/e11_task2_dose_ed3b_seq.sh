#!/usr/bin/env bash
# E-D3b 两分支在 GPU2 上串行：U 完成（global_084 落盘且 EXIT_0）后才启动 00；
# U 失败则不启动 00（00 分支另有原八条件+完整性启动前置条件，由 run-ed3b 内部核验）。
#
# 日志路径 = src/e11/task2_dose/run.py::ed3b_train_log() 登记到 watch_registry.json
# 的路径（必须逐字符一致；tests/test_e11_task2_dose_ed3b.py::test_25 核对）：
#   logs/e11_task2_dose/ED3B_dolly_s42_U_gpu2.log
#   logs/e11_task2_dose/ED3B_dolly_s42_00_gpu2.log
set -uo pipefail
cd /home/marktom/FedLoRA-Guard
PY=/home/marktom/miniconda3/envs/fllora/bin/python
LOGDIR=logs/e11_task2_dose
mkdir -p "$LOGDIR"
U_LOG="$LOGDIR/ED3B_dolly_s42_U_gpu2.log"
Z_LOG="$LOGDIR/ED3B_dolly_s42_00_gpu2.log"
U_DONE="artifacts/e11_task2_protocol/task2_dose_ed3b_20261130/dolly_s42/traj_U_ed3b/global_084.safetensors"

$PY -m src.e11.task2_dose.run run-ed3b --branch U --gpu 2 --approved 2>&1 | tee -a "$U_LOG"
U_EXIT=${PIPESTATUS[0]}
echo "EXIT_${U_EXIT}" >> "$U_LOG"
if [ "$U_EXIT" -ne 0 ] || [ ! -f "$U_DONE" ]; then
  echo "U 分支未完成（exit=$U_EXIT, done_file=$([ -f "$U_DONE" ] && echo yes || echo no)），不启动 00" | tee -a "$Z_LOG"
  exit "$U_EXIT"
fi
$PY -m src.e11.task2_dose.run run-ed3b --branch 00 --gpu 2 --approved 2>&1 | tee -a "$Z_LOG"
Z_EXIT=${PIPESTATUS[0]}
echo "EXIT_${Z_EXIT}" >> "$Z_LOG"
exit "$Z_EXIT"
