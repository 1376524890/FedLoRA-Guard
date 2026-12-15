#!/usr/bin/env bash
# E11 Task2 dose60 Q4 复核的正式启动命令（在 tmux 会话内执行，退出码写入日志末尾）。
# 与用户指令 §6.3 的命令等价；差别只有两处：使用 conda 环境 fllora 的 python（系统 python 没有 torch），
# 以及固定与原始 shadow-search 作业相同的环境变量（物理 GPU 0、离线模式、仓库内临时目录；不覆盖 OMP 线程数）。
# 用法：tmux new-session -d -s q4_recheck_20261215 "bash reports/e11_task2_u12_ab_dose60_20261209/q4_recheck_20261214/run_q4_recheck.sh"
set -o pipefail
cd /home/marktom/FedLoRA-Guard
PY=/home/marktom/miniconda3/envs/fllora/bin/python
REPORT_DIR=reports/e11_task2_u12_ab_dose60_20261209/q4_recheck_20261214
mkdir -p "$REPORT_DIR" .tmp_files/e11_task2_u12_ab_dose60_20261209/tmp
{
  echo "[launch] $(date '+%Y-%m-%d %H:%M:%S %z') git=$(git rev-parse HEAD) branch=$(git branch --show-current)"
  echo "[launch] dirty_code_paths=$(git status --porcelain --untracked-files=no -- src tests scripts configs | wc -l)"
  echo "[launch] gpus: $(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | tr '\n' ';')"
} | tee "$REPORT_DIR/execution.log"
env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    TMPDIR=/home/marktom/FedLoRA-Guard/.tmp_files/e11_task2_u12_ab_dose60_20261209/tmp \
    "$PY" scripts/e11_task2_u12_ab_dose60_q4_recheck.py --stage all --gpu 0 --approved 2>&1 | tee -a "$REPORT_DIR/execution.log"
rc=$?
echo "EXIT:${rc} $(date '+%Y-%m-%d %H:%M:%S %z')" | tee -a "$REPORT_DIR/execution.log"
