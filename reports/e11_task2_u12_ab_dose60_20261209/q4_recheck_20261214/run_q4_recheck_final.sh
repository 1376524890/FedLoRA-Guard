#!/usr/bin/env bash
# E11 Task2 dose60 Q4 复核：汇总。等所有 GPU 链（tmux 会话名以 q4_recheck_gpu 开头）都结束后，在 GPU 0 上执行一次
# `--stage all`：已完成的评价按哈希复用（不重复评价），任何缺失或失败的系列在这里补齐；随后给出全局 λ 判定、
# 执行前后 SHA256 核验（规范文件名）、报告与 RUN_COMPLETE.json。只评价、不训练；GPU 2 留给 Ollama。
set -o pipefail
cd /home/marktom/FedLoRA-Guard
PY=/home/marktom/miniconda3/envs/fllora/bin/python
REPORT_DIR=reports/e11_task2_u12_ab_dose60_20261209/q4_recheck_20261214
LOG="$REPORT_DIR/execution_final.log"
mkdir -p "$REPORT_DIR" .tmp_files/e11_task2_u12_ab_dose60_20261209/tmp
echo "[final] $(date '+%Y-%m-%d %H:%M:%S %z') waiting for the GPU chains (tmux sessions q4_recheck_gpu*)" | tee "$LOG"
alive=1
for i in $(seq 1 1800); do                      # 最多等 30 小时
  alive=$(tmux ls -F '#{session_name}' 2>/dev/null | grep -c '^q4_recheck_gpu' || true)
  [ "${alive:-0}" -eq 0 ] && break
  sleep 60
done
echo "[final] $(date '+%Y-%m-%d %H:%M:%S %z') chains ended (alive=${alive:-0}); consolidation on GPU 0: git=$(git rev-parse HEAD) dirty_code_paths=$(git status --porcelain --untracked-files=no -- src tests scripts configs | wc -l)" | tee -a "$LOG"
env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    TMPDIR=/home/marktom/FedLoRA-Guard/.tmp_files/e11_task2_u12_ab_dose60_20261209/tmp \
    "$PY" scripts/e11_task2_u12_ab_dose60_q4_recheck.py --stage all --gpu 0 --approved 2>&1 | tee -a "$LOG"
rc=$?
echo "EXIT:${rc} $(date '+%Y-%m-%d %H:%M:%S %z')" | tee -a "$LOG"
