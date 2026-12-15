#!/usr/bin/env bash
# E11 Task2 dose60 Q4 复核：汇总（第二版：共享显卡上可重试）。
# 等所有 GPU 工作链（tmux 会话名以 q4_recheck_gpu 开头）都结束后，选一张空闲的允许显卡（优先 GPU 0；GPU 0 被别的任务
# 占用且 GPU 1 空闲时用 GPU 1）执行一次 `--stage all`：已完成的评价按哈希复用（不重复评价），任何缺失或失败的系列在这里
# 补齐；随后给出全局 λ 判定、执行前后 SHA256 核验（规范文件名）、报告与 RUN_COMPLETE.json。
# 若因别的任务占了显卡而失败，等显卡重新空闲后重试（按状态续跑）。其他失败立即停止。只评价、不训练；GPU 2 留给 Ollama。
set -o pipefail
cd /home/marktom/FedLoRA-Guard
PY=/home/marktom/miniconda3/envs/fllora/bin/python
REPORT_DIR=reports/e11_task2_u12_ab_dose60_20261209/q4_recheck_20261214
LOG="$REPORT_DIR/execution_final.log"
CONTENTION='CUDA out of memory|is busy \(used=|refusing to share it|is not visible \(CUDA_VISIBLE_DEVICES|GPU 0 is idle: use GPU 0'
mkdir -p "$REPORT_DIR/tests" .tmp_files/e11_task2_u12_ab_dose60_20261209/tmp
log() { echo "[final] $(date '+%Y-%m-%d %H:%M:%S %z') $*" | tee -a "$LOG"; }
busy_sessions() { tmux ls -F '#{session_name}' 2>/dev/null | grep -c '^q4_recheck_gpu' || true; }
gpu_idle() {                        # <物理GPU>；同正式运行发车判据
  local bus used util apps
  bus=$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader -i "$1" | tr -d ' ')
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$1" | tr -d ' ')
  util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits -i "$1" | tr -d ' ')
  apps=$(nvidia-smi --query-compute-apps=used_memory,gpu_bus_id --format=csv,noheader,nounits | awk -F', *' -v b="$bus" '$2==b{s+=$1} END{print s+0}')
  [ "${used:-99999}" -lt 2048 ] && [ "${apps:-99999}" -lt 2048 ] && [ "${util:-100}" -lt 50 ]
}
move_failure_record() {             # 上一次失败尝试的 RUN_FAILED.json 移入 tests/
  if [ -f "$REPORT_DIR/RUN_FAILED.json" ]; then
    mv "$REPORT_DIR/RUN_FAILED.json" "$REPORT_DIR/tests/RUN_FAILED.final_attempt$(date +%Y%m%d_%H%M%S).json"
  fi
  return 0
}

log "waiting for the GPU chains (tmux sessions q4_recheck_gpu*)"
for i in $(seq 1 1800); do                      # 最多等 30 小时
  [ "$(busy_sessions)" -eq 0 ] && break
  sleep 60
done
log "chains ended (alive=$(busy_sessions))"
rc=3
attempt=0
while :; do
  GPU=""; n0=0; n1=0; waits=0
  while [ -z "$GPU" ]; do                       # 等一张空闲的允许显卡（各连续两次检查）
    if gpu_idle 0; then n0=$((n0 + 1)); else n0=0; fi
    if gpu_idle 1; then n1=$((n1 + 1)); else n1=0; fi
    [ "$n0" -ge 2 ] && GPU=0
  if [ -z "$GPU" ] && [ "$n1" -ge 2 ] && ! gpu_idle 0; then GPU=1; fi   # 只有 GPU 0 不空闲时才用 GPU 1
    [ -n "$GPU" ] && break
    waits=$((waits + 1))
    [ "$waits" -ge 1440 ] && break               # 最多等 12 小时
    sleep 30
  done
  if [ -z "$GPU" ]; then log "no idle allowed GPU; giving up"; break; fi
  attempt=$((attempt + 1))
  move_failure_record
  log "consolidation attempt $attempt on physical GPU $GPU: git=$(git rev-parse HEAD) dirty_code_paths=$(git status --porcelain --untracked-files=no -- src tests scripts configs | wc -l)"
  env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU" PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
      TMPDIR=/home/marktom/FedLoRA-Guard/.tmp_files/e11_task2_u12_ab_dose60_20261209/tmp \
      "$PY" scripts/e11_task2_u12_ab_dose60_q4_recheck.py --stage all --gpu "$GPU" --gpu-policy parallel --approved 2>&1 | tee -a "$LOG"
  rc=$?
  [ "$rc" -eq 0 ] && break
  if tail -n 60 "$LOG" | grep -qE "$CONTENTION"; then
    log "attempt $attempt failed because another job holds the GPU; will retry when a card is idle"
    [ "$attempt" -ge 30 ] && break
    sleep 60
    continue
  fi
  break
done
echo "EXIT:${rc} $(date '+%Y-%m-%d %H:%M:%S %z')" | tee -a "$LOG"
