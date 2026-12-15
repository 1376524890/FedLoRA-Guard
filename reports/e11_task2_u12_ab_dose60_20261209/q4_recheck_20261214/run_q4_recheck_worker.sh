#!/usr/bin/env bash
# E11 Task2 dose60 Q4 复核：一张 GPU 上的工作链（第三版：共享显卡上可重试）。
# 依次处理给定的系列；某个系列若已有完整结果、或正被另一条链处理，则跳过——两条链可以从队列两端相向推进而不冲突。
# 每个系列开始前等目标 GPU 空闲（判据同正式运行发车）；若启动后因别的任务占了显卡而失败（显存不足 / 显卡忙），
# 等显卡重新空闲后重试（评价按状态续跑，不重复）。其他失败立即停止本链。只评价、不训练；GPU 2 留给 Ollama。
# 用法：run_q4_recheck_worker.sh <物理GPU 0|1> <链名> [--wait-idle] <系列1> [系列2 ...]
#   --wait-idle：链一开始目标 GPU 被占用时先等，直到空闲或没有可接手的系列。
# 例： run_q4_recheck_worker.sh 0 gpu0 dolly_s2026 pku_s42
#      run_q4_recheck_worker.sh 1 gpu1 --wait-idle pku_s2026 pku_s42
# 双卡并行为用户 2026-12-15 授权（「gpu1也可以用起来」）。
set -o pipefail
cd /home/marktom/FedLoRA-Guard
PY=/home/marktom/miniconda3/envs/fllora/bin/python
GPU="$1"; CHAIN="$2"; shift 2
WAIT_IDLE=0
if [ "${1:-}" = "--wait-idle" ]; then WAIT_IDLE=1; shift; fi
REPORT_DIR=reports/e11_task2_u12_ab_dose60_20261209/q4_recheck_20261214
LOG="$REPORT_DIR/execution_${CHAIN}.log"
PINS=reports/e11_task2_u12_ab_dose60_20261209/shadow_G.json
ART=artifacts/e11_task2_u12_ab_dose60_20261209
CONTENTION='CUDA out of memory|is busy \(used=|refusing to share it|is not visible \(CUDA_VISIBLE_DEVICES|GPU 0 is idle: use GPU 0'
mkdir -p "$REPORT_DIR/chain_results" "$REPORT_DIR/tests" .tmp_files/e11_task2_u12_ab_dose60_20261209/tmp
log() { echo "[chain:$CHAIN] $(date '+%Y-%m-%d %H:%M:%S %z') $*" | tee -a "$LOG"; }

recheck_dir() {                                     # <系列> → 该系列的复核目录
  local pr
  pr=$("$PY" -c "import json; print(json.load(open('$PINS'))['$1']['plan_round'])")
  echo "$ART/$1/shadow_r$(printf '%03d' "$pr")/q4_recheck_20261214"
}
done_series() { [ -f "$(recheck_dir "$1")/dev_lambda_search.json" ]; }              # 已有完整结果
locked_series() {                                                                   # 另一存活进程正在处理
  local lock pid
  lock="$(recheck_dir "$1")/.train.lock.json"
  [ -f "$lock" ] || return 1
  pid=$("$PY" -c "import json; print(json.load(open('$lock')).get('pid', 0))" 2>/dev/null || echo 0)
  [ "${pid:-0}" -gt 0 ] 2>/dev/null && kill -0 "$pid" 2>/dev/null
}
pending() {                                                                         # 还有谁都没动的系列
  local s
  for s in "$@"; do done_series "$s" || locked_series "$s" || return 0; done
  return 1
}
gpu_idle() {                        # 同正式运行发车判据：已用显存 < 2 GiB、计算进程显存合计 < 2 GiB、利用率 < 50%
  local bus used util apps
  bus=$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader -i "$GPU" | tr -d ' ')
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU" | tr -d ' ')
  util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits -i "$GPU" | tr -d ' ')
  apps=$(nvidia-smi --query-compute-apps=used_memory,gpu_bus_id --format=csv,noheader,nounits | awk -F', *' -v b="$bus" '$2==b{s+=$1} END{print s+0}')
  [ "${used:-99999}" -lt 2048 ] && [ "${apps:-99999}" -lt 2048 ] && [ "${util:-100}" -lt 50 ]
}
gpu_wait() {                        # 等目标 GPU 连续两次空闲；等待中若已没有可接手的系列，或超过 12 小时，返回非零
  local n=0 waits=0
  while :; do
    if gpu_idle; then n=$((n + 1)); else n=0; fi
    [ "$n" -ge 2 ] && return 0
    pending "${SERIES[@]}" || return 1
    waits=$((waits + 1))
    [ "$waits" -ge 1440 ] && return 2
    sleep 30
  done
}
move_failure_record() {             # 把上一次失败尝试的记录移入 tests/，避免与最终状态混淆
  local f="$REPORT_DIR/RUN_FAILED__$1.json"
  if [ -f "$f" ]; then mv "$f" "$REPORT_DIR/tests/RUN_FAILED__$1.attempt$(date +%Y%m%d_%H%M%S).json"; fi
  return 0
}
if [ "${WORKER_FUNCTIONS_ONLY:-0}" = "1" ]; then return 0 2>/dev/null || exit 0; fi    # 仅供自检辅助函数

SERIES=("$@")
{
  echo "[chain:$CHAIN] $(date '+%Y-%m-%d %H:%M:%S %z') git=$(git rev-parse HEAD) branch=$(git branch --show-current)"
  echo "[chain:$CHAIN] physical_gpu=$GPU gpu_policy=parallel series=${SERIES[*]} wait_idle=$WAIT_IDLE"
  echo "[chain:$CHAIN] dirty_code_paths=$(git status --porcelain --untracked-files=no -- src tests scripts configs | wc -l)"
  echo "[chain:$CHAIN] gpus: $(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | tr '\n' ';')"
} | tee "$LOG"
if [ "$WAIT_IDLE" -eq 1 ]; then
  if ! gpu_wait; then
    log "nothing left to take over, or GPU $GPU did not become idle; exit"
    echo "EXIT:0 $(date '+%Y-%m-%d %H:%M:%S %z')" | tee -a "$LOG"
    exit 0
  fi
  log "GPU $GPU is idle; starting"
fi
rc_all=0
for S in "${SERIES[@]}"; do
  if done_series "$S"; then log "series $S already complete; skip"; continue; fi
  if locked_series "$S"; then log "series $S is being processed by another chain; skip"; continue; fi
  attempt=0
  while :; do
    if ! gpu_wait; then
      log "no series left to take over while waiting for GPU $GPU; exit"
      echo "EXIT:0 $(date '+%Y-%m-%d %H:%M:%S %z')" | tee -a "$LOG"
      exit 0
    fi
    attempt=$((attempt + 1))
    move_failure_record "${CHAIN}_${S}"
    log "series $S start (attempt $attempt)"
    env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU" PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
        TMPDIR=/home/marktom/FedLoRA-Guard/.tmp_files/e11_task2_u12_ab_dose60_20261209/tmp \
        "$PY" scripts/e11_task2_u12_ab_dose60_q4_recheck.py --stage series --series "$S" --gpu "$GPU" --gpu-policy parallel \
        --label "${CHAIN}_${S}" --approved 2>&1 | tee -a "$LOG"
    rc=$?
    SRC="$(recheck_dir "$S")/dev_lambda_search.json"
    if [ -f "$SRC" ]; then cp "$SRC" "$REPORT_DIR/chain_results/${CHAIN}_${S}_dev_lambda_search.json"; fi
    if [ "$rc" -eq 0 ]; then log "series $S done EXIT:0"; break; fi
    if tail -n 60 "$LOG" | grep -q "already held by pid"; then
      log "series $S was taken by another chain meanwhile; skip"
      break
    fi
    if tail -n 60 "$LOG" | grep -qE "$CONTENTION"; then
      log "series $S attempt $attempt failed because another job holds GPU $GPU; will retry when the card is idle"
      if [ "$attempt" -ge 30 ]; then log "too many attempts; stopping this chain"; rc_all=$rc; break 2; fi
      sleep 60
      continue
    fi
    log "series $S EXIT:$rc (stopping this chain)"
    rc_all=$rc
    break 2
  done
done
echo "EXIT:${rc_all} $(date '+%Y-%m-%d %H:%M:%S %z')" | tee -a "$LOG"
