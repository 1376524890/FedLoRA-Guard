#!/usr/bin/env bash
# E11 Task2 U1/U2：dolly_s42 正式实验全流程托管编排（scope=formal，已获用户明确批准）
#   Stage 1: GPU 0 (00, 60轮) + GPU 1 (U12, 60轮) 并行（tmux），完成后完整验收与独立报告；不通过即停
#   Stage 2: 通过 Stage 1 后，GPU 0 (U1, 60轮) + GPU 1 (U2, 60轮) 并行（tmux），完成后完整验收与独立报告
#   Stage 3: 交互量 I_U + Q1 自动选 G + 写入 launch.shadow_G（不改变训练身份）+ 独立报告
#   Stage 4: GPU 0 同轮影子与本系列开发 λ 搜索（不提前冻结全局 λ）+ 独立报告
# 约束：GPU 2 严格留给 Ollama（所有 GPU 进程用 CUDA_VISIBLE_DEVICES=0 或 1 物理隔离）；
#       任一阶段异常或验收失败立即停止，保留全部现场、日志与检查点；绝不修改任何冻结协议或阈值。
set -euo pipefail
cd "$(dirname "$0")/.."

PY=/home/marktom/miniconda3/envs/fllora/bin/python
SERIES=dolly_s42
ART="artifacts/e11_task2_u12_ab_20261208/${SERIES}"
LOGDIR="logs/e11_task2_u12_ab"
REG="logs/e10/watch_registry.json"
REP="reports/e11_task2_u12_ab_20261207/dolly_s42_formal"
SUP_LOG="${LOGDIR}/dolly_s42_formal_supervisor.log"
mkdir -p "$LOGDIR" "$REP"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$SUP_LOG"; }

register_watch() {
  local sess="$1" logfile="$2" note="$3"
  shift 3
  $PY - "$REG" "$sess" "$logfile" "$note" "$@" <<'PY'
import json, sys, datetime
from pathlib import Path
reg = Path(sys.argv[1])
sess, logfile, note = sys.argv[2], sys.argv[3], sys.argv[4]
expect = sys.argv[5:]
reg.parent.mkdir(parents=True, exist_ok=True)
entries = json.loads(reg.read_text(encoding="utf-8")) if reg.exists() and reg.read_text(encoding="utf-8").strip() else []
entries = [e for e in entries if e.get("session") != sess]
entries.append({"session": sess, "log": logfile, "expect": expect, "note": note,
                "started": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")})
reg.write_text(json.dumps(entries, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
PY
}

launch_branch_tmux() {
  local sess="$1" branch="$2" phys_gpu="$3" logfile="$4" exitfile="$5"
  rm -f "$exitfile"
  if tmux has-session -t "$sess" 2>/dev/null; then
    log "ERROR: tmux session $sess already exists; refusing to collide"
    exit 1
  fi
  local cmd="cd $PWD && CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${phys_gpu} bash scripts/run_e11_task2_u12_ab.sh --stage traj --series ${SERIES} --branch ${branch} --rounds 60 --gpu 0 --approved 2>&1 | tee -a ${logfile}; RC=\${PIPESTATUS[0]}; echo \${RC} > ${exitfile}; echo \"[\$(date '+%F %T')] EXIT:\${RC}\" | tee -a ${logfile}"
  tmux new-session -d -s "$sess" "bash -lc $(printf '%q' "$cmd")"
  register_watch "$sess" "$logfile" \
    "E11 Task2 U1/U2 formal ${SERIES} branch=${branch} phys_gpu=${phys_gpu} (60 rounds)" \
    "${ART}/traj_${branch}/global_060.safetensors" \
    "${ART}/traj_${branch}/eval_dev/round_060.json" \
    "${ART}/traj_${branch}/eval_probe/round_060.json"
  log "Launched tmux=$sess branch=$branch phys_gpu=$phys_gpu log=$logfile"
}

wait_two_tmux() {
  local s1="$1" e1="$2" l1="$3" s2="$4" e2="$5" l2="$6"
  while true; do
    local d1=0 d2=0
    [ -f "$e1" ] && d1=1
    [ -f "$e2" ] && d2=1
    if [ "$d1" -eq 0 ] && ! tmux has-session -t "$s1" 2>/dev/null; then
      log "FATAL: session $s1 vanished without exit file ($l1)"
      return 1
    fi
    if [ "$d2" -eq 0 ] && ! tmux has-session -t "$s2" 2>/dev/null; then
      log "FATAL: session $s2 vanished without exit file ($l2)"
      return 1
    fi
    if [ "$d1" -eq 1 ] && [ "$d2" -eq 1 ]; then
      local r1 r2
      r1=$(cat "$e1")
      r2=$(cat "$e2")
      log "Both sessions finished: $s1 EXIT=$r1, $s2 EXIT=$r2"
      if [ "$r1" -ne 0 ] || [ "$r2" -ne 0 ]; then
        log "STOP: non-zero exit code ($s1=$r1, $s2=$r2). Preserving all artifacts and logs."
        return 1
      fi
      return 0
    fi
    sleep 30
  done
}

log "=== START dolly_s42 formal pipeline (code baseline $(git rev-parse --short HEAD)) ==="

# ---------------- Stage 1: 00 (GPU 0) + U12 (GPU 1) ----------------
log "Stage 1: launching 00 (phys GPU 0) and U12 (phys GPU 1) in parallel; GPU 2 reserved for Ollama"
launch_branch_tmux "u12ab_dolly_s42_00"  "00"  0 "${LOGDIR}/dolly_s42_traj_00.log"  "${LOGDIR}/dolly_s42_traj_00.exit"
launch_branch_tmux "u12ab_dolly_s42_U12" "U12" 1 "${LOGDIR}/dolly_s42_traj_U12.log" "${LOGDIR}/dolly_s42_traj_U12.exit"

wait_two_tmux \
  "u12ab_dolly_s42_00"  "${LOGDIR}/dolly_s42_traj_00.exit"  "${LOGDIR}/dolly_s42_traj_00.log" \
  "u12ab_dolly_s42_U12" "${LOGDIR}/dolly_s42_traj_U12.exit" "${LOGDIR}/dolly_s42_traj_U12.log"

log "Stage 1 complete. Running full Stage 1 acceptance & Q1+Q4 stability gate..."
bash scripts/run_e11_task2_u12_ab.sh --stage interaction --series "${SERIES}" 2>&1 | tee -a "${LOGDIR}/dolly_s42_stage1_interaction.log"
set +e
$PY scripts/run_e11_task2_u12_ab_stage_report.py --stage stage1 --series "${SERIES}" 2>&1 | tee -a "$SUP_LOG"
RC_S1=${PIPESTATUS[0]}
set -e
if [ "$RC_S1" -ne 0 ]; then
  log "STOP: Stage 1 acceptance FAILED (RC=$RC_S1). Halting before Stage 2 per execution constraint 3."
  exit "$RC_S1"
fi
log "Stage 1 acceptance PASSED. Report saved to ${REP}/STAGE1_00_U12_REPORT.md"

# ---------------- Stage 2: U1 (GPU 0) + U2 (GPU 1) ----------------
log "Stage 2: launching U1 (phys GPU 0) and U2 (phys GPU 1) in parallel; GPU 2 reserved for Ollama"
launch_branch_tmux "u12ab_dolly_s42_U1" "U1" 0 "${LOGDIR}/dolly_s42_traj_U1.log" "${LOGDIR}/dolly_s42_traj_U1.exit"
launch_branch_tmux "u12ab_dolly_s42_U2" "U2" 1 "${LOGDIR}/dolly_s42_traj_U2.log" "${LOGDIR}/dolly_s42_traj_U2.exit"

wait_two_tmux \
  "u12ab_dolly_s42_U1" "${LOGDIR}/dolly_s42_traj_U1.exit" "${LOGDIR}/dolly_s42_traj_U1.log" \
  "u12ab_dolly_s42_U2" "${LOGDIR}/dolly_s42_traj_U2.exit" "${LOGDIR}/dolly_s42_traj_U2.log"

log "Stage 2 complete. Running Stage 2 acceptance..."
$PY scripts/run_e11_task2_u12_ab_stage_report.py --stage stage2 --series "${SERIES}" 2>&1 | tee -a "$SUP_LOG"
log "Stage 2 acceptance PASSED. Report saved to ${REP}/STAGE2_U1_U2_REPORT.md"

# ---------------- Stage 3: Interaction + Q1 G selection + shadow_G pin ----------------
log "Stage 3: computing full U1/U2/U12/00 interaction and Q1 shadow_G selection..."
bash scripts/run_e11_task2_u12_ab.sh --stage interaction --series "${SERIES}" 2>&1 | tee -a "${LOGDIR}/dolly_s42_stage3_interaction.log"
bash scripts/run_e11_task2_u12_ab.sh --stage pin-shadow-g --series "${SERIES}" 2>&1 | tee -a "${LOGDIR}/dolly_s42_stage3_pin_shadow_g.log"
$PY scripts/run_e11_task2_u12_ab_stage_report.py --stage stage3 --series "${SERIES}" --write-run-cfg 2>&1 | tee -a "$SUP_LOG"
log "Stage 3 PASSED. Report saved to ${REP}/STAGE3_INTERACTION_AND_G_REPORT.md"

# ---------------- Stage 4: Same-round shadow & series-local lambda search (GPU 0) ----------------
PLAN_ROUND=$($PY -c "import json; d=json.load(open('${REP}/stage3_interaction_g_metrics.json')); print(d['selected_shadow_G']['plan_round'])")
SH_SESS="u12ab_dolly_s42_shadow"
SH_LOG="${LOGDIR}/dolly_s42_shadow_search.log"
SH_EXIT="${LOGDIR}/dolly_s42_shadow_search.exit"
rm -f "$SH_EXIT"
SH_CMD="cd $PWD && CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 bash scripts/run_e11_task2_u12_ab.sh --stage shadow-search --series ${SERIES} --gpu 0 --approved 2>&1 | tee -a ${SH_LOG}; RC=\${PIPESTATUS[0]}; echo \${RC} > ${SH_EXIT}; echo \"[\$(date '+%F %T')] EXIT:\${RC}\" | tee -a ${SH_LOG}"
tmux new-session -d -s "$SH_SESS" "bash -lc $(printf '%q' "$SH_CMD")"
register_watch "$SH_SESS" "$SH_LOG" \
  "E11 Task2 U1/U2 formal ${SERIES} shadow-search plan_round=${PLAN_ROUND} phys_gpu=0 (dev only)" \
  "${ART}/shadow_r$(printf '%03d' "$PLAN_ROUND")/dev_lambda_search.json"
log "Stage 4: launched tmux=$SH_SESS plan_round=$PLAN_ROUND phys_gpu=0 log=$SH_LOG"

while true; do
  if [ -f "$SH_EXIT" ]; then
    RC_SH=$(cat "$SH_EXIT")
    log "Stage 4 finished: $SH_SESS EXIT=$RC_SH"
    if [ "$RC_SH" -ne 0 ]; then
      log "STOP: Stage 4 shadow-search failed (RC=$RC_SH)."
      exit "$RC_SH"
    fi
    break
  fi
  if ! tmux has-session -t "$SH_SESS" 2>/dev/null; then
    log "FATAL: $SH_SESS vanished without exit file ($SH_LOG)"
    exit 1
  fi
  sleep 30
done

$PY scripts/run_e11_task2_u12_ab_stage_report.py --stage stage4 --series "${SERIES}" 2>&1 | tee -a "$SUP_LOG"
log "=== ALL 4 STAGES OF dolly_s42 FORMAL SEQUENCE COMPLETE ==="
echo "0" > "${LOGDIR}/dolly_s42_formal_supervisor.exit"
