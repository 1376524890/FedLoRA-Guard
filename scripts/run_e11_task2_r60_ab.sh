#!/usr/bin/env bash
# 【历史脚本 · NO-GO（2026-12-02 标记）】r60 单轮实验已于 G 干净基线门失败；本脚本仅作历史记录保留，
# 禁止作为当前执行入口（execution.enabled 保持 false）。当前唯一有效设计：docs/experiments/E11_TASK2_CONTINUOUS_AB_DESIGN.md
# E11 Task2 r60 A/B 正式运行启动器（tmux + 内存上限 + 看门狗登记 + tee 日志）。
# 用法：
#   bash scripts/run_e11_task2_r60_ab.sh          # 正式运行（要求 execution.enabled=true，由门禁控制）
#   bash scripts/run_e11_task2_r60_ab.sh precheck # CPU 预检
#   bash scripts/run_e11_task2_r60_ab.sh gate-g   # G 干净门（GPU 只读）
#   bash scripts/run_e11_task2_r60_ab.sh report   # 生成报告
# GPU 钉死：训练 GPU2、评价 GPU0（configs/e11/task2_r60_ab.yaml runtime 段）。
# 数值产物复现纪律：不以 OMP_NUM_THREADS 控资源；资源限制只用 MemoryMax/MemorySwapMax。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY=/home/marktom/miniconda3/envs/fllora/bin/python
CMD="${1:-run}"
MEM="${R60_MEM_CAP:-40G}"
SESSION="r60ab_${CMD//-/}"
LOGDIR="${ROOT}/logs/e11_task2_r60_ab"
mkdir -p "${LOGDIR}"

case "${CMD}" in
  run)        ARGS="run --approved"; LOGTAG="RUN" ;;
  precheck)   ARGS="precheck";        LOGTAG="PRECHECK" ;;
  gate-g)     ARGS="gate-g --gpu 0";  LOGTAG="GATE_g" ;;
  report)     ARGS="report";          LOGTAG="REPORT" ;;
  *) echo "unknown subcommand: ${CMD}" >&2; exit 2 ;;
esac

LOG="${LOGDIR}/${LOGTAG}_$(date +%Y%m%d_%H%M%S).log"

# pipefail 必须在 tmux 内命令串上设置：否则 EXIT_$? 记录的是 tee 的退出码，
# 硬门 EXIT_42/43 会被误记为 EXIT_0（先例 ed3b 启动器同口径）。
tmux new-session -d -s "${SESSION}" \
  "set -o pipefail; cd ${ROOT} && bash scripts/run_mem_capped.sh ${MEM} ${PY} -m src.e11.task2_r60_ab.run ${ARGS} 2>&1 | tee ${LOG}; rc=\$?; echo EXIT_\${rc} | tee -a ${LOG}"

# 看门狗登记（后台实验必须挂看门狗：watch_registry.json，Stop hook 告警）
case "${CMD}" in
  run|gate-g)
    EXPECT_RUN='["artifacts/e11_task2_r60_ab_20261201/run_manifest.json","artifacts/e11_task2_r60_ab_20261201/branch_metrics.json"]'
    EXPECT_GG='["artifacts/e11_task2_r60_ab_20261201/g_gate/g_gate.json"]'
    EXPECT="${EXPECT_RUN}"; [[ "${CMD}" == "gate-g" ]] && EXPECT="${EXPECT_GG}"
    "${PY}" - "${ROOT}/watch_registry.json" "${LOG}" "${SESSION}" "${EXPECT}" "${CMD}" <<'EOF'
import json, sys, datetime
from pathlib import Path
reg_path, log_path, session, expect, sub = sys.argv[1:6]
reg = json.loads(reg_path.read_text(encoding="utf-8")) if reg_path.exists() else {"jobs": [], "completed": []}
job_id = f"e11_task2_r60_ab_{sub}"
reg["jobs"] = [j for j in reg.get("jobs", []) if j.get("id") != job_id]
log_rel = log_path
try:
    log_rel = str(Path(log_path).resolve().relative_to(Path.cwd()))
except ValueError:
    pass
reg["jobs"].append({
    "id": job_id,
    "kind": "tmux",
    "started": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "session": session,
    "log": log_rel,
    "script": "scripts/run_e11_task2_r60_ab.sh",
    "policy": "硬门失败立即停止并报告（EXIT_42 门失败 / EXIT_43 NO-GO）；不自动重启、不自动改参",
    "expect": json.loads(expect),
    "watch": "会话消失后查 phase_state.json 与对应日志尾部 EXIT_* 标记判断终态（EXIT_0/42/43）",
})
reg_path.write_text(json.dumps(reg, ensure_ascii=False, indent=1))
print(f"registered {job_id} -> {reg_path}")
EOF
    ;;
esac

echo "session=${SESSION} log=${LOG}"
echo "attach: tmux attach -t ${SESSION}"
echo "tensorboard: bash scripts/e11_task2_r60_ab_tensorboard.sh  (127.0.0.1:6006, ssh -N -L 6006:127.0.0.1:6006)"
