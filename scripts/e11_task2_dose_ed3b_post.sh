#!/usr/bin/env bash
# E-D3b 训练后分析链（2026-12-01）：检测回放（串行×2，MemoryMax 24G）→ gate 稳定性
# → 锁定确认集 r84。每步前置 EXIT_0 门控，失败即停（看门狗告警）。
set -uo pipefail
cd /home/marktom/FedLoRA-Guard
PY=/home/marktom/miniconda3/envs/fllora/bin/python
LOGDIR=logs/e11_task2_dose
mkdir -p "$LOGDIR"
D_U="$LOGDIR/DETECT_ed3b_u_20261201.log"
D_Z="$LOGDIR/DETECT_ed3b_00_20261201.log"
G_LOG="$LOGDIR/GATE_ed3b_20261201.log"
LC_LOG="$LOGDIR/LC_confirm_ed3b_gpu2_20261201.log"

# 1 检测回放 ed3b-u（r1–84 连续，P1 冻结阈值；串行防 OOM）
bash scripts/run_mem_capped.sh 24G $PY -m src.e11.task2_dose.run detect --src ed3b-u 2>&1 | tee "$D_U"
RC=${PIPESTATUS[0]}
echo "EXIT_${RC}" >> "$D_U"
[ "$RC" -ne 0 ] && { echo "detect ed3b-u 失败，链条停止" | tee -a "$D_Z"; exit "$RC"; }

# 2 检测回放 ed3b-00
bash scripts/run_mem_capped.sh 24G $PY -m src.e11.task2_dose.run detect --src ed3b-00 2>&1 | tee "$D_Z"
RC=${PIPESTATUS[0]}
echo "EXIT_${RC}" >> "$D_Z"
[ "$RC" -ne 0 ] && { echo "detect ed3b-00 失败，链条停止"; exit "$RC"; }

# 3 gate 稳定性分析（r75–84 逐轮 gate_strong，CPU）
$PY -m src.e11.task2_dose.run gate-ed3b 2>&1 | tee "$G_LOG"
RC=${PIPESTATUS[0]}
echo "EXIT_${RC}" >> "$G_LOG"
[ "$RC" -ne 0 ] && { echo "gate-ed3b 失败，链条停止"; exit "$RC"; }

# 4 锁定确认集 r84（U 与 00 各一次，GPU2；与 r60 已有结果配对比较）
$PY -m src.e11.task2_dose.locked_confirm --gpu 2 --batch ed3b 2>&1 | tee "$LC_LOG"
RC=${PIPESTATUS[0]}
echo "EXIT_${RC}" >> "$LC_LOG"
exit "$RC"
