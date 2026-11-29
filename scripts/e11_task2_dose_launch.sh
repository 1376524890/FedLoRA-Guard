#!/usr/bin/env bash
# E11 Task2 剂量实验启动器（E-D2 ×2 + E-D3 ×2；三 GPU 并行约 1 个日历日）。
#
# 前置条件（全部满足才开跑；任一不满足即退出）：
#   1. configs/e11/task2_dose.yaml 的 ed2.enabled 与 ed3.enabled 已由用户置 true（最终确认）；
#   2. tests/test_e11_task2_dose.py 十项全过；
#   3. E-D3 precheck 报告存在且 passed=true（本脚本自动复核，含 P1 备份增量同步）。
# 训练一律 tmux + tee 日志；run-ed2/run-ed3 自带 --approved 门禁与 watch_registry 登记。
# E-D3 的 U 与 00 分支在同一 GPU 上【串行】：U 完成（global_060 落盘且 EXIT_0）后才启动 00；
# U 失败则不启动 00（看门狗 Stop hook 告警）。
#
# 用法：bash scripts/e11_task2_dose_launch.sh [gpu0 gpu1 gpu2]   （默认 0 1 2）
set -euo pipefail
cd /home/marktom/FedLoRA-Guard
PY=/home/marktom/miniconda3/envs/fllora/bin/python
G0=${1:-0}; G1=${2:-1}; G2=${3:-2}
STAMP=$(date +%Y%m%d_%H%M%S)
LOGDIR=logs/e11_task2_dose
mkdir -p "$LOGDIR"

# ---- 门禁复核
$PY - << 'EOF' || { echo "STOP：configs/e11/task2_dose.yaml enabled 未置 true（未获用户最终确认）"; exit 1; }
import sys, yaml
d = yaml.safe_load(open("configs/e11/task2_dose.yaml", encoding="utf-8"))
sys.exit(0 if (d["ed2"]["enabled"] and d["ed3"]["enabled"]) else 1)
EOF

$PY -m pytest tests/test_e11_task2_dose.py -q 2>&1 | tee "$LOGDIR/pytest_dose_prelaunch_${STAMP}.log"
$PY -m src.e11.task2_dose.run precheck-ed3 2>&1 | tee "$LOGDIR/precheck_ed3_prelaunch_${STAMP}.log"

# ---- 队列（每卡一个 tmux 会话；检查点由训练器恢复，禁止重复启动同名会话）
for session in ed2_dose5 ed2_dose40 ed3_seq; do
  if tmux has-session -t "$session" 2>/dev/null; then
    echo "STOP：tmux 会话已存在：$session；请先检查该会话状态"
    exit 1
  fi
done

tmux new-session -d -s ed2_dose5 \
  "cd /home/marktom/FedLoRA-Guard || exit 1; set -o pipefail; $PY -m src.e11.task2_dose.run run-ed2 --level 5 --gpu $G0 --approved 2>&1 | tee -a $LOGDIR/ED2_dolly_s42_dose5_gpu${G0}.log; rc=\$?; echo EXIT_\${rc} >> $LOGDIR/ED2_dolly_s42_dose5_gpu${G0}.log; exit \${rc}"
tmux new-session -d -s ed2_dose40 \
  "cd /home/marktom/FedLoRA-Guard || exit 1; set -o pipefail; $PY -m src.e11.task2_dose.run run-ed2 --level 40 --gpu $G1 --approved 2>&1 | tee -a $LOGDIR/ED2_dolly_s42_dose40_gpu${G1}.log; rc=\$?; echo EXIT_\${rc} >> $LOGDIR/ED2_dolly_s42_dose40_gpu${G1}.log; exit \${rc}"
tmux new-session -d -s ed3_seq \
  "cd /home/marktom/FedLoRA-Guard || exit 1; bash scripts/e11_task2_dose_ed3_seq.sh $G2"

echo "四条轨迹已启动：ed2_dose5(gpu$G0) ｜ ed2_dose40(gpu$G1) ｜ ed3_seq(gpu$G2：U → 00 串行，U 失败不启动 00）"
echo "看门狗已由 run-ed2/run-ed3 登记；attach：tmux attach -t ed2_dose5 / ed2_dose40 / ed3_seq"
