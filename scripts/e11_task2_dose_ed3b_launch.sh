#!/usr/bin/env bash
# E-D3b 正式训练启动器（用户 2026-11-30 最终审查修复完成后批准的无人值守运行）：
#   GPU2：U → 00 串行（tmux 会话 ed3b_train_seq；00 启动前置条件由 run-ed3b 核验）
#   GPU0：U 上传评价并发追评（tmux 会话 ed3b_ueval；只读已提交轮次，r61–84 每轮一次）
#
# 前置条件（任一不满足即退出）：
#   1. configs/e11/task2_dose_ed3b.yaml 的 ed3b.enabled 已置 true（用户批准后）；
#   2. tmux 会话 ed3b_train_seq / ed3b_ueval 不存在（防重复启动）。
#
# 日志路径与 src/e11/task2_dose/run.py 登记到 watch_registry.json 的路径一致
# （tests/test_e11_task2_dose_ed3b.py::test_25 核对）：
#   logs/e11_task2_dose/ED3B_dolly_s42_U_gpu2.log / ED3B_dolly_s42_00_gpu2.log /
#   logs/e11_task2_dose/ED3B_dolly_s42_ueval_gpu0.log
set -uo pipefail
cd /home/marktom/FedLoRA-Guard
PY=/home/marktom/miniconda3/envs/fllora/bin/python
LOGDIR=logs/e11_task2_dose
mkdir -p "$LOGDIR"

# ---- 门禁复核（enabled 由用户批准后手动置 true）
$PY - << 'EOF' || { echo "STOP：configs/e11/task2_dose_ed3b.yaml ed3b.enabled 未置 true（未获用户批准）"; exit 1; }
import sys, yaml
d = yaml.safe_load(open("configs/e11/task2_dose_ed3b.yaml", encoding="utf-8"))
sys.exit(0 if d["ed3b"]["enabled"] else 1)
EOF

for session in ed3b_train_seq ed3b_ueval; do
  if tmux has-session -t "$session" 2>/dev/null; then
    echo "STOP：tmux 会话已存在：$session；请先检查该会话状态"
    exit 1
  fi
done

# ---- 看门狗登记（Stop hook 读 logs/e10/watch_registry.json，列表格式）
$PY - << 'EOF'
import json
from pathlib import Path
reg = Path("logs/e10/watch_registry.json")
entries = json.loads(reg.read_text(encoding="utf-8")) if reg.exists() else []
entries = [e for e in entries if e.get("session") not in ("ed3b_train_seq", "ed3b_ueval")]
art = "artifacts/e11_task2_protocol/task2_dose_ed3b_20261130"
entries += [
  {"session": "ed3b_train_seq", "log": "logs/e11_task2_dose/ED3B_dolly_s42_U_gpu2.log",
   "expect": [f"{art}/dolly_s42/traj_U_ed3b/global_084.safetensors"],
   "note": "E-D3b GPU2 U→00 串行（r61–84 稳定性延长）；失败即停"},
  {"session": "ed3b_train_seq", "log": "logs/e11_task2_dose/ED3B_dolly_s42_00_gpu2.log",
   "expect": [f"{art}/dolly_s42/traj_U_ed3b/global_084.safetensors",
              f"{art}/dolly_s42/traj_00_ed3b/global_084.safetensors"],
   "note": "E-D3b 00 分支段（U 完成后串行）；失败即停"},
  {"session": "ed3b_ueval", "log": "logs/e11_task2_dose/ED3B_dolly_s42_ueval_gpu0.log",
   "expect": [f"{art}/analysis/u_upload_eval/traj_U_ed3b/round_084.json"],
   "note": "E-D3b U 上传评价 GPU0 并发（r61–84 每轮一次 + consumed 哈希核验）"},
]
reg.parent.mkdir(parents=True, exist_ok=True)
reg.write_text(json.dumps(entries, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"e10 watchdog registered: {len(entries)} entries")
EOF

tmux new-session -d -s ed3b_train_seq \
  "cd /home/marktom/FedLoRA-Guard || exit 1; bash scripts/e11_task2_dose_ed3b_seq.sh"
tmux new-session -d -s ed3b_ueval \
  "cd /home/marktom/FedLoRA-Guard || exit 1; set -o pipefail; $PY -m src.e11.task2_dose.run eval-uploads-ed3b --gpu 0 2>&1 | tee -a $LOGDIR/ED3B_dolly_s42_ueval_gpu0.log; rc=\$?; echo EXIT_\${rc} >> $LOGDIR/ED3B_dolly_s42_ueval_gpu0.log; exit \${rc}"

echo "E-D3b 已启动：ed3b_train_seq（GPU2：U → 00 串行）｜ ed3b_ueval（GPU0：上传评价并发追评）"
echo "attach：tmux attach -t ed3b_train_seq / ed3b_ueval"
