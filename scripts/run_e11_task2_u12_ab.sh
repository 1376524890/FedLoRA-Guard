#!/usr/bin/env bash
# E11 Task2 U1/U2 联合参照与 A/B 对称因子混合：唯一执行入口（所有阶段都经本脚本；禁止调用历史包入口）。
#   bash scripts/run_e11_task2_u12_ab.sh --stage audit                    # CPU 只读：P0 输入/数据/历史哈希审计
#   bash scripts/run_e11_task2_u12_ab.sh --stage audit --history full     # 历史哈希链全量（读约 200GB）
#   bash scripts/run_e11_task2_u12_ab.sh --stage manifest                 # CPU：写出数据 manifest（幂等）
#   bash scripts/run_e11_task2_u12_ab.sh --stage verify-math --workers 4  # CPU：真实历史张量 + 真实 FedAvg 核验
#   bash scripts/run_e11_task2_u12_ab.sh --stage isolation                # CPU：新旧入口/配置隔离
#   bash scripts/run_e11_task2_u12_ab.sh --stage report                   # CPU：启动准备状态汇总
#   bash scripts/run_e11_task2_u12_ab.sh --test                           # CPU 测试（真实冻结数据与历史张量，只读）
#   bash scripts/run_e11_task2_u12_ab.sh --stage smoke --series dolly_s42 --gpu 0 --approved        # GPU 冒烟（需批准）
#   bash scripts/run_e11_task2_u12_ab.sh --stage traj --series dolly_s42 --branch real --gpu 0 --approved   # 正式训练（需批准 + enabled）
# 退出码：0 通过；2 完成但有未通过项；3 STOP；64 用法错误。
set -euo pipefail
cd "$(dirname "$0")/.."
PY=/home/marktom/miniconda3/envs/fllora/bin/python
export PYTHONUNBUFFERED=1
# 临时文件只允许在仓库内 .tmp_files/e11_task2_u12_ab/ 下（禁止读写 /tmp）
export TMPDIR="$PWD/.tmp_files/e11_task2_u12_ab/tmp"
mkdir -p "$TMPDIR"
case "${1:-}" in
  --test)      shift; exec $PY -m pytest tests/test_e11_task2_u12_ab.py -q -p no:cacheprovider --basetemp=.tmp_files/e11_task2_u12_ab/pytest_tmp "$@" ;;
  --stage)     shift; exec $PY -m src.e11.task2_u12_ab.run --stage "$@" ;;
  *)           echo "usage: $0 --stage <audit|manifest|verify-math|verify-joint|interaction|isolation|calibrate|replay|defenses|pin-shadow-g|freeze-lambda|report|smoke|shadow-train|shadow-search|traj|train-all|evaluate> [...] | --test" >&2; exit 64 ;;
esac
