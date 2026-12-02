#!/usr/bin/env bash
# E11 Task2 逐轮 U→A/B：唯一有效执行入口（所有阶段都经本脚本；禁止直接调用历史包入口）。
#   bash scripts/run_e11_task2_continuous_ab.sh --stage audit            # CPU 只读审计
#   bash scripts/run_e11_task2_continuous_ab.sh --stage verify-math       # CPU 真实张量数学验证
#   bash scripts/run_e11_task2_continuous_ab.sh --test                    # CPU 测试（真实历史产物，只读）
#   bash scripts/run_e11_task2_continuous_ab.sh --test-gpu 0              # GPU 冒烟测试（需批准）
#   bash scripts/run_e11_task2_continuous_ab.sh --stage traj --branch 10 --gpu 0 --approved   # 正式训练（需批准 + enabled）
set -euo pipefail
cd "$(dirname "$0")/.."
PY=/home/marktom/miniconda3/envs/fllora/bin/python
export PYTHONUNBUFFERED=1
case "${1:-}" in
  --test)      shift; exec $PY -m pytest tests/test_e11_task2_continuous_ab.py -q -p no:cacheprovider --basetemp=.tmp_files/e11_task2_continuous_ab/pytest_tmp "$@" ;;
  --test-gpu)  GPU="${2:?gpu id}"; shift 2; E11_CONTINUOUS_AB_GPU_TESTS=1 CUDA_VISIBLE_DEVICES="$GPU" exec $PY -m pytest tests/test_e11_task2_continuous_ab.py -q -p no:cacheprovider --basetemp=.tmp_files/e11_task2_continuous_ab/pytest_tmp -k gpu "$@" ;;
  --stage)     shift; exec $PY -m src.e11.task2_continuous_ab.run --stage "$@" ;;
  *)           echo "usage: $0 --stage <audit|verify-math|shadow-math|shadow-train|shadow-search|traj|train-all|report> [...] | --test | --test-gpu N" >&2; exit 64 ;;
esac
