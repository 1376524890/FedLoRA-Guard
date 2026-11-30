#!/usr/bin/env bash
# 内存上限启动器：systemd-run 用户级 cgroup 限制峰值内存，超限进程被杀
# （退出码 143/137）而不是拖垮整机。用法： run_mem_capped.sh <MemoryMax> <命令...>
# 例： run_mem_capped.sh 24G python -m src.e11.task2_dose.run detect --src ed3-u
set -euo pipefail
MEM="${1:?用法: run_mem_capped.sh <MemoryMax 如 16G> <命令...>}"
shift
exec systemd-run --user --scope --quiet -p MemoryMax="$MEM" "$@"
