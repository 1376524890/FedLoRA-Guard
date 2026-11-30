#!/usr/bin/env bash
# 内存上限启动器：systemd-run 用户级 cgroup 限制峰值内存，超限进程被杀
# （退出码 143/137）而不是拖垮整机。用法： run_mem_capped.sh <MemoryMax> <命令...>
# 例： run_mem_capped.sh 24G python -m src.e11.task2_dose.run detect --src ed3b-u
#
# MemorySwapMax=0（2026-11-30 修复）：本机配有 swap，cgroup v2 默认允许换出——
# 只设 MemoryMax 时超限匿名页会被换到 swap（进程冻结拖慢而非被杀，曾致 RSS
# 冻结事故行为不干脆）。同时禁 swap 后超限即 OOM kill，上限真正硬性。
# 注意：数值产物复现纪律——不得通过 OMP_NUM_THREADS 控资源（ulp 差异可翻转
# 阈值分类），资源限制只用本脚本的 MemoryMax/MemorySwapMax。
set -euo pipefail
MEM="${1:?用法: run_mem_capped.sh <MemoryMax 如 16G> <命令...>}"
shift
exec systemd-run --user --scope --quiet -p MemoryMax="$MEM" -p MemorySwapMax=0 "$@"
