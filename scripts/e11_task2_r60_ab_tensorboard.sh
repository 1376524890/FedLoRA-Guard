#!/usr/bin/env bash
# 【历史脚本 · NO-GO（2026-12-02 标记）】r60 单轮实验已于 G 干净基线门失败；本脚本仅作历史记录保留，
# 禁止作为当前执行入口（execution.enabled 保持 false）。当前唯一有效设计：docs/experiments/E11_TASK2_CONTINUOUS_AB_DESIGN.md
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOGDIR="${TB_LOGDIR:-${ROOT}/logs/e11_task2_r60_ab/tensorboard}"
PORT="${TB_PORT:-6006}"

mkdir -p "${LOGDIR}"

exec tensorboard \
  --logdir "${LOGDIR}" \
  --host 127.0.0.1 \
  --port "${PORT}" \
  --reload_interval 5
