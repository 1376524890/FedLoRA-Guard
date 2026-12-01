#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOGDIR="${TB_LOGDIR:-${ROOT}/logs/e11_task2_r60_ab/tensorboard}"
PORT="${TB_PORT:-6006}"

if [[ ! -d "${LOGDIR}" ]]; then
  echo "TensorBoard log directory does not exist: ${LOGDIR}" >&2
  exit 1
fi

exec tensorboard \
  --logdir "${LOGDIR}" \
  --host 127.0.0.1 \
  --port "${PORT}" \
  --reload_interval 5
