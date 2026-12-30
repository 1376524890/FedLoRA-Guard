#!/usr/bin/env bash
# 24h bounded E13 incremental watcher wrapper (single instance via flock in Python).
# Read-only on E12; never touches GPUs; commits E13 reports locally (never pushes).
set -euo pipefail
cd /home/marktom/FedLoRA-Guard-e13-joint
export TMPDIR="$PWD/.work/e13_joint/temp"
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
mkdir -p .work/e13_joint/temp .work/e13_joint/logs .work/e13_joint/state
exec /home/marktom/miniconda3/envs/fllora/bin/python scripts/e13_joint/incremental_watch.py "$@"
