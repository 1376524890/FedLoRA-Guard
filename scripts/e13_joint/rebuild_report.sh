#!/usr/bin/env bash
# One-command CPU-only rebuild of all E13 deliverables from frozen E12 inputs.
# Never launches GPU work, never modifies E12, never pushes.
set -euo pipefail
cd /home/marktom/FedLoRA-Guard-e13-joint
export TMPDIR="$PWD/.work/e13_joint/temp"
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
mkdir -p .work/e13_joint/temp .work/e13_joint/logs .work/e13_joint/state
PY=/home/marktom/miniconda3/envs/fllora/bin/python
"$PY" scripts/e13_joint/freeze_protocol.py
"$PY" scripts/e13_joint/check_environment.py
"$PY" scripts/e13_joint/audit_geometry.py
"$PY" scripts/e13_joint/analyze_behavior.py
"$PY" scripts/e13_joint/make_figures.py
"$PY" scripts/e13_joint/scorer_audit.py
"$PY" scripts/e13_joint/update_run_status.py
"$PY" scripts/e13_joint/build_report.py
"$PY" scripts/e13_joint/finalize.py
echo "REBUILD_OK $(date -Iseconds)"
