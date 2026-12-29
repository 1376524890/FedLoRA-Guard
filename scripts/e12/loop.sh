#!/usr/bin/env bash
# Run with bash from the dedicated Linux E12 worktree.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
root="$PWD"
dir="$root/.work/e12"
mkdir -p "$dir/temp" "$dir/logs"
export TMPDIR="$dir/temp" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export E12_SOURCE="${E12_SOURCE:-$HOME/FedLoRA-Guard}"
export PATH="$HOME/.local/bin:$HOME/.claude/local:$PATH"
action="${1:-status}"
case "$action" in
  status)
    if flock -n "$dir/supervisor.lock" true; then echo "Controller offline"; else echo "Controller active"; fi
    cat reports/e12/PROGRESS.md reports/e12/ETA.md
    if [[ -f "$dir/events.jsonl" ]]; then tail -n 6 "$dir/events.jsonl"; fi
    exit 0 ;;
  pause) touch "$dir/PAUSE"; echo "No new jobs after the next tick"; exit 0 ;;
  stop) touch "$dir/STOP"; echo "Stopping E12 jobs; checkpoints retained"; exit 0 ;;
  start|resume) ;;
  *) echo 'usage: bash scripts/e12/loop.sh start|status|pause|resume|stop' >&2; exit 2 ;;
esac
[[ "$(git branch --show-current)" == experiment/e12-federated-lora-audit ]] || { echo 'Use the E12 branch' >&2; exit 1; }
exec 9>"$dir/watch.lock"
if ! flock -n 9; then
  if [[ "$action" == resume && ! -f "$dir/STOP" ]]; then rm -f "$dir/PAUSE"; fi
  echo "Watchdog already active. Check status."
  exit 0
fi
if [[ "$action" == start && ( -e "$dir/STOP" || -e "$dir/PAUSE" ) ]]; then
  echo "Manually stopped or paused. Use resume to restart." >&2
  exit 1
fi
if [[ "$action" == resume ]]; then rm -f "$dir/STOP" "$dir/PAUSE"; fi
if [[ -z "${E12_PYTHON:-}" ]]; then
  if [[ -x "$HOME/miniconda3/envs/fllora/bin/python" ]]; then
    E12_PYTHON="$HOME/miniconda3/envs/fllora/bin/python"
  else
    E12_PYTHON="$(command -v python3)"
  fi
fi
export PATH="$(dirname "$E12_PYTHON"):$PATH"
if [[ -z "${E12_AGENT:-}" ]]; then
  if command -v claude >/dev/null; then E12_AGENT=claude; else E12_AGENT=codex; fi
fi
[[ "$E12_AGENT" == claude || "$E12_AGENT" == codex ]] || exit 2
command -v "$E12_AGENT" >/dev/null || { echo "Missing $E12_AGENT CLI" >&2; exit 1; }
"$E12_PYTHON" -c 'import sys; assert sys.version_info >= (3, 10); import torch, transformers, safetensors, peft; print("CUDA devices:", torch.cuda.device_count())'
source_data="$E12_SOURCE/artifacts/e11_task1/task1_20261124/data"
target="artifacts/e11_task1/task1_20261124/data"
if [[ -d "$source_data" && ! -e "$target" && ! -L "$target" ]]; then
  mkdir -p "$(dirname "$target")"
  ln -s "$source_data" "$target"
fi
mkdir -p scripts/e12/tasks
"$E12_PYTHON" scripts/e12/audit.py >/dev/null
args=("$E12_PYTHON" scripts/e12/supervise.py run --engine "$E12_AGENT")
if [[ "${E12_PUBLISH:-1}" == 1 ]]; then args+=(--publish); fi
# FD 9 is inherited by the watcher, not by the training or agent processes.
nohup bash -c '
  while [[ ! -e .work/e12/STOP ]]; do
    "$@" 9>&-
    rc=$?
    if [[ -e .work/e12/STOP ]]; then exit "$rc"; fi
    echo "controller exited $rc; rechecking in 60 s"
    sleep 60
  done
' e12-watch "${args[@]}" </dev/null >>"$dir/logs/controller.log" 2>&1 &
watch=$!
echo "$watch" > "$dir/watch.pid"
echo "E12 watchdog PID $watch, local agent $E12_AGENT"
for tick in {1..20}; do
  if ! flock -n "$dir/supervisor.lock" true; then
    echo "E12 controller active. Use bash scripts/e12/loop.sh status"
    exit 0
  fi
  sleep 1
done
tail -n 25 "$dir/logs/controller.log" >&2
exit 1
