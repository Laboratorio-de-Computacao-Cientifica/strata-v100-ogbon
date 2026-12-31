#!/usr/bin/env bash
# Stop the Strata API server started by start.sh.
#
#   ./stop.sh            stop every model started from this folder
#   ./stop.sh qwen4      stop only that model
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN_DIR="$ROOT/run"
MODEL="${1:-}"

stop_one() {
  local pidfile="$1" pid
  [[ -f "$pidfile" ]] || return 0
  pid="$(cat "$pidfile")"
  if ! kill -0 "$pid" 2>/dev/null; then
    rm -f "$pidfile"; return 0
  fi
  echo "stopping pid $pid ($(basename "$pidfile" .pid))"
  kill -TERM "$pid" 2>/dev/null || true
  for _ in $(seq 1 60); do
    kill -0 "$pid" 2>/dev/null || break
    sleep 1
  done
  if kill -0 "$pid" 2>/dev/null; then
    echo "  still alive after 60s, sending SIGKILL"
    kill -KILL "$pid" 2>/dev/null || true
  fi
  rm -f "$pidfile"
}

if [[ -n "$MODEL" ]]; then
  stop_one "$RUN_DIR/strata-$MODEL.pid"
else
  for f in "$RUN_DIR"/strata-*.pid; do
    [[ -e "$f" ]] && stop_one "$f"
  done
fi

# The engine is a child of the server; make sure no orphan holds the GPU.
pkill -f "strata-deepseek-v100/build-q4lite/strata --pack" 2>/dev/null || true
pkill -f "strata-deepseek-v100/build-dsv41/strata-dsv41 --model" 2>/dev/null || true
echo "stopped"
