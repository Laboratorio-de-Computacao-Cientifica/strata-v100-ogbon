#!/usr/bin/env bash
# Show what the Strata service is doing: pid, port, GPU, VRAM, RAM, model, context.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN_DIR="$ROOT/run"
PORT="${STRATA_PORT:-8082}"
HOST="${STRATA_HOST:-127.0.0.1}"

echo "== service =="
found=0
for f in "$RUN_DIR"/strata-*.pid; do
  [[ -e "$f" ]] || continue
  found=1
  pid="$(cat "$f")"
  name="$(basename "$f" .pid)"
  if kill -0 "$pid" 2>/dev/null; then
    echo "$name: running, pid $pid"
  else
    echo "$name: stale pidfile ($pid not running)"
  fi
done
[[ "$found" = 1 ]] || echo "no pidfile in $RUN_DIR"

echo
echo "== api =="
if curl -fsS --max-time 3 "http://$HOST:$PORT/health" 2>/dev/null; then
  echo
else
  echo "http://$HOST:$PORT/health: not answering"
fi

echo
echo "== gpu =="
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu \
  --format=csv 2>/dev/null || echo "nvidia-smi unavailable"

echo
echo "== memory =="
free -h | head -2

echo
echo "== engine processes =="
pgrep -fa "strata-deepseek-v100/build-(q4lite|dsv41)" | head -5 || echo "none"
