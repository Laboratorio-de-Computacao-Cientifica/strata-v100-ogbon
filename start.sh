#!/usr/bin/env bash
# Start the Strata OpenAI-compatible API server on port 8082.
#
#   ./start.sh qwen4      Qwen4-35B-A3B Compact (default)
#   ./start.sh deepseek   DeepSeek-V4.1-Flash-1214 IQ1_S
#
# The cards come from the run config's "gpu" list (all three by default).
# Environment:
#   STRATA_GPU=0          override: use only this card (single GPU)
#   STRATA_PORT=8082      HTTP port (default 8082)
#   STRATA_HOST=127.0.0.1 bind address (default 127.0.0.1)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL="${1:-qwen4}"
GPU="${STRATA_GPU:-}"
PORT="${STRATA_PORT:-8082}"
HOST="${STRATA_HOST:-127.0.0.1}"

REPO="${STRATA_REPO:-/home/cimatec/william.vianna/Strata}"
PY="${STRATA_PYTHON:-$ROOT/.venv/bin/python}"
RUN_DIR="$ROOT/run"
LOG_DIR="$ROOT/logs"
mkdir -p "$RUN_DIR" "$LOG_DIR"

case "$MODEL" in
  qwen4|qwen4-compact) CONFIG="$ROOT/config/qwen4-compact.json" ;;
  deepseek|dsv41)      CONFIG="$ROOT/config/deepseek-iq1s.json" ;;
  *) echo "start.sh: unknown model '$MODEL' (use: qwen4 | deepseek)" >&2; exit 2 ;;
esac

PIDFILE="$RUN_DIR/strata-$MODEL.pid"
LOGFILE="$LOG_DIR/server-$MODEL.log"

if [[ -f "$PIDFILE" ]] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
  echo "already running: pid $(cat "$PIDFILE") on port $PORT"
  exit 0
fi

# --- preflight -------------------------------------------------------------
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "start.sh: nvidia-smi not found" >&2; exit 1
fi
if [[ ! -f "$CONFIG" ]]; then
  echo "start.sh: missing config $CONFIG" >&2; exit 1
fi
if [[ ! -x "$PY" ]]; then
  echo "start.sh: missing python at $PY" >&2; exit 1
fi

# Which cards: the config's "gpu" list, or STRATA_GPU when set.
if [[ -n "$GPU" ]]; then
  CARDS="$GPU"
else
  CARDS="$("$PY" -c 'import json,sys; d=json.load(open(sys.argv[1])); print(",".join(str(g) for g in (d.get("gpu") or [0])))' "$CONFIG")"
fi
for c in ${CARDS//,/ }; do
  if ! nvidia-smi -i "$c" >/dev/null 2>&1; then
    echo "start.sh: GPU $c not visible" >&2; exit 1
  fi
done

# The server sets CUDA_VISIBLE_DEVICES from the config's "gpu" list itself.
# STRATA_GPU overrides it for a single-card start.
if [[ -n "$GPU" ]]; then
  export CUDA_VISIBLE_DEVICES="$GPU"
fi
export CUDA_DEVICE_ORDER=PCI_BUS_ID
# Volta (sm_70) tuning table is on by default; keep the engine's own defaults.
unset STRATA_SM70_PERF STRATA_DEFAULTS 2>/dev/null || true

echo "starting $MODEL on GPU $CARDS, http://$HOST:$PORT"
nohup "$PY" "$REPO/terminal/strata.py" serve \
  --config "$CONFIG" --host "$HOST" --port "$PORT" \
  >>"$LOGFILE" 2>&1 &
echo $! >"$PIDFILE"
echo "pid $(cat "$PIDFILE"), log $LOGFILE"

# Wait for the API to answer (model load can take minutes).
for i in $(seq 1 600); do
  if ! kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
    echo "start.sh: server exited during startup; last lines:" >&2
    tail -20 "$LOGFILE" >&2
    rm -f "$PIDFILE"
    exit 1
  fi
  if curl -fsS --max-time 2 "http://$HOST:$PORT/health" >/dev/null 2>&1; then
    echo "ready: http://$HOST:$PORT/v1"
    exit 0
  fi
  sleep 2
done
echo "start.sh: timed out waiting for /health (still loading?)" >&2
exit 1
