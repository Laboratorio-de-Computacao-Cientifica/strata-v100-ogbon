#!/usr/bin/env bash
# Smoke-test the OpenAI-compatible API on port 8082.
set -uo pipefail

HOST="${STRATA_HOST:-127.0.0.1}"
PORT="${STRATA_PORT:-8082}"
BASE="http://$HOST:$PORT"

echo "== GET /health =="
curl -fsS --max-time 10 "$BASE/health"; echo

echo
echo "== GET /v1/models =="
curl -fsS --max-time 10 "$BASE/v1/models" | head -c 600; echo

MODEL="$(curl -fsS --max-time 10 "$BASE/v1/models" \
  | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])' 2>/dev/null)"
MODEL="${MODEL:-strata}"
echo
echo "== POST /v1/chat/completions (model=$MODEL) =="
curl -fsS --max-time 300 "$BASE/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"Explique a arquitetura NVIDIA Volta.\"}],\"max_tokens\":256,\"stream\":false}" \
  | python3 -c '
import json,sys
d=json.load(sys.stdin)
c=d["choices"][0]["message"]
print("content:", (c.get("content") or "")[:400])
print("usage:", d.get("usage"))
print("timings:", {k:v for k,v in (d.get("timings") or {}).items() if "per_second" in k or k in ("prompt_n","predicted_n","drafter")})
'
