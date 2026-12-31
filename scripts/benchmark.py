#!/usr/bin/env python3
"""Progressive context benchmark against the running Strata API (port 8082).

For each context size it sends a prompt of roughly that many tokens and records
prompt tok/s, decode tok/s, TTFT and peak VRAM. Contexts that the server refuses
or that fail are recorded as such, never silently skipped.
"""
import argparse
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request

BASE = "http://127.0.0.1:8082"


def post(path, payload, timeout=7200):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(BASE + path, data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def vram_mib():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True, timeout=10)
        return max(int(x) for x in out.split())
    except Exception:
        return -1


def make_prompt(tokens):
    # ~4 chars per token for English prose; the server reports the real count.
    unit = ("The quick brown fox jumps over the lazy dog while the engine "
            "measures prompt throughput on a single Tesla V100. ")
    reps = max(1, int(tokens * 4 / len(unit)))
    return unit * reps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--contexts", default="4096,8192,16384,32768,65536,131072")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    model = json.loads(urllib.request.urlopen(BASE + "/v1/models", timeout=10).read())
    model_id = model["data"][0]["id"]
    rows = []
    for ctx in [int(x) for x in a.contexts.split(",")]:
        prompt = make_prompt(ctx)
        t0 = time.time()
        try:
            r = post("/v1/chat/completions", {
                "model": model_id,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": a.max_tokens,
                "stream": False,
            })
            wall = time.time() - t0
            tm = r.get("timings") or {}
            row = {
                "context_target": ctx,
                "prompt_tokens": (r.get("usage") or {}).get("prompt_tokens"),
                "completion_tokens": (r.get("usage") or {}).get("completion_tokens"),
                "prompt_per_second": tm.get("prompt_per_second"),
                "predicted_per_second": tm.get("predicted_per_second"),
                "prompt_ms": tm.get("prompt_ms"),
                "predicted_ms": tm.get("predicted_ms"),
                "drafter": tm.get("drafter"),
                "wall_s": round(wall, 2),
                "vram_mib": vram_mib(),
                "ok": True,
            }
        except urllib.error.HTTPError as e:
            row = {"context_target": ctx, "ok": False,
                   "error": f"HTTP {e.code}: {e.read()[:300].decode('utf-8', 'replace')}"}
        except Exception as e:
            row = {"context_target": ctx, "ok": False, "error": str(e)[:300]}
        rows.append(row)
        print(json.dumps(row), flush=True)

    if a.out:
        with open(a.out, "w") as f:
            json.dump(rows, f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
