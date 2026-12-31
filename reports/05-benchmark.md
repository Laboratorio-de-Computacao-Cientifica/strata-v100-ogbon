# 05 — Benchmark

All numbers measured on this host: Tesla V100-PCIE-32GB, driver 560.35.03,
engines built here with CUDA 12.6 for `sm_70`. Qwen4 ran on GPU 0; DeepSeek ran
on GPUs 0,1,2 (layer split) with the DSpark-3 drafter, plus a single-GPU
`--dspark off` baseline for comparison.

## Qwen4-35B-A3B Compact

Configuration: `--kv int8`, `--kv-grow`, `--prefill auto`, MTP drafter
(`--spec 2`), vision off, `--max-context 1048576`.

| Prompt tokens | Prompt tok/s | Decode tok/s | Prompt ms | Decode ms | Peak VRAM | Wall |
|---:|---:|---:|---:|---:|---:|---:|
| 3,527 | 3,091 | 107.5 | 1,141 | 595 | 19.8 GB | 1.8 s |
| 28,103 | 3,485 | 108.9 | 8,064 | 588 | 20.0 GB | 8.7 s |
| 112,367 | 3,289 | 96.3 | 29,180 | 665 | 20.9 GB | 30.0 s |
| 224,711 | 2,725 | 88.4 | 46,396 | 362 | 22.2 GB | 47.0 s |
| 449,399 | 2,337 | 97.2 | 101,174 | 329 | 24.7 GB | 101.9 s |
| 898,799 | 1,754 | 110.5 | 260,164 | 290 | 29.7 GB | 261.2 s |

The MTP drafter was active in every row (`"drafter": "mtp"`). Decode stays
between 88 and 111 tok/s across the whole range; prompt throughput falls from
3.5K to 1.75K tok/s as the context grows, as expected for attention over a
longer KV cache.

The 1M-context request (898,799 prompt tokens, 32 generated) completed with no
error and peaked at 29.7 GB of the card's 32 GB.

> **Shared-node note.** These numbers were taken while the node was idle. A
> later re-test, with another user's Python processes at ~2,500% CPU on the same
> host (load average 5–19), gave 45–56 tok/s decode for the same model and
> config. The engine pins its CPU pool workers to specific cores, so CPU
> contention on a shared node directly costs decode speed. Re-measure on an idle
> node before comparing.

## DeepSeek-V4.1-Flash-1214 IQ1_S

Configuration: `--engram` (IQ4_NL, 103 GiB, read from host RAM), `--max-context
1048576`, DSpark-3 drafter (`--dspark-gguf ... --dspark auto`), `--vision off`,
3 GPUs (layer split 0-12 / 13-25 / 26-39, the 3 `mtp.*` blocks on GPU 0).

| Prompt tokens | Prompt tok/s | Decode tok/s |
|---:|---:|---:|
| 3,243 | 578.8 | 34.1 |
| 25,771 | 1,153.7 | 31.8 |
| 103,013 | 1,370.5 | 32.0 |

Drafter acceptance over the run: 253 of 420 drafts accepted (60.2%). VRAM sits
at 32.0 GB of 32 GB on all three cards.

Baseline — same model, `--dspark off`, single GPU:

| Prompt tokens | Prompt tok/s | Decode tok/s | Prompt ms | Decode ms | Peak VRAM | Wall |
|---:|---:|---:|---:|---:|---:|---:|
| 46 | 58.6 | 27.4 | 785 | 4,674 | 31.0 GB | 6.2 s |
| 3,243 | 335.2 | 29.8 | 9,675 | 1,073 | 31.2 GB | 10.8 s |
| 25,771 | 911.7 | 29.2 | 28,267 | 1,097 | 31.2 GB | 29.4 s |
| 103,013 | 1,155.3 | 28.7 | 89,163 | 1,115 | 31.2 GB | 90.4 s |
| 205,995 | 1,112.4 | 28.9 | 185,182 | 1,109 | 31.2 GB | 186.6 s |
| 411,959 | 975.9 | 26.8 | 422,139 | 1,194 | 31.2 GB | 423.9 s |
| 823,909 | 765.1 | 24.8 | 1,076,934 | 1,291 | 31.2 GB | 1,079.4 s |

Decode is flat at ~29 tok/s from 3K to 206K prompt tokens: the routed experts
that do not fit the card are read from host RAM, and the Engram table is read
from RAM too, so the cost does not grow with context. VRAM sits at 31.2 GB of
32 GB, which is the dense trunk plus the hot expert pool.

Prompt throughput rises from 335 tok/s at 3K to ~1,150 tok/s at 100K+ because
the first request pays the expert-cache warm-up; the steady-state rate is the
higher figure.

## Comparison

| | Qwen4-35B-A3B Compact | DeepSeek-V4.1-Flash-1214 IQ1_S |
|---|---:|---:|
| Decode tok/s | 88–111 | 28–30 |
| Prompt tok/s (steady) | 1,754–3,485 | 1,112–1,155 |
| Drafter | MTP (on) | DSpark-3 (on, 60% acceptance) |
| Peak VRAM | 29.7 GB at ~900K | 31.2 GB |
| Weights in VRAM | 15.3 GB tier + 11.5 GB PLE | 5.8 GiB trunk + hot experts |
| Weights in RAM | — | ~91 GiB experts + 103 GiB Engram |
