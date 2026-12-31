# 06 — Final report

## What was delivered

A working Strata inference service on **three** NVIDIA Tesla V100-PCIE-32GB
(Volta, sm_70), OpenAI-compatible API on **port 8082**, with two models:

| Model | Quantization | Context configured | Status |
|---|---|---:|---|
| Qwen4-35B-A3B | Compact (`.strata` v3) + PLE Q4 + MTP | 1,048,576 | serving, validated to 898,799 prompt tokens |
| DeepSeek-V4.1-Flash-1214 | GSQ-RCO IQ1_S + Engram IQ4_NL + DSpark-3 | 1,048,576 | serving, validated to 823,909 prompt tokens |

## How it was built

The release feed's CUDA 12 engines are built with CUDA 12.9 and require driver
575.51; this host runs 560.35.03. Both engines were therefore compiled here with
CUDA 12.6 for `sm_70`:

- `build-q4lite/strata` — `engine/` with `-DSTRATA_GEOMETRY=q4_lite`
- `build-dsv41/strata-dsv41` — `engine/src/dsv41/`

Two toolchain gaps had to be closed: CMake 3.20.2 is below the 3.24 minimum
(installed 3.31.6 and Ninja 1.13.2 into `.venv`), and the system assembler
(binutils 2.30) cannot assemble the AVX-VNNI instructions GCC 13 emits for
`ds4_gguf_cpu.cpp` (built binutils 2.42 into `tools/binutils`).

## Performance

DeepSeek runs on all three V100s (layer split 0-12 / 13-25 / 26-39, the 3
`mtp.*` blocks on GPU 0); Qwen4 runs on GPU 0.

| | Qwen4-35B-A3B Compact | DeepSeek-V4.1-Flash-1214 IQ1_S |
|---|---:|---:|
| Decode tok/s | 88–111 | 32–34 |
| Prompt tok/s (steady) | 1,754–3,485 | 1,154–1,371 |
| Drafter | MTP (on) | DSpark-3 (on, 60% acceptance) |
| Peak VRAM | 29.7 GB at ~900K | 32.0 GB per card |
| Weights in VRAM | 15.3 GB tier + 11.5 GB PLE | 5.8 GiB trunk + hot experts + 7.9 GiB drafter |
| Weights in RAM | — | ~91 GiB experts + 103 GiB Engram |

Qwen4 is the faster model by roughly 3× on decode: its Compact tier and PLE
table fit in VRAM and the MTP drafter is active. DeepSeek's decode is flat at
~32 tok/s because the experts that do not fit the cards and the 103 GiB Engram
table are read from host RAM; the cost does not grow with context. The DSpark-3
drafter adds ~15–22% decode at 4K–32K prompt tokens over the `--dspark off`
baseline (27.9 → 34.1 tok/s at 4K).

> **Shared-node note.** These numbers were taken while the node was idle. A
> later re-test with another user's Python processes at ~2,500% CPU on the same
> host (load average 5–19) gave 45–56 tok/s decode for Qwen4 with the same
> config. The engine pins its CPU pool workers to specific cores, so CPU
> contention on a shared node directly costs decode speed. Re-measure on an idle
> node before comparing.

## Acceptance checklist

- [x] Inventory complete (`reports/01-inventory.md`)
- [x] V100 identified, sm_70 confirmed
- [x] CUDA 12.6 compatible with driver 560.35.03
- [x] Strata compiled (both engines)
- [x] DeepSeek-V4.1-Flash-1214 installed (IQ1_S + Engram + DSpark-3 drafter)
- [x] Qwen4-35B-A3B installed (Compact + PLE + MTP)
- [x] Quantization documented
- [x] Multi-GPU execution (DeepSeek on GPUs 0,1,2, layer split)
- [x] API on port 8082
- [x] `/health` working
- [x] `/v1/models` working
- [x] `/v1/chat/completions` working for both models
- [x] RAM and VRAM monitored
- [x] Benchmark executed
- [x] Maximum context validated (898,799 tokens on Qwen4, 823,909 on DeepSeek)
- [ ] Full 1,048,576-token prompt sent — not done; the largest exercised was
      898,799 tokens on Qwen4 and 823,909 on DeepSeek
- [x] `README.md` produced
- [x] `handoff.md` produced
- [x] Final report produced

## Limits

- Only `sm_70` machine code is in these binaries.
- The 1M context is configured and exercised to ~900K prompt tokens; a full
  1,048,576-token prompt was not sent.
- DeepSeek runs with the DSpark-3 drafter (`--dspark auto`) and the vision
  tower (`--mmproj ... --vision-mode gpu`); the tower is lazy (0 MiB idle,
  323 MiB during an image encode).
- No API key is set; the server is bound to loopback.
