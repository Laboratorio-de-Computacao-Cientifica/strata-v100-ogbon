# Handoff — Strata on one Tesla V100 32 GB

## What is installed

| Item | Value |
|---|---|
| Strata commit | `03bfd7fa6b43cb5cde8f060b01ffb526eda0d7b3` (tag `v0.2.47`) |
| Engine version | 0.1.99 |
| CUDA toolkit | 12.6 (`/usr/local/cuda-12.6`), built for `sm_70` only |
| Driver | 560.35.03 |
| GPU | Tesla V100-PCIE-32GB, compute capability 7.0, **GPU 0 only** |
| Host compiler | GCC 13.4.0 (`module load gcc/13.4.0`) |
| Assembler | binutils 2.42, built locally at `tools/binutils` |
| Python | 3.11.15 in `.venv` |
| Port | 8082, bound to `127.0.0.1` |

## Engines

| Binary | Built from | Notes |
|---|---|---|
| `build-q4lite/strata` | `engine/` with `-DSTRATA_GEOMETRY=q4_lite` | Qwen4-35B-A3B |
| `build-dsv41/strata-dsv41` | `engine/src/dsv41/` | DeepSeek-V4.1-Flash-1214 |

Both need `LD_LIBRARY_PATH=/opt/share/gcc/13.4.0/lib64` (set through the run
configs' `lib_dirs`).

## Models

| Model | Quantization | Files | Size |
|---|---|---|---|
| Qwen4-35B-A3B | Compact (`.strata` v3) + PLE Q4 + MTP + Vision | `models/Qwen4-35B-A3B-*.strata`, `-PLE-Q4.gguf` | 28.1 GB |
| DeepSeek-V4.1-Flash-1214 | GSQ-RCO IQ1_S (5 shards) + Engram IQ4_NL + DSpark-3 drafter | `models/DeepSeek-V4.1-Flash-1214-*.gguf`, `models/dspark-*.gguf` | 96.71 GiB + 103 GiB + 7.92 GiB |

Qwen4's `.strata` tier was converted once for the main engine into
`models/main/compact/` (dense GGUF, Q4S v6 pack, expert profile, MTP runtime,
vision mmproj) by `scripts/prepare-qwen4.py`.

## Configuration

- `config/qwen4-compact.json` — Qwen4-35B-A3B Compact, `--kv int8`, `--kv-grow`,
  `--max-context 1048576`, MTP drafter (`--spec 2`), vision off.
- `config/deepseek-iq1s.json` — DeepSeek-V4.1-Flash-1214 IQ1_S, `--engram`,
  `--max-context 1048576`, DSpark-3 drafter (`--dspark-gguf ... --dspark auto`),
  vision tower (`--mmproj ... --vision-mode gpu`), `gpu: [0,1,2]` with
  `layer_split: "auto"`.

## Scripts

| Script | Purpose |
|---|---|
| `start.sh [qwen4\|deepseek]` | start the API on port 8082 on the config's `gpu` list, wait for `/health` |
| `stop.sh [model]` | stop the server and any orphan engine |
| `status.sh` | pid, port, GPU, VRAM, RAM |
| `test-api.sh` | `/health`, `/v1/models`, one chat completion |
| `scripts/benchmark.py` | progressive context benchmark |
| `scripts/download-models.sh` | re-download the pinned model files |
| `scripts/prepare-qwen4.py` | convert the Qwen4 `.strata` tier for the main engine |

## Validated results

Qwen4-35B-A3B Compact, single V100, `--kv int8`, MTP on:

| Prompt tokens | Prompt tok/s | Decode tok/s | Peak VRAM |
|---:|---:|---:|---:|
| 3,527 | 3,091 | 107.5 | 19.8 GB |
| 28,103 | 3,485 | 108.9 | 20.0 GB |
| 112,367 | 3,289 | 96.3 | 20.9 GB |
| 224,711 | 2,725 | 88.4 | 22.2 GB |
| 449,399 | 2,337 | 97.2 | 24.7 GB |
| 898,799 | 1,754 | 110.5 | 29.7 GB |

The 1M-context request (898,799 prompt tokens) completed in 261 s.

> **Shared-node note.** These numbers were taken while the node was idle. A
> later re-test with another user's Python processes at ~2,500% CPU on the same
> host (load average 5–19) gave 45–56 tok/s decode for the same model and
> config. Re-measure on an idle node before comparing.

DeepSeek-V4.1-Flash-1214 IQ1_S, 3 V100s (layer split 0-12 / 13-25 / 26-39 +
the 3 `mtp.*` blocks on GPU 0), Engram IQ4_NL from host RAM, DSpark-3 drafter
on:

| Prompt tokens | Prompt tok/s | Decode tok/s |
|---:|---:|---:|
| 3,243 | 578.8 | 34.1 |
| 25,771 | 1,153.7 | 31.8 |
| 103,013 | 1,370.5 | 32.0 |

Drafter acceptance: 253 of 420 drafts (60.2%). VRAM 32.0 GB of 32 GB per card.

Baseline — same model, `--dspark off`, single GPU:

| Prompt tokens | Prompt tok/s | Decode tok/s | Peak VRAM |
|---:|---:|---:|---:|
| 46 | 58.6 | 27.4 | 31.0 GB |
| 3,243 | 335.2 | 29.8 | 31.2 GB |
| 25,771 | 911.7 | 29.2 | 31.2 GB |
| 103,013 | 1,155.3 | 28.7 | 31.2 GB |
| 205,995 | 1,112.4 | 28.9 | 31.2 GB |
| 411,959 | 975.9 | 26.8 | 31.2 GB |
| 823,909 | 765.1 | 24.8 | 31.2 GB |

Decode is flat at ~27–34 tok/s because the experts that do not fit the cards
and the Engram table are read from host RAM. The drafter adds ~15–22% decode at
4K–32K prompt tokens.

## Open items

- A full 1,048,576-token prompt was not sent; the largest exercised was 898,799
  tokens on Qwen4 and 823,909 on DeepSeek.
- The DSpark-3 drafter and the vision tower are on for DeepSeek; the tower is
  lazy (0 MiB idle, 323 MiB during an image encode).
- No API key is configured; the server is loopback-only.
