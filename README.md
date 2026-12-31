# Strata on a single Tesla V100 32 GB — Qwen4-35B-A3B and DeepSeek-V4.1-Flash-1214

Local inference service on **one** NVIDIA Tesla V100-PCIE-32GB (Volta, sm_70),
OpenAI-compatible API on **port 8082**, 1,048,576-token context configured.

## Hardware and software

| Item | Value |
|---|---|
| GPU | Tesla V100-PCIE-32GB, compute capability 7.0 (sm_70), 3 cards present, **only GPU 0 used** |
| Driver | 560.35.03 |
| CUDA toolkit | 12.6 (`/usr/local/cuda-12.6`) — CUDA 13 dropped Volta |
| Host compiler | GCC 13.4.0 (module `gcc/13.4.0`) |
| Assembler | binutils 2.42 built locally (system 2.30 cannot assemble AVX-VNNI) |
| CMake / Ninja | 3.31.6 / 1.13.2 (in `.venv`) |
| Python | 3.11.15 (module `python/3.11.15`) in `.venv` |
| CPU / RAM | 72 threads, 376 GiB RAM, 44 TB free on `/home/cimatec` |
| Strata | commit `03bfd7fa6b43cb5cde8f060b01ffb526eda0d7b3`, tag `v0.2.47` |

## Why the engines are built from source

The release feed ships CUDA 12 engines built with CUDA 12.9, whose `min_driver`
is 575.51. This host runs driver 560.35.03, so the prebuilt packages are refused.
Both engines are therefore compiled here with CUDA 12.6 for `sm_70` only.

## Engines

| Engine | Source | Build dir | Target |
|---|---|---|---|
| `strata` (Qwen4, geometry `q4_lite`) | `engine/` | `build-q4lite/` | `strata` |
| `strata-dsv41` (DeepSeek-V4.1) | `engine/src/dsv41/` | `build-dsv41/` | `strata-dsv41` |

Build commands (both need `module load gcc/13.4.0`, the local binutils on `PATH`,
and `CUDA_HOME=/usr/local/cuda-12.6`):

```sh
cmake -G Ninja -S engine -B build-q4lite -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_EXPERIMENTAL_SM60=ON -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DSTRATA_GEOMETRY=q4_lite -DCMAKE_CUDA_COMPILER=$CUDA_HOME/bin/nvcc
cmake --build build-q4lite --target strata -j 32

cmake -G Ninja -S engine/src/dsv41 -B build-dsv41 -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF \
  -DCMAKE_CUDA_ARCHITECTURES=70 -DCMAKE_CUDA_COMPILER=$CUDA_HOME/bin/nvcc
cmake --build build-dsv41 --target strata-dsv41 -j 32
```

`STRATA_EXPERIMENTAL_SM60=ON` is what allows `sm_70`; without it CMake refuses
the architecture. The engines link GCC 13's `libstdc++`, so the run configs carry
`"lib_dirs": ["/opt/share/gcc/13.4.0/lib64"]`.

## Models

### Qwen4-35B-A3B — Compact tier (`.strata` v3)

| File | Size |
|---|---:|
| `Qwen4-35B-A3B-Compact.strata` | 15,262,613,504 B |
| `Qwen4-35B-A3B-PLE-Q4.gguf` | 11,520,226,288 B |
| `Qwen4-35B-A3B-MTP.strata` | 375,226,368 B |
| `Qwen4-35B-A3B-Vision.strata` | 893,190,144 B |
| `tokenizer/*` | 4 files |

Compact is the only tier that fits 1M context on 32 GB: the fit model gives
27.3 GiB for Compact at 1M with int8 KV, against 36.3 GiB for Balanced.

The `.strata` tier is converted once for the main engine with the same chain
`setup.py` uses (`scripts/prepare-qwen4.py`): dense GGUF, Q4S v6 pack, expert
profile, MTP runtime, vision mmproj. Output lives in `models/main/compact/`.

### DeepSeek-V4.1-Flash-1214 — GSQ-RCO IQ1_S

| File | Size |
|---|---:|
| `...-IQ1_S-00001-of-00005.gguf` | 5,779,749 B |
| `...-IQ1_S-00002-of-00005.gguf` | 20,674,880,256 B |
| `...-IQ1_S-00003-of-00005.gguf` | 19,119,145,088 B |
| `...-IQ1_S-00004-of-00005.gguf` | 39,443,632,000 B |
| `...-IQ1_S-00005-of-00005.gguf` | 24,596,993,728 B |
| `...-Engram-IQ4_NL.gguf` | 110,595,290,720 B |

IQ1_S is 96.71 GiB of weights; the dense trunk (~5.8 GiB) and the hot expert
pool live in VRAM, the rest of the experts and the Engram table are read from
host RAM (376 GiB here). The Engram table is **required** — the engine stops
with `Engram layer 1: engram.embed.weight is missing` without it.

The model's own metadata already declares `context_length = 1048576` with
`rope.scaling.type = yarn`, `factor = 16.0`, `original_context_length = 65536`,
so no extra RoPE flags are passed.

## Service

```sh
./start.sh qwen4      # Qwen4-35B-A3B Compact on port 8082
./start.sh deepseek   # DeepSeek-V4.1-Flash-1214 IQ1_S on port 8082
./stop.sh             # stop whatever is running
./status.sh           # pid, port, GPU, VRAM, RAM
./test-api.sh         # /health, /v1/models, one chat completion
```

`start.sh` pins `CUDA_VISIBLE_DEVICES` to one card (`STRATA_GPU`, default 0),
waits for `/health`, and writes `logs/server-<model>.log`.

Endpoints: `GET /health`, `GET /v1/models`, `POST /v1/chat/completions`
(OpenAI-compatible). The server binds `127.0.0.1` only.

## Measured performance (single V100, GPU 0)

Qwen4-35B-A3B Compact, `--kv int8`, `--kv-grow`, MTP drafter on:

| Prompt tokens | Prompt tok/s | Decode tok/s | Peak VRAM |
|---:|---:|---:|---:|
| 3,527 | 3,091 | 107.5 | 19.8 GB |
| 28,103 | 3,485 | 108.9 | 20.0 GB |
| 112,367 | 3,289 | 96.3 | 20.9 GB |
| 224,711 | 2,725 | 88.4 | 22.2 GB |
| 449,399 | 2,337 | 97.2 | 24.7 GB |
| 898,799 | 1,754 | 110.5 | 29.7 GB |

The 1M-context request (898,799 prompt tokens) completed in 261 s with no error.

> **Shared-node note.** These numbers were taken while the node was idle. A
> later re-test with another user's Python processes at ~2,500% CPU on the same
> host (load average 5–19) gave 45–56 tok/s decode for the same model and
> config. Re-measure on an idle node before comparing.

DeepSeek-V4.1-Flash-1214 IQ1_S, Engram IQ4_NL from host RAM, `--dspark off`:

| Prompt tokens | Prompt tok/s | Decode tok/s | Peak VRAM |
|---:|---:|---:|---:|
| 46 | 58.6 | 27.4 | 31.0 GB |
| 3,243 | 335.2 | 29.8 | 31.2 GB |
| 25,771 | 911.7 | 29.2 | 31.2 GB |
| 103,013 | 1,155.3 | 28.7 | 31.2 GB |
| 205,995 | 1,112.4 | 28.9 | 31.2 GB |
| 411,959 | 975.9 | 26.8 | 31.2 GB |
| 823,909 | 765.1 | 24.8 | 31.2 GB |

Decode is flat at ~27–30 tok/s because the experts that do not fit the card and
the 103 GiB Engram table are read from host RAM; the cost does not grow with
context.

## Limits

- Only `sm_70` machine code is in these binaries; they will not run on a newer
  card without a rebuild.
- The 1M context is configured and exercised to ~900K prompt tokens on Qwen4
  and ~824K on DeepSeek; a full 1,048,576-token prompt was not sent.
- DeepSeek runs with `--dspark off` and `--vision off` to keep VRAM for the
  model; the DSpark-3 drafter and the vision projector are not used.
- No API key is set; the server is bound to loopback.
