# 04 — Configuration

## Service

| Setting | Value |
|---|---|
| Host | `127.0.0.1` |
| Port | 8082 |
| GPU | 0 only (`CUDA_VISIBLE_DEVICES=0`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`) |
| API key | none (loopback only) |
| Parallel requests | 1 |

## Qwen4-35B-A3B Compact — `config/qwen4-compact.json`

| Flag | Value | Why |
|---|---|---|
| `--pack` | `models/main/compact/pack` | Q4S v6 pack from the conversion |
| `--native`, `--native-dense-gguf` | `models/main/compact/Compact.gguf` | dense trunk |
| `--ple-gguf` | `models/Qwen4-35B-A3B-PLE-Q4.gguf` | PLE n-gram table |
| `--expert-profile` | `models/main/compact/profile.bin` | hot-expert ranking |
| `--ple-io direct` | | unbuffered table reads, table never enters RAM |
| `--expert-cache auto` | | engine sizes the VRAM expert cache |
| `--kv-grow` | | KV takes VRAM only for the cells reached |
| `--kv int8` | | half the KV memory of fp16, faster prompt reads |
| `--prefill auto` | | engine picks the chunk (the config's `4096` is replaced) |
| `--max-context 1048576` | | 1M tokens |
| `--mtp .../mtp/rt --spec 2` | | MTP drafter, 2-token verify window |
| `--vision` + `vision` section | `strata-vision`, `mmproj-Qwen4-35B-A3B-Vision.gguf` | lazy GPU reader: 0 MiB VRAM idle, ~1.4 GiB while reading a picture, released after 120 s |

The server adds `--conversation-cache-mib 70144` and a spill directory from the
376 GiB of RAM.

## DeepSeek-V4.1-Flash-1214 IQ1_S — `config/deepseek-iq1s.json`

| Flag | Value | Why |
|---|---|---|
| `--model` | `...-IQ1_S-00001-of-00005.gguf` | shard 1; the engine discovers the rest |
| `--engram` | `...-Engram-IQ4_NL.gguf` | required by the engine |
| `--max-context 1048576` | | the model's own `context_length` |
| `--eos 1` | | the model's EOS id |
| `--dspark-gguf .../dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf` | | DSpark-3 MoE drafter (7.92 GiB) |
| `--dspark auto` | | load the drafter, drop it if the experts do not fit |
| `--mmproj .../mmproj-DeepSeek-V4.1-Flash-1214-Q8_0.gguf` | | vision tower (518 MB, 323 MiB) |
| `--vision-mode gpu` | | ViT on GPU 0, host memory between pictures |

No RoPE flags: the GGUF already declares `rope.scaling.type = yarn`,
`factor = 16.0`, `original_context_length = 65536`.

## Memory placement

- **Qwen4**: the Compact tier (15.3 GB) plus the PLE table (11.5 GB) and the
  MTP runtime fit in VRAM; the KV cache grows with the request (`--kv-grow`).
  Measured peak at ~900K prompt tokens: 29.7 GB of 32 GB.
- **DeepSeek**: the dense trunk (~5.8 GiB), a hot expert pool and the DSpark-3
  drafter live in VRAM; the remaining experts and the 103 GiB Engram table are
  read from host RAM (376 GiB here). With `gpu: [0,1,2]` and
  `layer_split: "auto"` the 40 layers split 0-12 / 13-25 / 26-39 and the 3
  `mtp.*` blocks sit on GPU 0.
