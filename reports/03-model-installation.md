# 03 — Model installation

## Qwen4-35B-A3B — Compact tier

Downloaded from `strata-engine/Qwen4-35B-A3B-Strata` (the source the Strata
catalog pins):

| File | Bytes |
|---|---:|
| `Qwen4-35B-A3B-Compact.strata` | 15,262,613,504 |
| `Qwen4-35B-A3B-PLE-Q4.gguf` | 11,520,226,288 |
| `Qwen4-35B-A3B-MTP.strata` | 375,226,368 |
| `Qwen4-35B-A3B-Vision.strata` | 893,190,144 |
| `tokenizer/{tokenizer.json,tokenizer_config.json,chat_template.jinja,generation_config.json}` | 13,305,274 / 8,645 / 11,897 / 201 |

Compact is the only tier that fits 1M context on 32 GB: the catalog's fit model
gives 27.3 GiB for Compact at 1M with int8 KV against 36.3 GiB for Balanced.

### Conversion for the main engine

The `.strata` tier is not read directly by the main `strata` engine; it is
converted once with the same chain `setup.py` uses (`scripts/prepare-qwen4.py`):

1. `qwen4_strata_to_gguf.py` with `Q4S_ROT=0` → `models/main/compact/Compact.gguf`
   (1,021 tensors, 3.59 GB)
2. `iq_pack.py --compat-bf16` → `models/main/compact/pack` (901 tensors, 251
   served natively, arena 1.70 GiB)
3. `qwen4_strata_pack_fix.py --q4s` → `native_experts.txt` v6, 40 layers × 256
   experts
4. `write_main_profile` → `models/main/compact/profile.bin`
5. `qwen4_mtp_strata_rt.py` → `models/main/compact/mtp/rt` (dense.bin 69,106,688 B)
6. `qwen4_vision_strata_to_gguf.py` → `models/main/compact/vision/mmproj-...gguf`

## DeepSeek-V4.1-Flash-1214 — GSQ-RCO IQ1_S

Downloaded from `ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF`:

| File | Bytes |
|---|---:|
| `...-IQ1_S-00001-of-00005.gguf` | 5,779,749 |
| `...-IQ1_S-00002-of-00005.gguf` | 20,674,880,256 |
| `...-IQ1_S-00003-of-00005.gguf` | 19,119,145,088 |
| `...-IQ1_S-00004-of-00005.gguf` | 39,443,632,000 |
| `...-IQ1_S-00005-of-00005.gguf` | 24,596,993,728 |
| `...-Engram-IQ4_NL.gguf` | 110,595,290,720 |

Every shard matches the byte size pinned in
`terminal/strata_control/dsv41_family.py`.

### Engram is required

The engine stops at load with `Engram layer 1: engram.embed.weight is missing`
unless the Engram table is supplied (`--engram`). The table is read from host
memory, not VRAM, so it fits the 376 GiB of RAM here.

### Context metadata

Shard 1 declares `deepseek41.context_length = 1048576` with
`rope.scaling.type = yarn`, `factor = 16.0`, `original_context_length = 65536`,
`yarn_beta_fast = 32.0`, `yarn_beta_slow = 1.0`. No extra RoPE flags are passed.

### DSpark-3 drafter (MTP)

`dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf` (8,506,280,032 B, 7.92 GiB) from
the same HF repo. The model's own 40 blocks carry no `mtp.*` tensors, so the
drafter is a separate GGUF passed with `--dspark-gguf`; the engine loads its 3
`mtp.*` blocks as extra layers after the trunk. `--dspark auto` keeps it loaded
when the routed experts fit the cards and drops it otherwise.

### Vision tower

`mmproj-DeepSeek-V4.1-Flash-1214-Q8_0.gguf` (518,043,616 B, SHA256
`56150486a6f469ffc780d11fe75a2f6b506e632889c1b46176823ba7bcf3091d`) from the same
HF repo. 32 ViT blocks, 323 MiB, FP16 tensor cores on GPU 0. Lazy: it sits in
host memory between pictures and borrows 323 MiB of the GPU 0 expert tail during
the encode, returning it afterwards. `--vision-mode gpu` selects the GPU path;
`--vision-mode cpu` keeps it off the card entirely.
