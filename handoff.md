# Handoff — Strata on 3× Tesla V100 32 GB

> **Estado em 2026-12-30.** Serviço `strata-deepseek` rodando (pid 2865422) nas
> 3 GPUs, porta 8082, com DSpark-3 e visão ativos. Este arquivo é a fonte de
> verdade do estado atual; `README.md` tem a documentação consolidada e
> `reports/01`…`06` o detalhamento por etapa.

## What is installed

| Item | Value |
|---|---|
| Strata commit | `03bfd7fa6b43cb5cde8f060b01ffb526eda0d7b3` (tag `v0.2.47`) |
| Engine version | 0.1.99 |
| CUDA toolkit | 12.6 (`/usr/local/cuda-12.6`), built for `sm_70` only |
| Driver | 560.35.03 |
| GPU | 3 × Tesla V100-PCIE-32GB, compute capability 7.0 (sm_70) |
| Host compiler | GCC 13.4.0 (`module load gcc/13.4.0`) |
| Assembler | binutils 2.42, built locally at `tools/binutils` |
| Python | 3.11.15 in `.venv` |
| Port | 8082, bound to `127.0.0.1` |
| Licença | MIT (`LICENSE`) |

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
| DeepSeek-V4.1-Flash-1214 | GSQ-RCO IQ1_S (5 shards) + Engram IQ4_NL + DSpark-3 drafter + Vision mmproj | `models/DeepSeek-V4.1-Flash-1214-*.gguf`, `models/dspark-*.gguf`, `models/mmproj-*.gguf` | 96.71 GiB + 103 GiB + 7.92 GiB + 518 MB |

Arquivos do DeepSeek com tamanho e hash verificados:

| Arquivo | Bytes | Verificação |
|---|---:|---|
| `...-IQ1_S-00001..00005-of-00005.gguf` | 5.779.749 / 20.674.880.256 / 19.119.145.088 / 39.443.632.000 / 24.596.993.728 | confere com `dsv41_family.py` |
| `...-Engram-IQ4_NL.gguf` | 110.595.290.720 | confere |
| `dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf` | 8.506.280.032 | confere com `DSPARK_BYTES` |
| `mmproj-DeepSeek-V4.1-Flash-1214-Q8_0.gguf` | 518.043.616 | SHA256 `56150486…3091d` confere |

Qwen4's `.strata` tier was converted once for the main engine into
`models/main/compact/` (dense GGUF, Q4S v6 pack, expert profile, MTP runtime,
vision mmproj) by `scripts/prepare-qwen4.py`.

## Configuration

- `config/qwen4-compact.json` — Qwen4-35B-A3B Compact, `--kv int8`, `--kv-grow`,
  `--max-context 1048576`, MTP drafter (`--spec 2`), vision on (lazy GPU reader
  `strata-vision`, section `vision`), `gpu: [0]`.
- `config/deepseek-iq1s.json` — DeepSeek-V4.1-Flash-1214 IQ1_S, `--engram`,
  `--max-context 1048576`, DSpark-3 drafter (`--dspark-gguf ... --dspark auto`),
  vision tower (`--mmproj ... --vision-mode gpu`), `gpu: [0,1,2]` with
  `layer_split: "auto"`.
- `config/deepseek-iq1s.json.bak` — cópia do estado anterior (sem visão), para
  rollback rápido.

### Distribuição por GPU (DeepSeek, estado atual)

| GPU | Camadas | Pesos | Experts em VRAM | Livre |
|---|---|---:|---:|---:|
| CUDA0 | `[0, 42]` (40 trunk + 3 `mtp.*`) | 2,82 GB | 29,28 GB (3.978 de 4.992) | 568 MiB |
| CUDA1 | `[12, 25]` | 1,93 GB | 30,01 GB (4.784 de 5.376) | 578 MiB |
| CUDA2 | `[26, 39]` + head | 2,36 GB | 29,91 GB (4.471 de 5.376) | 578 MiB |

CPU lane: 2.511 experts (15,9 GB) em RAM, 70 threads. Engram IQ4_NL (103 GiB)
lido da RAM. Torre de visão: 32 blocos, 323 MiB, lazy (0 MiB em idle).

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

## Tuning: o que foi testado e descartado

| Candidato | Resultado | Evidência |
|---|---|---|
| `--threads on` (decode multi-GPU) | **Piorou**: 32K decode 26,8 vs 31,8 tok/s (−16%) | `logs/bench-deepseek-threads.json` |
| `STRATA_SM70_*`, `STRATA_PF_WMMA` | Não existem no engine `dsv41` (são do Qwen4) | grep no código |
| `--decode-graphs on` | Só com 1 GPU (`devs.size() == 1`) | `ds4_model.cu:15696` |
| `--pipeline-windows 2` | Opt-in só AMD/Intel; NVIDIA fica serial | `docs/MULTI_GPU.md` |
| `--experts 5` (faster mode) | Só ativa com VRAM ≤ 16 GiB; aqui são 96 GiB | `ds4_experts_rule.hpp:32` |
| `DS4_WARM_GB` | Só para experts lidos do arquivo; aqui estão em RAM | `ds4_model.cu:14846` |

**Conclusão**: o ganho de TPS veio do DSpark-3 (turno anterior), não de
parâmetros. O decode é limitado pela leitura de experts da RAM, não por flag.

## Visão: como foi habilitada e verificada

### Qwen4-35B-A3B Compact

O leitor `strata-vision` não existia compilado (só o mmproj). Foi compilado a
partir de `terminal/tools/vision` (repo `Strata`) para `sm_70` com CUDA:

```sh
cmake -G Ninja -S Strata/terminal/tools/vision -B build-vision \
  -DCMAKE_BUILD_TYPE=Release -DGGML_CCACHE=OFF -DSTRATA_VISION_CUDA=ON \
  -DSTRATA_PORTABLE=OFF -DCMAKE_C_COMPILER=/opt/share/gcc/13.4.0/bin/gcc \
  -DCMAKE_CXX_COMPILER=/opt/share/gcc/13.4.0/bin/g++ \
  -DCMAKE_CUDA_HOST_COMPILER=/opt/share/gcc/13.4.0/bin/g++ \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.6/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=70
cmake --build build-vision --target strata-vision -j 32
cp build-vision/bin/strata-vision build-q4lite/
```

Config (`config/qwen4-compact.json`): `--vision` nos `args`, seção `vision`
com `exe` = `build-q4lite/strata-vision`, `mmproj` =
`models/main/compact/vision/mmproj-Qwen4-35B-A3B-Vision.gguf`, `model` =
`Compact.gguf`, `gpu: true`, `max_tokens: 1024`, e `ui_vision_enabled: true`.
O servidor aplica elastic por padrão: o encoder inicia na primeira imagem e
para após 120 s sem imagem.

Evidências:

1. Log: `[strata] images: the image encoder started in 1.22 s, 1358 MiB of
   VRAM`; `ready: ... images on`
2. `/health` → `"images": true`
3. `/v1/models` → `input_modalities: ["text", "image"]`
4. Teste real: PNG `overview.png` → resposta descrevendo o gráfico
   ("Ordinary RoPE vs YaRN at long context", 1004 prompt tokens)
5. VRAM: 19,7 GiB em idle no servidor; 21,1 GiB durante/depois do encode
   (o cache de experts libera ~1,5 GiB para o encoder)

### DeepSeek-V4.1-Flash-1214

Config: `--mmproj .../mmproj-DeepSeek-V4.1-Flash-1214-Q8_0.gguf --vision-mode gpu`
(substituiu `--vision off`).

Evidências:

1. Log: `ds4: vision tower (32 blocks) on CUDA0 (FP16 TC): 323 MiB (in host
   memory between pictures), up to 9189 patches, 2.0 s`
2. `/health` → `"images": true`
3. `/v1/models` → `input_modalities: ['text', 'image']`
4. Teste real: PNG 64×64 vermelho → resposta **"Red"** (49 prompt tokens, 31
   gerados, 39,7 tok/s)
5. `/metrics` → `vision: ds4, vision_patch 14, vision_merge 3,
   vision_max_tokens 1024, vision_mib 322, vision_lazy 1`

Custo: lazy — 0 MiB em idle, 323 MiB durante o encode, emprestados do tail de
experts da GPU 0 e devolvidos depois.

## Benchmarks (arquivos de evidência)

| Arquivo | Config | 4K decode | 32K decode | 131K decode |
|---|---|---:|---:|---:|
| `logs/bench-deepseek-quick.json` | 1 GPU, `--dspark off` | 29,8 | 29,2 | 28,7 |
| `logs/bench-deepseek-3gpu-quick.json` | 3 GPUs, `--dspark off` | 27,9 | 27,6 | — |
| `logs/bench-deepseek-dspark.json` | 3 GPUs + DSpark | 34,1 | 31,8 | 32,0 |
| `logs/bench-deepseek-threads.json` | + `--threads on` (revertido) | 35,4 | 26,8 | — |
| `logs/bench-deepseek-vision.json` | 3 GPUs + DSpark + visão | 24,8 (frio) | 33,3 | 31,3 |
| `logs/bench-deepseek-vision-4k.json` | idem, 4K repetido | 34,7 (quente) | — | — |

## Open items

- A full 1,048,576-token prompt was not sent; the largest exercised was 898,799
  tokens on Qwen4 and 823,909 on DeepSeek.
- Não testado: `DS4_ENGRAM_CACHE_MB` e `DS4_ENGRAM_THREADS` (cache de linhas do
  Engram) — poderiam ajudar em prompts longos, sem medição ainda.
- Não testado: imagens grandes (>1024 tokens de visão) nem `--vision-mode cpu`.
- Não testado: comportamento do `--dspark auto` sob pressão de VRAM em contexto
  >800K (o engine pode descartar o drafter e o decode volta a ~28 tok/s).
- `/metrics` reporta `drafting: off` para o DeepSeek por limitação do
  `dsv41_kind.py` (sem hook `drafting_info`); os contadores
  `drafts_offered`/`drafts_accepted` são a prova real.
- No API key is configured; the server is loopback-only.
- Cache de conversa persiste entre reinícios: `rm -rf conversation-spill/*`
  antes de medir prompt.

## Próximo passo recomendado

1. Medir `DS4_ENGRAM_CACHE_MB` (ex.: 2048) e `DS4_ENGRAM_THREADS` em prompt de
   32K–131K para ver se o cache de linhas do Engram reduz o custo de leitura.
2. Testar `--dspark-conf` (default 0.5) e `--dspark-block` para ver se uma
   janela de rascunho menor aumenta a taxa de aceitação (hoje 44–60%).
3. Se o objetivo for prompt longo, considerar `--prefill-chunk 8192` explícito
   (o engine já escolhe 4096 com experts em RAM).
