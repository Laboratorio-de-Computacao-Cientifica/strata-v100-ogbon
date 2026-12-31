# Strata em 3× Tesla V100 32 GB — Qwen4-35B-A3B e DeepSeek-V4.1-Flash-1214

Serviço de inferência local em **três** NVIDIA Tesla V100-PCIE-32GB (Volta,
sm_70), API compatível com OpenAI na **porta 8082**, contexto de
**1.048.576 tokens** configurado.

Este documento consolida o inventário, a construção, a instalação dos modelos,
a configuração, os benchmarks e os limites conhecidos. Os relatórios originais
ficam em `reports/01-inventory.md` … `reports/06-final-report.md`.

> **Projeto original.** Este deployment usa o **Strata**, projeto de código
> aberto de [niko1221](https://github.com/niko1221/strata) —
> <https://github.com/niko1221/strata>. Todo o crédito pelo engine, pelo
> servidor e pelo formato `.strata` é do autor original; aqui apenas
> compilamos os engines para `sm_70` e montamos a configuração de execução.

---

## AGRADECIMENTOS ESPECIAIS

Centro de Supercomputação para Inovação Industrial do SENAI CIMATEC por possibilitar a realização do experimento e fornecer infraestrutura de computação de alto desempenho para treinamento e execução do modelo de linguagem.

---

## 1. Visão geral

```mermaid
flowchart LR
    C["Cliente HTTP<br/>curl / SDK OpenAI"] -->|"POST /v1/chat/completions<br/>127.0.0.1:8082"| S["strata.py serve<br/>(Python, porta 8082)"]
    S -->|"spawn + CUDA_VISIBLE_DEVICES"| E1["build-q4lite/strata<br/>Qwen4-35B-A3B"]
    S -->|"spawn + CUDA_VISIBLE_DEVICES"| E2["build-dsv41/strata-dsv41<br/>DeepSeek-V4.1-Flash-1214"]
    E1 --> G0["GPU 0<br/>V100 32 GB"]
    E2 --> G0
    E2 --> G1["GPU 1<br/>V100 32 GB"]
    E2 --> G2["GPU 2<br/>V100 32 GB"]
    E2 --> RAM["RAM 376 GiB<br/>experts frios + Engram 103 GiB"]
    E1 --> RAM
```

O servidor Python (`terminal/strata.py serve`) lê um JSON de configuração,
monta a linha de comando do engine, define `CUDA_VISIBLE_DEVICES` a partir do
campo `"gpu"` e sobe o processo do engine. O engine é um binário C++/CUDA
compilado neste host.

### Fluxo de uma requisição

```mermaid
sequenceDiagram
    participant C as Cliente
    participant S as strata.py (porta 8082)
    participant E as Engine (strata-dsv41)
    participant G as GPUs 0,1,2
    participant R as RAM (376 GiB)

    C->>S: POST /v1/chat/completions
    S->>E: prompt + parâmetros de amostragem
    E->>G: prefill em chunks de 4096 tokens
    G->>R: experts frios e Engram lidos sob demanda
    R-->>G: pesos
    G-->>E: logits
    loop Decode (1 token por rodada)
        E->>G: rascunho DSpark (até 5 tokens)
        G->>R: experts do drafter + trunk
        G-->>E: tokens verificados
    end
    E-->>S: tokens + timings
    S-->>C: resposta JSON (usage + timings)
```

---

## 2. Hardware e software

| Item | Valor |
|---|---|
| GPU | 3 × Tesla V100-PCIE-32GB, compute capability 7.0 (sm_70, Volta), 32.768 MiB cada |
| Driver | 560.35.03 |
| CUDA toolkit | 12.6 (`/usr/local/cuda-12.6`, nvcc 12.6.77) — CUDA 13 removeu Volta |
| Compilador host | GCC 13.4.0 (`module load gcc/13.4.0`) |
| Assembler | binutils 2.42 compilado localmente (o sistema 2.30 não monta AVX-VNNI) |
| CMake / Ninja | 3.31.6 / 1.13.2 (em `.venv`) |
| Python | 3.11.15 (`module load python/3.11.15`) em `.venv` |
| CPU / RAM | 72 threads lógicas, 2 nós NUMA, 376 GiB RAM, sem swap |
| SO | Red Hat Enterprise Linux 8.8, kernel 4.18.0-477.27.1.el8_8 |
| Armazenamento | `/home/cimatec` em NFS (120 TB, 44 TB livres) |
| Strata | commit `03bfd7fa6b43cb5cde8f060b01ffb526eda0d7b3`, tag `v0.2.47` — <https://github.com/niko1221/strata> |

### Topologia PCIe

```mermaid
flowchart TB
    subgraph N0["Nó NUMA 0"]
        G0["GPU 0<br/>V100 32 GB"]
        G1["GPU 1<br/>V100 32 GB"]
    end
    subgraph N1["Nó NUMA 1"]
        G2["GPU 2<br/>V100 32 GB"]
    end
    G0 ---|"SYS (PCIe Gen3 x16)"| G1
    G0 ---|"SYS (PCIe Gen3 x16)"| G2
    G1 ---|"NODE (PCIe Gen3 x16)"| G2
```

Não há NVLink: toda troca entre GPUs passa pelo PCIe Gen3 x16. É por isso que
o *layer split* (cada GPU com suas camadas) rende mais que tensor parallelism
no prompt curto — o hand-off é uma vez por camada, não a cada operação.

---

## 3. Por que os engines são compilados do código-fonte

O feed de releases entrega engines CUDA 12 compilados com CUDA 12.9, cujo
`min_driver` é 575.51. Este host roda driver 560.35.03, então os pacotes
pré-compilados são recusados. Ambos os engines foram compilados aqui com CUDA
12.6 para `sm_70` apenas.

```mermaid
flowchart LR
    A["Feed: engines CUDA 12.9<br/>min_driver 575.51"] -->|"recusado"| X["Driver 560.35.03"]
    B["Código-fonte Strata<br/>commit 03bfd7fa6"] --> C["CMake + Ninja<br/>CUDA 12.6, sm_70"]
    C --> D["build-q4lite/strata<br/>133 MB"]
    C --> E["build-dsv41/strata-dsv41<br/>43 MB"]
    D --> F["Executa neste host"]
    E --> F
```

### Engines

| Engine | Fonte | Diretório de build | Alvo |
|---|---|---|---|
| `strata` (Qwen4, geometria `q4_lite`) | `engine/` | `build-q4lite/` | `strata` |
| `strata-dsv41` (DeepSeek-V4.1) | `engine/src/dsv41/` | `build-dsv41/` | `strata-dsv41` |

### Ambiente de build

```sh
module load gcc/13.4.0
export PATH=/home/cimatec/william.vianna/strata-deepseek-v100/tools/binutils/bin:$PATH
export PATH=/home/cimatec/william.vianna/strata-deepseek-v100/.venv/bin:$PATH
export CUDA_HOME=/usr/local/cuda-12.6
export PATH=$CUDA_HOME/bin:$PATH
```

### Comandos de build

```sh
# Qwen4 (geometria q4_lite)
cmake -G Ninja -S engine -B build-q4lite -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_EXPERIMENTAL_SM60=ON -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DSTRATA_GEOMETRY=q4_lite -DCMAKE_CUDA_COMPILER=$CUDA_HOME/bin/nvcc
cmake --build build-q4lite --target strata -j 32

# DeepSeek-V4.1
cmake -G Ninja -S engine/src/dsv41 -B build-dsv41 -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF \
  -DCMAKE_CUDA_ARCHITECTURES=70 -DCMAKE_CUDA_COMPILER=$CUDA_HOME/bin/nvcc
cmake --build build-dsv41 --target strata-dsv41 -j 32
```

`STRATA_EXPERIMENTAL_SM60=ON` é o que habilita `sm_70`; sem ele o CMake recusa
a arquitetura. Os engines linkam a `libstdc++` do GCC 13, então as configs de
execução carregam `"lib_dirs": ["/opt/share/gcc/13.4.0/lib64"]`.

### Problemas encontrados e solução

| # | Problema | Solução |
|---|---|---|
| 1 | CMake 3.20.2 abaixo do mínimo 3.24 | Instalados CMake 3.31.6 e Ninja 1.13.2 em `.venv` |
| 2 | `nvcc` fora do `PATH` | `-DCMAKE_CUDA_COMPILER` + `bin` do toolkit no `PATH` |
| 3 | `strata-dsv41` falhou ao montar `{vex} vpdpbusd` | GCC 13 emite AVX-VNNI para `ds4_gguf_cpu.cpp`; binutils 2.42 compilado em `tools/binutils` |
| 4 | `GLIBCXX_3.4.32 not found` em runtime | `"lib_dirs": ["/opt/share/gcc/13.4.0/lib64"]` nas configs |

---

## 4. Modelos

### Qwen4-35B-A3B — tier Compact (`.strata` v3)

Baixado de `strata-engine/Qwen4-35B-A3B-Strata`:

| Arquivo | Bytes |
|---|---:|
| `Qwen4-35B-A3B-Compact.strata` | 15.262.613.504 |
| `Qwen4-35B-A3B-PLE-Q4.gguf` | 11.520.226.288 |
| `Qwen4-35B-A3B-MTP.strata` | 375.226.368 |
| `Qwen4-35B-A3B-Vision.strata` | 893.190.144 |
| `tokenizer/*` | 4 arquivos |

Compact é o único tier que cabe 1M de contexto em 32 GB: o modelo de
dimensionamento do catálogo dá 27,3 GiB para Compact a 1M com KV int8, contra
36,3 GiB para Balanced.

O tier `.strata` não é lido diretamente pelo engine principal; é convertido uma
vez com a mesma cadeia que o `setup.py` usa (`scripts/prepare-qwen4.py`):

```mermaid
flowchart LR
    A["Compact.strata"] --> B["qwen4_strata_to_gguf.py<br/>Q4S_ROT=0"]
    B --> C["Compact.gguf<br/>1.021 tensores, 3,59 GB"]
    C --> D["iq_pack.py --compat-bf16"]
    D --> E["pack/<br/>901 tensores, arena 1,70 GiB"]
    E --> F["qwen4_strata_pack_fix.py --q4s<br/>native_experts.txt v6<br/>40 camadas × 256 experts"]
    F --> G["profile.bin<br/>ranking de experts quentes"]
    H["MTP.strata"] --> I["qwen4_mtp_strata_rt.py<br/>mtp/rt (dense.bin 69 MB)"]
    J["Vision.strata"] --> K["qwen4_vision_strata_to_gguf.py<br/>vision/mmproj"]
```

Saída em `models/main/compact/`.

### DeepSeek-V4.1-Flash-1214 — GSQ-RCO IQ1_S

Baixado de `ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF`:

| Arquivo | Bytes |
|---|---:|
| `...-IQ1_S-00001-of-00005.gguf` | 5.779.749 |
| `...-IQ1_S-00002-of-00005.gguf` | 20.674.880.256 |
| `...-IQ1_S-00003-of-00005.gguf` | 19.119.145.088 |
| `...-IQ1_S-00004-of-00005.gguf` | 39.443.632.000 |
| `...-IQ1_S-00005-of-00005.gguf` | 24.596.993.728 |
| `...-Engram-IQ4_NL.gguf` | 110.595.290.720 |
| `dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf` | 8.506.280.032 |
| `mmproj-DeepSeek-V4.1-Flash-1214-Q8_0.gguf` | 518.043.616 |

Todos os shards batem com o tamanho em bytes fixado em
`terminal/strata_control/dsv41_family.py`.

**Engram é obrigatório.** O engine para no carregamento com
`Engram layer 1: engram.embed.weight is missing` sem `--engram`. A tabela é
lida da RAM, não da VRAM, então cabe nos 376 GiB do host.

**Metadados de contexto.** O shard 1 declara `deepseek41.context_length =
1048576` com `rope.scaling.type = yarn`, `factor = 16.0`,
`original_context_length = 65536`, `yarn_beta_fast = 32.0`,
`yarn_beta_slow = 1.0`. Nenhuma flag extra de RoPE é passada.

**DSpark-3 (o "MTP" do DeepSeek).** Os 40 blocos do modelo não carregam
tensores `mtp.*`; o drafter é um GGUF separado passado com `--dspark-gguf`. O
engine carrega seus 3 blocos `mtp.*` como camadas extras depois do trunk.
`--dspark auto` mantém o drafter carregado quando os experts roteados cabem nas
GPUs e o descarta caso contrário.

**Visão.** `mmproj-DeepSeek-V4.1-Flash-1214-Q8_0.gguf` (518.043.616 B, SHA256
`56150486…3091d`) é a torre ViT de 32 blocos. Com `--vision-mode gpu` ela roda
na GPU 0 em FP16 tensor cores e fica em memória host entre imagens (lazy):
0 MiB de VRAM em idle, 323 MiB quando uma imagem é processada. O engine
empresta VRAM do tail de experts durante o encode e devolve depois.

```mermaid
flowchart LR
    IMG["Imagem (PNG/JPEG)"] --> API["POST /v1/chat/completions<br/>content: image_url"]
    API --> VIT["Torre ViT 32 blocos<br/>323 MiB, GPU 0"]
    VIT --> TOK["vision_patch 14<br/>vision_merge 3<br/>até 1024 tokens"]
    TOK --> TRUNK["Trunk DeepSeek<br/>40 camadas + Engram"]
    TRUNK --> OUT["Resposta em texto"]
```

---

## 5. Onde cada coisa fica na memória

```mermaid
flowchart TB
    subgraph VRAM["VRAM — 3 × 32 GB"]
        subgraph Q["Qwen4 (GPU 0)"]
            Q1["Tier Compact 15,3 GB"]
            Q2["PLE Q4 11,5 GB"]
            Q3["MTP runtime"]
            Q4["KV cache int8<br/>cresce com o contexto"]
        end
        subgraph D["DeepSeek (GPUs 0,1,2)"]
            D1["GPU 0: camadas 0-12<br/>+ 3 blocos mtp.*"]
            D2["GPU 1: camadas 13-25"]
            D3["GPU 2: camadas 26-39 + head"]
            D4["Experts quentes<br/>~14.137 de 15.360"]
        end
    end
    subgraph RAM["RAM — 376 GiB"]
        R1["Engram IQ4_NL 103 GiB"]
        R2["Experts frios ~91 GiB"]
        R3["CPU lane: 2.511 experts<br/>15,9 GB, 70 threads"]
    end
    D1 --> R1
    D1 --> R2
    D2 --> R2
    D3 --> R2
    R2 --> R3
```

### Distribuição por GPU (DeepSeek, com DSpark)

Do log `logs/deepseek-engine.log`:

| GPU | Camadas | Pesos | Experts em VRAM | Caches | Livre |
|---|---|---:|---:|---:|---:|
| CUDA0 | `[0, 42]` (40 do trunk + 3 `mtp.*`) | 2,82 GB | 29,28 GB (3.978 de 4.992) | 0,39 GB | 572 MiB |
| CUDA1 | `[12, 25]` | 1,93 GB | 30,01 GB (4.784 de 5.376) | 0,73 GB | 580 MiB |
| CUDA2 | `[26, 39]` + head | 2,36 GB | 29,91 GB (4.471 de 5.376) | 0,39 GB | 578 MiB |

Sem o drafter o split é 0-12 / 13-26 / 27-39 e sobram ~700 MiB por card.

### CPU lane

2.511 experts roteados (15,9 GB) rodam na CPU com 70 threads, medidos em
`cores 0,40 ms / half 0,55 ms / smt 0,35 ms` por chamada de 4 experts × 2
tokens. O `--mmap-experts auto` copia esses experts para a RAM no carregamento
(7,8 s) em vez de ler sob demanda.

---

## 6. Serviço

```sh
./start.sh qwen4      # Qwen4-35B-A3B Compact na porta 8082
./start.sh deepseek   # DeepSeek-V4.1-Flash-1214 IQ1_S na porta 8082
./stop.sh             # para o que estiver rodando
./status.sh           # pid, porta, GPU, VRAM, RAM
./test-api.sh         # /health, /v1/models, uma completion
```

`start.sh` lê a lista `"gpu"` da config (DeepSeek: `[0,1,2]`, Qwen4: `[0]`),
valida cada card com `nvidia-smi`, espera o `/health` e grava
`logs/server-<model>.log`. `STRATA_GPU=0` força um único card.

### Endpoints

| Método | Rota | Descrição |
|---|---|---|
| GET | `/health` | status, modelo, contexto máximo |
| GET | `/v1/models` | lista de modelos (formato OpenAI) |
| POST | `/v1/chat/completions` | completion (formato OpenAI) |
| GET | `/metrics` | contadores do engine, incluindo `drafts_offered` / `drafts_accepted` |

O servidor escuta apenas em `127.0.0.1`. Para expor na rede:
`STRATA_HOST=0.0.0.0 ./start.sh deepseek`.

### Ciclo de vida do serviço

```mermaid
stateDiagram-v2
    [*] --> Parado
    Parado --> Preflight: ./start.sh deepseek
    Preflight --> Erro: GPU ausente ou config inválida
    Preflight --> Carregando: nvidia-smi OK
    Carregando --> Pronto: /health responde
    Carregando --> Erro: falha no load
    Pronto --> Pronto: requisições
    Pronto --> Parado: ./stop.sh
    Erro --> Parado: ./stop.sh
```

---

## 7. Configuração

### Serviço

| Ajuste | Valor |
|---|---|
| Host | `127.0.0.1` |
| Porta | 8082 |
| GPU | lista `"gpu"` da config (`CUDA_DEVICE_ORDER=PCI_BUS_ID`) |
| API key | nenhuma (loopback) |
| Requisições paralelas | 1 |

### Qwen4-35B-A3B Compact — `config/qwen4-compact.json`

| Flag | Valor | Por quê |
|---|---|---|
| `--pack` | `models/main/compact/pack` | pack Q4S v6 da conversão |
| `--native`, `--native-dense-gguf` | `models/main/compact/Compact.gguf` | trunk denso |
| `--ple-gguf` | `models/Qwen4-35B-A3B-PLE-Q4.gguf` | tabela PLE n-gram |
| `--expert-profile` | `models/main/compact/profile.bin` | ranking de experts quentes |
| `--ple-io direct` | | leitura sem buffer, tabela nunca entra na RAM |
| `--expert-cache auto` | | engine dimensiona o cache de experts na VRAM |
| `--kv-grow` | | KV ocupa VRAM só pelas células alcançadas |
| `--kv int8` | | metade da memória do KV fp16, leitura de prompt mais rápida |
| `--prefill auto` | | engine escolhe o chunk (o `4096` da config é substituído) |
| `--max-context 1048576` | | 1M tokens |
| `--mtp .../mtp/rt --spec 2` | | drafter MTP, janela de verificação de 2 tokens |
| `--vision` | | liga o leitor de imagens (seção `vision`) |
| seção `vision` | `strata-vision`, `mmproj-...-Vision.gguf`, `gpu: true` | leitor lazy na GPU 0: 0 MiB em idle, ~1,4 GiB ao ler uma imagem, volta a 0 após 120 s sem imagem |

O servidor adiciona `--conversation-cache-mib 70144` e um diretório de spill a
partir dos 376 GiB de RAM.

### DeepSeek-V4.1-Flash-1214 IQ1_S — `config/deepseek-iq1s.json`

| Flag | Valor | Por quê |
|---|---|---|
| `--model` | `...-IQ1_S-00001-of-00005.gguf` | shard 1; o engine descobre o resto |
| `--engram` | `...-Engram-IQ4_NL.gguf` | obrigatório pelo engine |
| `--max-context 1048576` | | `context_length` do próprio modelo |
| `--eos 1` | | id de EOS do modelo |
| `--dspark-gguf .../dspark-...-MXFP4.gguf` | | drafter DSpark-3 (7,92 GiB) |
| `--dspark auto` | | carrega o drafter, descarta se os experts não couberem |
| `--mmproj .../mmproj-...-Q8_0.gguf` | | torre de visão (518 MB, 323 MiB em VRAM) |
| `--vision-mode gpu` | | ViT na GPU 0, em memória host entre imagens |
| `"gpu": [0,1,2]` | | layer split nas 3 GPUs |
| `"layer_split": "auto"` | | engine escolhe os cortes |

Sem flags de RoPE: o GGUF já declara `rope.scaling.type = yarn`,
`factor = 16.0`, `original_context_length = 65536`.

---

## 8. Desempenho medido

Todas as medições neste host: Tesla V100-PCIE-32GB, driver 560.35.03, engines
compilados aqui com CUDA 12.6 para `sm_70`.

### Qwen4-35B-A3B Compact — 1 GPU (GPU 0)

Configuração: `--kv int8`, `--kv-grow`, `--prefill auto`, drafter MTP
(`--spec 2`), visão lazy (desligada em idle), `--max-context 1048576`.

| Tokens de prompt | Prompt tok/s | Decode tok/s | Prompt ms | Decode ms | VRAM pico | Wall |
|---:|---:|---:|---:|---:|---:|---:|
| 3.527 | 3.091 | 107,5 | 1.141 | 595 | 19,8 GB | 1,8 s |
| 28.103 | 3.485 | 108,9 | 8.064 | 588 | 20,0 GB | 8,7 s |
| 112.367 | 3.289 | 96,3 | 29.180 | 665 | 20,9 GB | 30,0 s |
| 224.711 | 2.725 | 88,4 | 46.396 | 362 | 22,2 GB | 47,0 s |
| 449.399 | 2.337 | 97,2 | 101.174 | 329 | 24,7 GB | 101,9 s |
| 898.799 | 1.754 | 110,5 | 260.164 | 290 | 29,7 GB | 261,2 s |

O drafter MTP ficou ativo em todas as linhas (`"drafter": "mtp"`). O decode
fica entre 88 e 111 tok/s em toda a faixa; o prompt cai de 3,5K para 1,75K
tok/s conforme o contexto cresce, como esperado para atenção sobre um KV cache
maior.

A requisição de 1M de contexto (898.799 tokens de prompt, 32 gerados) terminou
sem erro e atingiu 29,7 GB dos 32 GB do card.

```mermaid
xychart-beta
    title "Qwen4 — decode tok/s por contexto (1 GPU)"
    x-axis ["3,5K", "28K", "112K", "225K", "449K", "899K"]
    y-axis "tok/s" 0 --> 120
    bar [107.5, 108.9, 96.3, 88.4, 97.2, 110.5]
```

```mermaid
xychart-beta
    title "Qwen4 — prompt tok/s por contexto (1 GPU)"
    x-axis ["3,5K", "28K", "112K", "225K", "449K", "899K"]
    y-axis "tok/s" 0 --> 4000
    bar [3091, 3485, 3289, 2725, 2337, 1754]
```

> **Nota de nó compartilhado.** Estes números foram medidos com o nó ocioso.
> Um re-teste posterior, com processos Python de outro usuário a ~2.500% de CPU
> no mesmo host (load average 5–19), deu 45–56 tok/s de decode para o mesmo
> modelo e config. O engine fixa seus workers de CPU em cores específicos, então
> contenção de CPU em nó compartilhado custa decode diretamente. Re-meça em nó
> ocioso antes de comparar.

### Qwen4 — 1 GPU vs 3 GPUs

| Contexto | Prompt 1 GPU | Prompt 3 GPUs | Decode 1 GPU | Decode 3 GPUs |
|---:|---:|---:|---:|---:|
| 4.096 | 3.112,7 | 2.497,3 | 53,2 | 47,2 |
| 32.768 | 3.508,0 | 4.625,7 | 41,5 | 67,5 |
| 131.072 | 3.294,3 | 5.961,0 | 48,4 | 52,7 |

```mermaid
xychart-beta
    title "Qwen4 — prompt tok/s com 3 GPUs"
    x-axis ["4K", "32K", "131K"]
    y-axis "tok/s" 0 --> 6500
    bar [2497.3, 4625.7, 5961.0]
```

```mermaid
xychart-beta
    title "Qwen4 — prompt tok/s com 1 GPU"
    x-axis ["4K", "32K", "131K"]
    y-axis "tok/s" 0 --> 6500
    bar [3112.7, 3508.0, 3294.3]
```

Com 3 GPUs o Qwen4 perde no prompt curto (2.497 vs 3.112 a 4K) por causa do
custo de hand-off via PCIe, mas ganha a partir de 32K (4.625 vs 3.508) e chega
a 5.961 tok/s a 131K. O decode também melhora em contexto longo. A config do
Qwen4 ficou em `"gpu": [0]` porque o uso típico é prompt curto.

### DeepSeek-V4.1-Flash-1214 IQ1_S — 3 GPUs + DSpark

Configuração: `--engram` (IQ4_NL, 103 GiB, lido da RAM), `--max-context
1048576`, drafter DSpark-3 (`--dspark-gguf ... --dspark auto`), torre de visão
(`--mmproj ... --vision-mode gpu`), 3 GPUs (layer split 0-12 / 13-25 / 26-39,
os 3 blocos `mtp.*` na GPU 0).

| Tokens de prompt | Prompt tok/s | Decode tok/s |
|---:|---:|---:|
| 3.243 | 578,8 | 34,1 |
| 25.771 | 1.153,7 | 31,8 |
| 103.013 | 1.370,5 | 32,0 |

Aceitação do drafter na execução: 253 de 420 rascunhos aceitos (60,2%). Por
posição: 1ª 75%, 2ª 83%, 3ª 83%, 4ª 94%, 5ª 67%. VRAM em 32,0 GB de 32 GB nos
três cards.

```mermaid
xychart-beta
    title "DeepSeek — decode tok/s com DSpark (3 GPUs)"
    x-axis ["4K", "32K", "131K"]
    y-axis "tok/s" 0 --> 40
    bar [34.1, 31.8, 32.0]
```

```mermaid
xychart-beta
    title "DeepSeek — decode tok/s baseline (1 GPU, sem drafter)"
    x-axis ["4K", "32K", "131K"]
    y-axis "tok/s" 0 --> 40
    bar [27.9, 27.6, 28.7]
```

### DeepSeek — baseline (1 GPU, `--dspark off`)

| Tokens de prompt | Prompt tok/s | Decode tok/s | Prompt ms | Decode ms | VRAM pico | Wall |
|---:|---:|---:|---:|---:|---:|---:|
| 46 | 58,6 | 27,4 | 785 | 4.674 | 31,0 GB | 6,2 s |
| 3.243 | 335,2 | 29,8 | 9.675 | 1.073 | 31,2 GB | 10,8 s |
| 25.771 | 911,7 | 29,2 | 28.267 | 1.097 | 31,2 GB | 29,4 s |
| 103.013 | 1.155,3 | 28,7 | 89.163 | 1.115 | 31,2 GB | 90,4 s |
| 205.995 | 1.112,4 | 28,9 | 185.182 | 1.109 | 31,2 GB | 186,6 s |
| 411.959 | 975,9 | 26,8 | 422.139 | 1.194 | 31,2 GB | 423,9 s |
| 823.909 | 765,1 | 24,8 | 1.076.934 | 1.291 | 31,2 GB | 1.079,4 s |

O decode é plano em ~29 tok/s de 3K a 206K tokens de prompt: os experts
roteados que não cabem no card são lidos da RAM, e a tabela Engram também, então
o custo não cresce com o contexto. A VRAM fica em 31,2 GB de 32 GB — o trunk
denso mais o pool de experts quentes.

O prompt sobe de 335 tok/s a 3K para ~1.150 tok/s a 100K+ porque a primeira
requisição paga o aquecimento do cache de experts; a taxa de regime é o valor
mais alto.

### DeepSeek — 3 GPUs sem drafter

| Contexto | Prompt tok/s | Decode tok/s | VRAM |
|---:|---:|---:|---:|
| 4.096 | 591,7 | 27,9 | 31.952 MiB |
| 32.768 | 1.182,6 | 27,6 | 31.952 MiB |

Comparado ao single-GPU: prompt 335,2 → 591,7 a 4K (+77%) e 911,7 → 1.182,6 a
32K (+30%); decode praticamente igual (29,8 → 27,9). O ganho do layer split no
DeepSeek está no prompt, não no decode — o decode é limitado pela leitura de
experts da RAM, não pela GPU.

### Comparação entre os modelos

| | Qwen4-35B-A3B Compact | DeepSeek-V4.1-Flash-1214 IQ1_S |
|---|---:|---:|
| Decode tok/s | 88–111 | 32–34 |
| Prompt tok/s (regime) | 1.754–3.485 | 1.154–1.371 |
| Drafter | MTP (ligado) | DSpark-3 (ligado, 60% de aceitação) |
| VRAM pico | 29,7 GB a ~900K | 32,0 GB por card |
| Pesos em VRAM | 15,3 GB tier + 11,5 GB PLE | 5,8 GiB trunk + experts quentes + 7,9 GiB drafter |
| Pesos em RAM | — | ~91 GiB experts + 103 GiB Engram |
| GPUs usadas | 1 (GPU 0) | 3 (layer split) |

O Qwen4 é ~3× mais rápido no decode: seu tier Compact e a tabela PLE cabem na
VRAM e o drafter MTP está ativo. O decode do DeepSeek é plano em ~32 tok/s
porque os experts que não cabem nos cards e a tabela Engram de 103 GiB são
lidos da RAM; o custo não cresce com o contexto. O drafter DSpark-3 adiciona
~15–22% de decode a 4K–32K tokens de prompt sobre o baseline `--dspark off`
(27,9 → 34,1 tok/s a 4K).

---

## 9. Estrutura de diretórios

```text
strata-deepseek-v100/
├── start.sh                 # sobe a API na porta 8082 (qwen4 | deepseek)
├── stop.sh                  # para o servidor e engines órfãos
├── status.sh                # pid, porta, GPU, VRAM, RAM
├── test-api.sh              # /health, /v1/models, uma completion
├── config/
│   ├── qwen4-compact.json   # Qwen4-35B-A3B Compact
│   └── deepseek-iq1s.json   # DeepSeek-V4.1-Flash-1214 IQ1_S + DSpark
├── build-q4lite/strata      # engine Qwen4 (compilado aqui)
├── build-dsv41/strata-dsv41 # engine DeepSeek (compilado aqui)
├── models/                  # GGUFs, .strata, tokenizer, pack convertido
├── scripts/
│   ├── benchmark.py         # benchmark progressivo de contexto
│   ├── download-models.sh   # re-download dos arquivos fixados
│   └── prepare-qwen4.py     # conversão do tier .strata
├── logs/                    # logs de engine, servidor e benchmarks (JSON)
├── reports/                 # 01-inventory … 06-final-report
├── conversation-spill/      # cache de conversa (limpar antes de medir)
├── tools/binutils/          # binutils 2.42 local
└── .venv/                   # Python 3.11.15, CMake 3.31.6, Ninja 1.13.2
```

---

## 10. Limites e riscos conhecidos

- **Só `sm_70`** está nos binários; eles não rodam em card mais novo sem
  recompilar.
- **1M de contexto** está configurado e exercitado até ~900K tokens de prompt no
  Qwen4 e ~824K no DeepSeek; um prompt de 1.048.576 tokens completo não foi
  enviado.
- **VRAM no limite**: o DeepSeek ocupa 32,0 GB de 32 GB em cada card. Qualquer
  outro processo nas GPUs empurra experts para a RAM e derruba o decode.
- **Visão é lazy**: a torre ViT fica em memória host entre imagens (0 MiB em
  idle). Durante o encode de uma imagem ela empresta 323 MiB do tail de experts
  da GPU 0 e devolve depois; o primeiro encode paga o custo de trazer a torre
  para a VRAM.
- **DSpark `auto`**: o engine descarta o drafter se os experts roteados não
  couberem nas GPUs. Com 3 GPUs eles cabem, então o drafter fica carregado; em
  1 GPU o `auto` evita o pior caso.
- **`/metrics` reporta `drafting: off`** para o DeepSeek por limitação do
  `dsv41_kind.py` (não há hook `drafting_info`); os contadores
  `drafts_offered` / `drafts_accepted` confirmam que o drafter está ativo.
- **Cache de conversa persiste entre reinícios**: rode
  `rm -rf conversation-spill/*` antes de medir prompt.
- **Sem API key**; o servidor escuta só em loopback.
- **Nó compartilhado**: contenção de CPU de outros usuários derruba o decode
  (ver nota na seção 8).

---

## 11. Licença

MIT License — Copyright 2026 William. Detalhes em `LICENSE`.
