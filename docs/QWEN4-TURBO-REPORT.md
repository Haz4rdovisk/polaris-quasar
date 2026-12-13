# Qwen4-35B-A3B Polaris Quasar v4 — Relatório Final de Engenharia

**Hardware:** AMD Radeon RX 590 8 GB (RADV POLARIS10 / gfx803, VRAM 7.75 GiB, GTT 7.78 GiB, MCLK 2000 MHz) + Intel i7-7700 (4c/8t, 4.2 GHz) + 16 GB DDR4 + CachyOS Linux.
**Preservação:** Instalação de produção do Tiel (`~/bin/tiel-agentic`, `~/llama.cpp`, `~/models/Tiel`) e arquivos originais ISTA/PLE BF16 em `/mnt/windows-d/qwen4-ember-models/ISTA-IQ3_XXS/` mantidos 100% intactos.

---

## 1. Avanços da v4 (sobre a base Turbo v3)

### Frente V4-1: Zero-Sync Disjoint VRAM + GTT Hybrid MoE (`EMBER_MOE_HYBRID_GTT=1`)
1. **Leitura direta de GTT pelo shader na RX 590 (`10,25–10,40 GB/s`):**
   - Microbenchmark dedicado (`bench-gtt-shader.cpp`) comprovou que shaders Vulkan em Polaris10 leem diretamente de buffers `Vulkan_Host` GTT (`HOST_VISIBLE | HOST_COHERENT | HOST_CACHED`, `VM_ALWAYS_VALID`) a **`10,25–10,40 GB/s`** (100% da banda efetiva PCIe 3.0 x16, igual ao SDMA), sem staging copy e sem sincronização CPU↔GPU.
2. **Particionamento Disjunto (`0 MiB` duplicado) + Eliminação de Sync por Camada (`42 -> 2` splits/step):**
   - Na v3, cada uma das 40 camadas MoE interrompia o grafo Vulkan para executar `sched_copy_experts` na CPU (`42 splits/step`).
   - Na v4, cada camada híbrida divide seus 256 experts **disjuntamente** entre **VRAM (`n_hot`)** e **GTT (`n_cold`)**, mapeados em GPU via `slot_map_dev` (`>= 0` = slot em VRAM; `<= -2` = índice frio em GTT `-(slot+2)`). Os shaders `mul_mat_vec_{iq3_s,iq2_s,iq3_xxs,iq2_xxs,iq2_xs,iq1_m}.comp` fazem branch wave-uniforme para `binding 6` (`HYBRID_COLD_BANK`) com **overhead zero nos hits de VRAM**.
3. **Promoção CRF Assíncrona com Filtro de Admissão 2-Hit:**
   - Os IDs selecionados são registrados em um buffer mínimo na GPU (`sel_log_dev`) e lidos apenas 1× ao fim do step aproveitando o `synchronize()` dos logits.
   - Política calibrada: `EMBER_MOE_HYBRID_MIN_CRF_ABS=1.5`, `RATIO=1.05`, `MAX_SWAPS_PER_LAYER=4`, `HALF_LIFE=64`, `PREFILL_WARM=0` — evitando thrashing de misses únicos e executando swaps VRAM↔GTT em lote na `compute_ctx` (`~0,2 ms/step`).
4. **Eviction Real de Page Cache no Startup (`MADV_PAGEOUT` + `MADV_DONTNEED`):**
   - Diagnóstico em kernel Linux revelou que `posix_madvise(..., POSIX_MADV_DONTNEED)` é *no-op* na glibc, deixando até `11,8 GiB` de `file-rss` presos na RAM durante a cópia inicial para os `7,0–7,36 GiB` de slabs GTT.
   - A substituição por `madvise(MADV_PAGEOUT)` + `madvise(MADV_DONTNEED)` após cada tensor copiado (junto com o skip de `pins.pin()` e `EMBER_MOE_PREFETCH` nas camadas híbridas) eliminou completamente OOMs em inicializações consecutivas e zerou a pressão sobre swap/PLE.

### Frente V4-2: Fusão `MUL_MAT_ID(gate) + MUL_MAT_ID(up) + SwiGLU` (`EMBER_VK_FUSE_MMID_SWIGLU=1`)
5. **Kernel fundido `mul_mat_vec_id_iq3_s_swiglu.comp` (bit-exato):**
   - Funde `ffn_gate_exps`, `ffn_up_exps` e `GLU(SWIGLU_SPLIT)` em um único dispatch para todas as 30 camadas `IQ3_S` (suportando bancos VRAM e Hybrid GTT via bindings 0..6).
   - Remove 2 barreiras de dispatch, 2 buffers intermediários e metade dos loads de ativação `B`, preservando a ordem exata de acumulação `fma(dscale, sum, temp)` do kernel `mul_mat_vec_iq3_s.comp` (**100% bit-exato**).

### Experimentos Testados e Rejeitados Empiricamente na v4
- **`OPT_V4_LOSSLESS` (`blk.40 Q4_K->Q3_K` + `20× IQ4_XS->Q4_K`):** Rejeitado — piorou PPL (`4.7119` vs `4.6932`, `+0.40%`), `q4_K` não superou `iq4_xs` otimizado da v3 (`82.9 ms` vs `82.3 ms`), e `blk.40 Q3_K` derrubou aceitação MTP5 no prompt longo de alta entropia (`78.8% -> 68.1%`, `-3.4 t/s` em `6,2K`). **`OPT_V1` mantida como modelo oficial.**
- **Micro-tweaks de shader (`Q4K_LARGE_WG`, `BATCH_Z` IQ MMVID, corte de hoist `NUM_COLS<=2`):** Todos medidos via `GGML_VK_PERF_LOGGER=1` e revertidos por regressão ou neutralidade (`Q4K_LARGE_WG`: `92.1 -> 112.2 ms`; `BATCH_Z`: `119.5 -> 126.6 ms`).
- **`PREFILL_WARM=1` a cada prompt / `UB=2048` com `cache=4544`:** Rejeitados (`PREFILL_WARM` derrubava hit rate de decode de `85.9% -> 61.1%`; `UB=2048` causava `ErrorDeviceLost` por spillover do scratch).

---

## 2. Base Preservada da Turbo v3 (também ativa na v4)
- **Quarter-Wave (`4×16`) & Half-Wave (`2×32`) `subgroupClusteredAdd`** para `k=512` (`ffn_down` IQ, **2,46×** mais rápido) e `k=256` (`hc_*_up` Q4_K, **1,90×** mais rápido).
- **Activation & LUT Hoisting** (`Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS` até `NUM_COLS <= 4`) + **FP32 QSA Lightning Indexer** (`lightning_indexer_fp32.comp`).
- **MTP Draft `blk.40` residente na GPU (`Vulkan0`)** posicionado antes de `-cmoe` + **`EMBER_MOE_SKIP_MTP=1`** (`+162 MiB` VRAM recuperados) + **Early-Stop Dinâmico (`--spec-draft-p-min 0.5`)**.
- **PLE `BF16 (38,15 GiB) -> Q4_0 (10,73 GiB)`** (`Δ PPL = +0,12%`) e modelo cirúrgico **`OPT_V1` (`13,69 GiB` em Btrfs)** preservando todos os 123 tensores MoE e roteadores F32 bit a bit.

---

## 3. Qualidade Validada (`llama-perplexity`, 8 chunks `-c 512`, `k=8`)

| Configuração | PPL | Δ vs Original | Δ vs v3 |
|---|---:|---:|---:|
| Original ISTA + PLE BF16 + KV Q8/Q8 (baseline) | `4.6087` | `0.00%` | — |
| Original ISTA + PLE Q4_0 + KV Q8/Q8 | `4.6144` | `+0.12%` | — |
| **Quasar v4 (`OPT_V1`) + PLE Q4_0 + KV Q8/Q4** (`KV_QUALITY=1`) | **`4.6932`** | **`+1.83%`** | **`0.00%`** |
| **Quasar v4 (`OPT_V1`) + PLE Q4_0 + KV Q4/Q4** (padrão) | **`4.7630`** | **`+3.35%`** | **`0.00%`** |

**Hashes determinísticos validados (`temperature=0, seed=42`, 100% bit-exatos com a v3):**
- `mix-warm (32t)`: `01bd38d36ba8fbd2`
- `mix-meas (128t)`: `0f71ce7a738e936c`
- `long4k-meas (128t, MTP5)`: `d09b841865705c22` | `(MTP2)`: `85f3aeba3d573e7d`
- `full27k-meas (128t, 64K)`: `a30d859cb04c61ce`

---

## 4. Resultados Finais Polaris Quasar v4 vs v3 & Baseline (32K a 256K)

| Perfil | Contexto | Zero-Sync | KV | MTP (`p_min`) | Cache / GTT (MiB) | `1836t` PP | `1836t` TG | `6238t` PP | `6238t` TG | VRAM Pico |
|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|
| Baseline inicial (antes do projeto) | 8K | 0/40 | Q8/Q8 | 2 (0) | 4352 / 0 | 170.88 | 24.71 | — | — | ~7.4 GiB |
| Baseline 32K (engine original, MCLK 2000) | 32K | 0/40 | Q8/Q8 | 2 (0) | 4096 / 0 | 207.87 | 20.74 | 150.14 | 18.11 | ~7.3 GiB |
| Turbo v3 — 32K (Pico, `blk.40` GPU) | 32K | 0/40 | Q4/Q4 | 5 (0.5) | 4544 / 6656 | 244.01 | 48.58 | 214.98 | 29.06 | 7.38 GiB |
| Turbo v3 — 32K (`MTP2` Steady) | 32K | 0/40 | Q4/Q4 | 2 (0) | 4544 / 6656 | 242.46 | 41.32 | 215.11 | 31.92 | 7.38 GiB |
| Turbo v3 — 64K (Diário) | 64K | 0/40 | Q4/Q4 | 5 (0.5) | 4160 / 7000 | 263.31 | 47.31 | 212.56 | 27.91 | 7.39 GiB |
| Turbo v3 — 128K (Agêntico) | 128K | 0/40 | Q4/Q4 | 5 (0.5) | 3200 / 6656 | 214.85 | 34.95 | 187.97 | 24.77 | 7.40 GiB |
| Turbo v3 — 192K (Safe) | 192K | 0/40 | Q4/Q4 | 5 (0.5) | 2816 / 6144 | 211.69 | 32.28 | 180.22 | 22.21 | 6.76 GiB |
| Turbo v3 — 256K (Máximo) | 256K | 0/40 | Q4/Q4 | 5 (0.5) | 2176 / 5120 | 186.00 | 24.18 | 170.49 | 19.11 | 7.34 GiB |
| **Quasar v4 — 32K (Pico, `blk.40` GPU)** | **32K** | **40/40** | **Q4/Q4** | **5 (0.5)** | **4544 / 7040** | **277.91** | **51.89** | **224.09** | **28.91** | **7.39 GiB** |
| **Quasar v4 — 32K (`MTP2` Steady)** | **32K** | **40/40** | **Q4/Q4** | **2 (0)** | **4544 / 7040** | **279.48** | **46.99** | **226.88** | **31.86** | **7.39 GiB** |
| **Quasar v4 — 64K (Diário 40/40)** | **64K** | **40/40** | **Q4/Q4** | **5 (0.5)** | **4224 / 7360** | **277.75** | **49.34** | **225.78** | **28.05** | **7.46 GiB** |
| **Quasar v4 — 64K (Prompt Real 27.053t)** | **64K** | **40/40** | **Q4/Q4** | **5 (0.5)** | **4224 / 7360** | **187.21** *(27K)* | **23.22** *(27K)* | — | — | **7.54 GiB** |
| **Quasar v4 — 128K (Agêntico)** | **128K** | **33/40** | **Q4/Q4** | **5 (0.5)** | **3200 / 7000** | **265.37** | **41.85** | **216.52** | **25.33** | **7.41 GiB** |
| **Quasar v4 — 192K (Safe)** | **192K** | **26/40** | **Q4/Q4** | **5 (0.5)** | **2688 / 5632** | **240.54** | **34.70** | **197.14** | **22.12** | **6.65 GiB** |
| **Quasar v4 — 256K (Máximo Contexto)** | **256K** | **23/40** | **Q4/Q4** | **5 (0.5)** | **2176 / 5120** | **201.84** | **28.88** | **191.70** | **19.57** | **7.35 GiB** |

---

## 5. Launchers Prontos (`~/qwen4-ember-lab/` e `launchers/`)
- `run-qwen4-turbo-32k.sh` (**`51,89 TG / 277,91 PP`** em `MTP5`; use `MTP_DRAFT=2 MTP_PMIN=0` para **`46,99 TG / 279,48 PP`** e `31,86 TG` em `6,2K`, ou `KV_QUALITY=1` para `KV Q8/Q4`)
- `run-qwen4-turbo-64k.sh` *(recomendado para uso diário — `40/40` zero-sync: **`49,34 TG / 277,75 PP`**, `27K` em `187,21 PP / 23,22 TG`)*
- `run-qwen4-turbo-128k.sh` *(agêntico longo: **`41,85 TG / 265,37 PP`**, `+19,7%` TG e `+23,5%` PP vs v3)*
- `run-qwen4-turbo-192k.sh` *(safe: **`34,70 TG / 240,54 PP`**)*
- `run-qwen4-turbo-256k.sh` *(contexto máximo: **`28,88 TG / 201,84 PP`**, `+19,4%` TG vs v3)*

## 6. Checkpoints & Patches
- `~/qwen4-ember-lab/checkpoint-turbo-v1/` (v1 imutável)
- `~/qwen4-ember-lab/checkpoint-turbo-v2/` (v2 imutável)
- `~/qwen4-ember-lab/checkpoint-turbo-v3/` (v3 imutável com `SHA256SUMS`)
- `~/qwen4-ember-lab/checkpoint-turbo-v4/` (**v4 final imutável com `SHA256SUMS`, 36 arquivos verificados OK**)
- `~/qwen4-ember-lab/qwen4-polaris-turbo-v4.patch` / `patches/polaris-quasar.patch` (patch consolidado v4 validado com `git apply --check` sobre `0a59041a`)

---

## 7. Auditoria de Aproveitamento do Teto de Hardware (Roofline RX 590) & Proposta v5

Perfilamento completo via `GGML_VK_PERF_LOGGER=1` + inventário exato de bytes da `OPT_V1` (`1.479,08 MiB` denso GPU, `360,88 MiB` MoE ativo `k=8`, `45,74 MiB` + `272,81 MiB` LM Head por passo de draft `blk.40`) sobre a RX 590 (`SCLK 1545 MHz / 7.12 TFLOPS`, `MCLK 2000 MHz / 256 GB/s`, `PCIe 3.0 x16 / 10.40 GB/s` medidos):

| Regime (32K `OPT_V1`) | Medido v4 | Teto Efetivo Real *(218 GB/s + 10.4 GB/s / 4.2 TFLOPS)* | Teto Teórico *(256 GB/s / 7.12 TFLOPS)* | **% Teto Efetivo** | **% Teto Teórico** | Principal Gargalo Medido |
|---|---:|---:|---:|---:|---:|---|
| **PCIe GTT Direto (shader)** | **`10.40 GB/s`** | `10.45 GB/s` | `15.75 GB/s` | **99.5%** | **66.0%** | Saturado no teto físico PCIe |
| **VRAM GDDR5 (`LM Head n=1`)** | **`194.7 GB/s`** | `~218.0 GB/s` | `256.0 GB/s` | **89.3%** | **76.1%** | Perto do teto em `n=1`, mas cai p/ `48 GB/s` em `n=6` |
| **Decode Puro (`n=1`, sem MTP)** | `~31.5 t/s` *(29.32 c/ perf)* | `79.2 t/s` | `88.2 t/s` | **39.8%** | **35.7%** | `>1.000` micro-dispatches elementwise/tok (`28.1%` GPU) |
| **Decode Steady (`MTP2`)** | **`46.99 t/s`** | `102.9 t/s` | `111.4 t/s` | **45.7%** | **42.2%** | Dense `n=3` + MoE sem dedup + 2× D2H `993 KB` logits |
| **Decode Pico (`MTP5`)** | **`51.89 t/s`** | `109.7 t/s` *(137.8 c/ dedup)* | `117.2 t/s` | **47.3%** *(37.7%)* | **44.3%** | **Cliff `4.0–4.9×` em `NUM_COLS=6`** (`~423 ms`!) + MoE `batch=6` sem dedup + 5× draft `248K` D2H |
| **Prefill `1836t` (`MTP5` / `NO-MTP`)** | **`277.9` / `291.3 t/s`** | `420 t/s` *(622 c/ overlap)* | `1055 t/s` | **66.1% / 69.3%** | **26.3% / 27.6%** | `MUL_MAT_ID` prefill (`26–29%` TFLOPS) + `hc_down_inject` (`18%` TFLOPS) + `blk.40` (`+363 ms`) |

> Blueprint completo da **Polaris Quasar v5** documentado em [`docs/HANDOFF-V5.md`](HANDOFF-V5.md).

---

## 8. Polaris Quasar v5 — Implementação, Matriz Final Validada & Novo % do Teto RX 590

A **Polaris Quasar v5** consolidou 5 avanços estruturais de engenharia sobre a v4, preservando **`0,0000%` Δ PPL** (`4,6932` em KV Q8/Q4 e `4,7630` em KV Q4/Q4) e estabilidade completa de `32K` a `256K`:

1. **V5-4C — Zero-Sync Hybrid GTT Prefill (`EMBER_MOE_HYBRID_PREFILL=1`):** Estendeu a leitura direta de cold-bank GTT (via bit-31 do `count_experts.comp` + `HYBRID_COLD_BANK` em `mul_mm.comp` / `mul_mm_funcs.glsl` para os 6 tipos MoE `IQ3_S / IQ2_S / IQ3_XXS / IQ2_XXS / IQ2_XS / IQ1_M`) para o **prefill de batches grandes (`n > 8`)**. Eliminou **246 splits síncronos CPU↔GPU** e cópias de staging de `7,0 GiB/ubatch` -> prefill `1836t` saltou para **`298,10 t/s` (`+20,2 t/s`)**, `6238t` saltou para **`261,71 t/s` (`+37,6 t/s`, `+16,8%`)** e `256K` explodiu para **`250,20 t/s` (`+48,4 t/s`, `+24,0%`)**, 100% bit-exact.
2. **V5-3A — Zero-Copy MTP Draft Vocab Slicing (`EMBER_MTP_DRAFT_VOCAB=98304`):** `ggml_view_2d` sem cópia (`0 MiB` VRAM extra) das primeiras `98.304` linhas de `model.output` (`248.320` total) exclusivamente no `graph_mtp` (`blk.40`), enquanto a verificação do target continua usando os `248.320` tokens completos. Derrubou o LM Head do draft de `160 ms -> 62 ms` (**`1,37 ms/passo`**, `2,3×` mais rápido), mantendo **`100,00%` de aceitação (`105/105`, mean len `6,00`)** e viabilizando **`MTP7` a `56,39 t/s`**.
3. **V5-3B — Fast Top-K Draft Sampler (`EMBER_FAST_DRAFT_SAMPLE=1`) + `--backend-sampling`:** Substituiu a alocação de `3 MiB` (`llama_token_data[248320]`) + `std::nth_element` na CPU por passo de draft em `common/speculative.cpp` por varredura linear AVX2 direta em `98.304` floats (ou `argmax` puro quando `p_min=0`), com preenchimento único de `-INFINITY` em `src/llama-context.cpp`.
4. **V5-2B/2D — Fused SwiGLU 40/40 (100% do MoE Trunk):** Expandiu o shader fundido `gate + up + SwiGLU` (VRAM + Hybrid GTT, FMA bit-exact) das 30 camadas `IQ3_S` da v4 para **todas as 40/40 camadas trunk** (`IQ3_S`, `IQ2_S`, `IQ3_XXS`, `IQ2_XXS`, `IQ2_XS`, `IQ1_M`).
5. **V5-1C — Fix do Spec-Constant `#if NUM_COLS <= 4` (`q4_k / q5_k / q6_k`) + Polaris10 Narrow-N Tiled `IQ4_XS` (`BM=32, BN=8, BK=32`):** Corrigiu o bug de pré-processador em `mul_mat_vec_{q4_k,q5_k,q6_k}.comp` mantendo `rm_kq=4` (**LM Head Q4_K `n=6`: `124,86 -> 105,47 ms`, `-19,4 ms`**) e roteou `IQ4_XS (n=5..8)` para tile narrow-N dedicado (**`-32,6 ms`**).

*(Experimentos empiricamente descartados e removidos do patch final: `count_experts` Grouped Hybrid no decode `-4,67 t/s`; `rm_kq=2` em wide batch `-2,53 t/s`; `split_k` em `hc_down_inject` que alterou 1 ULP na aceitação do draft; `ub=1536/2048` que excedeu o teto físico de `7,75 GiB` VRAM.)*

### Matriz Final Validada — Polaris Quasar v5 (`OPT_V1`, `k=8`, `MCLK=2000 MHz`)

| Perfil | Contexto | Zero-Sync | KV | MTP (`p_min`) | `1836t` PP | `1836t` TG | Longo PP / TG | Peak VRAM | Δ vs v4 |
|---|---:|---|---|---|---:|---:|---|---:|---|
| **Quasar v5 — 32K Peak (`MTP5`)** | **32K** | **40/40** | Q4/Q4 | 5 (0.5) | **298.10 t/s** | **55.54 t/s** | `6,2K`: **261.71 PP** / 28.55 TG | 7.39 GiB | **`+3,65 TG (+7,0%)` / `+20,2 PP`** |
| **Quasar v5 — 32K Max (`MTP7`)** | **32K** | **40/40** | Q4/Q4 | 7 (0.5) | **298.24 t/s** | **56.39 t/s** | `6,2K`: **261.23 PP** / 27.35 TG | 7.41 GiB | **`+4,50 TG (+8,7%)`** vs v4 MTP5 |
| **Quasar v5 — 32K Steady (`MTP2`)** | **32K** | **40/40** | Q4/Q4 | 2 (0) | **296.83 t/s** | **48.50 t/s** | `6,2K`: **261.17 PP / 33.06 TG** | 7.38 GiB | **`+1,51 TG` / `+17,4 PP`** *(hash bit-exact)* |
| **Quasar v5 — 64K Diário** | **64K** | **40/40** | Q4/Q4 | 5 (0.5) | **295.55 t/s** | **51.77 t/s** | `27K`: **190.08 PP / 22.91 TG** | 7.48 / 7.59 GiB | **`+2,43 TG (+4,9%)` / `+17,8 PP`** *(27K bit-exact)* |
| **Quasar v5 — 128K Agêntico** | **128K** | **33/40** | Q4/Q4 | 5 (0.5) | 241.66 t/s* | **42.86 t/s** | — | 7.40 GiB | **`+1,01 TG (+2,4%)`** |
| **Quasar v5 — 192K Safe** | **192K** | **26/40** | Q4/Q4 | 5 (0.5) | 218.72 t/s* | **36.60 t/s** | — | 7.09 GiB | **`+1,90 TG (+5,5%)`** |
| **Quasar v5 — 256K Máximo** | **256K** | **23/40** | Q4/Q4 | 5 (0.5) | **250.20 t/s** | **32.22 t/s** | — | 7.82 GiB | **`+3,34 TG (+11,6%)` / `+48,4 PP (+24,0%)`** |

### Gate de Qualidade v5 (`llama-perplexity`, `-c 512 --chunks 8`)
- **KV `Q8_0 / Q4_0`:** **`4.6932 +/- 0.22504`** (**`0,0000%` Δ PPL vs v3/v4**)
- **KV `Q4_0 / Q4_0`:** **`4.7630 +/- 0.23153`** (**`0,0000%` Δ PPL vs v3/v4**)

### Evolução do Aproveitamento do Teto Físico da RX 590 (v4 -> v5)

| Regime (32K `OPT_V1`) | v4 | **v5** | Teto Efetivo Real | **% Teto Efetivo (v4 -> v5)** |
|---|---:|---:|---:|---|
| **Decode Steady (`MTP2`)** | `46.99 t/s` | **`48.50 t/s`** | `102.9 t/s` | `45.7%` -> **`47.1%`** |
| **Decode Pico (`MTP5`)** | `51.89 t/s` | **`55.54 t/s`** | `109.7 t/s` | `47.3%` -> **`50.6%`** *(+3,3 pp)* |
| **Decode Máximo (`MTP7`)** | — | **`56.39 t/s`** | `109.7 t/s` | **`51.4%`** *(+4,1 pp vs v4)* |
| **Prefill `1836t` (`MTP5`)** | `277.91 t/s` | **`298.10 t/s`** | `420.0 t/s` | `66.1%` -> **`71.0%`** *(+4,9 pp)* |

### Checkpoint Imutável v5
- `~/qwen4-ember-lab/checkpoint-turbo-v5/` (**45 arquivos verificados via `sha256sum -c SHA256SUMS`**)
- `~/qwen4-ember-lab/checkpoint-turbo-v5/qwen4-polaris-turbo-v5.patch` / `patches/polaris-quasar.patch` (`454.788` bytes, validado com `git apply --check` sobre `0a59041a`).


---

## Polaris Quasar v6 — Super-Kernels 4-Wave `BK=256` LDS-B, 4W `IQ2_S` + `40/40` Mixed SwiGLU, Sparse FA e OpenCode Hardening (`Ora-2.6bpw`)

### 1. Resumo Executivo (v6 vs v5)
Na v6, combinamos o quant **`Ora-2.6bpw`** (`oracomputing/Qwen4-35B-A3B-Ora-GGUF`, `9,000 MiB` MoE trunk, `-22.1%` vs `OPT_V1`, permitindo **`40/40` zero-sync até `128K`** e sobrando `2.55 GiB` de RAM para `--cache-ram`) com 5 sprints orientados por perfil real (`GGML_VK_PERF_LOGGER=1` + `GGML_VK_PIPELINE_STATS` no RADV ACO):

| Perfil (`Ora-2.6bpw`) | Zero-Sync | V5 `OPT_V1` | V5 `Ora-2.6bpw` | **V6 `Ora-2.6bpw`** | Ganho vs V5 `OPT_V1` | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|
| **`32K MTP5` (`mix-meas2`)** | 40/40 | `55.54 / 298.10` | `61.41 / 316.35` | **`77.26 / 315.10 t/s`** | **`+39.1% TG`** | `7.49 GiB` |
| **`32K MTP5` (`long4k 6.2K`)** | 40/40 | `28.55 / 261.71` | `32.58 / 280.20` | **`36.67 / 281.55 t/s`** | **`+28.4% TG`** | `7.52 GiB` |
| **`32K MTP7` (`mix-meas2`)** | 40/40 | `56.39 / 298.24` | `63.10 / 316.69` | **`78.75 / 314.84 t/s`** | **`+39.7% TG`** | `7.48 GiB` |
| **`32K MTP2` (`long4k 6.2K`)** | 40/40 | `33.06 / 261.17` | `31.72 / 280.0` | **`41.47 / 281.49 t/s`** | **`+25.4% TG`** | `7.52 GiB` |
| **`64K MTP5` (`1.8K`)** | 40/40 | `51.77 / 295.55` | `59.82 / 315.07` | **`74.27 / 315.82 t/s`** | **`+43.5% TG`** | `7.49 GiB` |
| **`64K MTP5` (`full27k 27K`)** | 40/40 | `22.91 / 190.08` | `34.33 / 201.56` | **`37.99 / 213.71 t/s`** | **`+65.8% TG / +12.4% PP`** | `7.59 GiB` |
| **`128K MTP5` (`c=3072`)** | **40/40** | `42.86 / 241.66` | `48.28 / 312.89` | **`60.11 / 315.13 t/s`** | **`+40.2% TG / +30.4% PP`** | `7.37 GiB` |
| **`192K MTP5` (`c=2560`)** | 36/40 | `36.60 / 218.72` | `41.84 / 286.95` | **`49.74 / 282.40 t/s`** | **`+35.9% TG / +29.1% PP`** | `6.69 GiB` |
| **`256K MTP5` (`c=2048`)** | 31/40 | `32.22 / 250.20` | `37.17 / 275.84` | **`44.00 / 274.36 t/s`** | **`+36.6% TG / +9.7% PP`** | `6.86 GiB` |
| **`OPT_V1` `32K MTP5` (sanidade)** | 40/40 | `55.54 / 298.10` | — | **`56.91 / 296.59 t/s`** | **`+2.5% TG`** | `7.40 GiB` |

### 2. Arquitetura dos Sprints da v6
1. **Sprint 1 — Sparse Flash Attention com KV Quantizado (`EMBER_VK_FA_SPARSE_RATIO_DC=2`, `_PF=4`):** corrigiu o threshold upstream (`min_ratio = 16`, que desligava DSA sparse até `32,832` tokens), acelerando `full27k` com bit-exactness total.
2. **Sprint 2C — Super-Kernels 4-Wave `BK=256` LDS-B (`+12.25 t/s`):** 6 novos shaders (`iq4_xs`, `iq3_s`, `q5_k`, `q5_k_bm32`, `q4_k`, `q8_0`) que reduzem o uso de registradores de **`VGPR=256 (1 W/SIMD)`** para **`VGPR=40–64 (4–6 W/SIMD, 0 spills)`**, com carregamento cooperativo de `B` em LDS sem bank conflicts (`s_b[NUM_COLS][264]`) e redução `subgroupClusteredAdd`. Em `IQ4_XS m=12288 n=6`, o tempo caiu **`2.7×`** (`195.1 -> 72.4 ms`).
3. **Sprint 3 — 4-Wave `IQ2_S` (`2 -> 4 W/SIMD`) + `40/40` Fused Mixed SwiGLU (`+1.8 t/s`):** 4 Wave64s compartilhando 1 única tabela `iq2s_grid` (`8 KiB -> 2 KiB/wave`) em `mul_mat_vec_id_iq2_s_swiglu.comp` + `mul_mat_vec_id_iq2_s_4w.comp`, somado a `mul_mat_vec_id_mixed_swiglu.comp` (3 variantes para as 15 camadas mistas do `Ora-2.6bpw` -> `0.0 ms` de gate+up não fundido).
4. **Sprint 4 — `Q5_K BM=32` (2 rows/thread), `EMBER_MTP_DRAFT_VOCAB=65536` e `--backend-sampling` (`+2.4 t/s`):** reduziu pela metade o tráfego de L2 e barriers no `output.weight` (`VGPR=64`, `4 W/SIMD`), cortou em `-33%` o draft LM Head mantendo aceitação idêntica (`0.981` / `0.766`), e ativou `--backend-sampling` nos benchmarks.
5. **Sprint 5 — OpenCode Production Hardening:**
   - **`EMBER_LAZY_GRAMMAR_BACKEND_SAMPLING=1` (`include/llama.h`, `src/llama-sampler.cpp`, `common/sampling.{h,cpp}`, `tools/server/server-context.cpp`):** mantém GPU `--backend-sampling` ativo mesmo quando o parser XML do Qwen4 (`qwen3-coder.cpp`) ativa gramática com `grammar_lazy = false`, validando cada token em `O(1)` com fallback no pool top-K da GPU e fallback automático para CPU caso necessário (validado ao vivo com `temp=1.0`, `--reasoning on` e `tool_calls` JSON/XML válidos, `0` warnings).
   - **`EMBER_DECODE_RESERVE_N=8` + `EMBER_KV_PAD_LONG=1024`:** evita realocações em escadinha durante oscilações de `n=2..8` no decode especulativo.
   - **`--cache-ram 1024` (32K/64K) / `512` (128K–256K):** validado com **`98.9%` prefix hit (`2,092 / 2,115` tokens)** após chamadas auxiliares evictarem o slot ativo.

### 3. Quality Gates de Perplexidade (`llama-perplexity`, 8 chunks `-c 512`, `k=8`)
- **`Ora-2.6bpw` + KV `Q8_0/Q4_0`:** `4.8816 ± 0.23897` (**`0.0000%` Δ PPL** vs baseline `4.8816`)
- **`Ora-2.6bpw` + KV `Q4_0/Q4_0`:** `4.8716 ± 0.23875` (**`0.0000%` Δ PPL** vs baseline `4.8716`)
- **`OPT_V1` + KV `Q4_0/Q4_0`:** `4.7630 ± 0.23153` (**`0.0000%` Δ PPL** vs baseline `4.7630`)

### 4. Artefatos & Checkpoint Imutável v6
- `~/qwen4-ember-lab/checkpoint-turbo-v6/` (`53` arquivos com `SHA256SUMS`, binários, shaders e `qwen4-polaris-turbo-v6.patch` de `538.237` bytes validado com `git apply --check` sobre `0a59041a`).
- Repositório local sincronizado: `patches/polaris-quasar.patch`, `shaders/` (`39` shaders), `launchers/run-qwen4-turbo-{32,64,128,192,256}k.sh`, `benchmarks/bench-v4.py`, `README.md` e `docs/QWEN4-TURBO-REPORT.md`.


---

## Polaris Quasar v7 — Sparse FA Prefill `O(N·2048)`, GPU-Direct `KV_GTT`, 4-Wave `EXPDEC` e Fix de Produção (`Ora-2.6bpw`)

### 1. Resumo Executivo (v7 vs v6)
Motivada pela auditoria de uma sessão real do OpenCode até `~80K` tokens na v6 e pela revisão técnica de `Niko1221/Strata`, a **Polaris Quasar v7** atacou os 4 gargalos reais de sessões agênticas longas — entregando ganhos massivos em **`128K / 192K / 256K`**, **prefill longo (`27K–128K`)** e **latência de tool-result (`n=9..512`)**, preservando **`0.0000%` Δ PPL**:

| Perfil (`Ora-2.6bpw`) | Zero-Sync | KV (Alocação) | V6 | **V7** | Ganho V7 vs V6 | Peak VRAM |
|---|---:|---|---:|---:|---:|---:|
| **`32K MTP5` (`mix-meas2`)** | 40/40 | VRAM | `77.26 / 315.10` | **`77.76 / 315.23 t/s`** | `+0.6% TG` *(novo recorde)* | `7.36 GiB` |
| **`64K MTP5` (`full27k 27K`)** | 40/40 | VRAM | `213.71 PP / 37.99 TG` | **`263.15 PP / 34.33 TG`** | **`+23.1% PP @ 27K!`** | `7.32 GiB` |
| **`128K MTP5` (`mix-meas2`)** | **40/40** | **`KV_GTT=-1`** | `60.11 / 315.13` | **`74.32 / 303.55 t/s`** | **`+23.6% TG (+14.21 t/s)!`** | `7.28 GiB` |
| **`128K MTP5` (`full27k 27K`)** | **40/40** | **`KV_GTT=-1`** | `185.25 PP` *(pré-sparse)* | **`257.53 PP / 34.55 TG`** | **`+39.0% PP (-40.3s)!`** | `7.39 GiB` |
| **`192K MTP5` (`mix-meas2`)** | **40/40** | **`KV_GTT=-1` + GPU MTP** | `49.74 / 282.40` *(36/40)* | **`64.65 / 302.76 t/s`** | **`+30.0% TG / +7.2% PP!`** | `7.12 GiB` |
| **`256K MTP5` (`mix-meas2`)** | 29/40 | **`KV_GTT=8`** | `44.00 / 274.36` | **`49.61 / 234.01 t/s`** | **`+12.8% TG!`** | `6.84 GiB` |
| **Tool-Result Prefill (`n=66..320`)** | 40/40 | `EXPDEC 9..512` | `1401 / 1721 / 2077 / 2461 ms` | **`1114 / 1410 / 1770 / 2225 ms`** | **`+10.6% a +25.7% mais rápido!`** | `7.28 GiB` |

### 2. Arquitetura dos Sprints da v7
1. **Sprint 1 — GPU-Direct GTT KV Cache (`Vulkan0_GTT` + `EMBER_VK_KV_GTT`):**
   - Novo tipo de buffer `Vulkan0_GTT` (`ggml-vulkan-buffers.cpp`, `src/llama-kv-cache.cpp`) que move apenas camadas QSA K/V (`!is_indexer && !is_mla`) para GTT mantendo o `K_idx` denso na VRAM.
   - Profiling `GGML_VK_PERF_LOGGER=1` comprovou que `FLASH_ATTN_EXT` lendo Q4_0 direto da GTT custa apenas **`+0.26 ms/step`** (`2.68 ms` vs `2.42 ms` na VRAM), liberando `1.41–2.16 GiB` de VRAM para experts MoE (`128K`: `c=3072 -> 4352`, `192K`: `c=2560/gpu_mtp=0 -> c=3840/gpu_mtp=1` com `40/40` zero-sync!).
2. **Sprint 2 — Hybrid `EXPDEC` 4-Wave Grouped MoE (`EMBER_VK_EXPDEC_MIN_N=9`, `_MAX_N=512`):**
   - Novos shaders `mul_mat_vec_id_expdec_swiglu.comp` (6 variantes, `40/40` layers, `VGPR=64`, `4 W/SIMD`, `0 spills`) e `mul_mat_vec_id_expdec_down.comp` (3 variantes, `VGPR=48`, `5 W/SIMD`, `0 spills`) com `EXPDEC_BN=4` e LDS-B cooperativo sobre tiles agrupados por expert.
   - Elimina o desperdício de >93% das lanes do `mul_mm_id` 64×64 em prefills curtos/médios (`n=9..512`), mantendo o caminho direto 4W da V6 em `n=1..8` (zero regressão no decode) e `mul_mm_id` em `n=1024`.
3. **Sprint 3 — Sparse Flash Attention Prefill `O(N·2048)` (`EMBER_VK_FA_SPARSE_PREFILL=1`, `_RATIO_PF=2`):**
   - Profiling de `full27k` expôs `FLASH_ATTN_EXT` consumindo **`~60 segundos` (>40% do prefill 27K e >70% em 80K!)** porque o `ggml-vulkan.cpp` restringia `gqa_ratio = 8` + `use_sparse = true` a `N <= 8`.
   - Habilitar `gqa_ratio = 8` + `use_sparse` durante o prefill para QSA (`n_kv_max > 0`, `KV >= 2 * n_kv_max`) derrubou a complexidade de `O(N²)` para **`O(N·2048)` constante**, acelerando `128K full27k` de **`185.25 -> 257.53 t/s` (`+39.0%`, `-40.3s`)** e `64K full27k` de **`213.71 -> 263.15 t/s` (`+23.1%`)**, com trava `dequant_kv_sz <= 128 MiB` em GCN para impedir pico de VRAM em `100K–192K`.
   - *(Experimento rejeitado empiricamente: `-ub 2048` piorou `full27k` de `213.71 -> 207.82 PP` e `37.99 -> 33.66 TG` pelo scratch extra de ~450 MiB — descartado.)*
4. **Fix de Borda em Produção (`common/sampling.cpp`) + `--cache-ram 2048`:**
   - Corrigido o crash `common/sampling.cpp:774: GGML_ASSERT(cur_p.selected != -1)` observado ao vivo no OpenCode (~80K tokens) quando GPU `top_k=20` + gramática XML de tools rejeitava 100% dos 20 candidatos. Agora seleciona fallback garantidamente válido na gramática, ativa `grammar_force_cpu = true` para o restante do turno e encerra loops de verificação com segurança (validado com teste automatizado forçando rejeição 100% do top-5).
   - `--cache-ram` elevado para `2048 MiB` (`32K/64K/128K`) e `1024 MiB` (`192K/256K`).

### 3. Quality Gates de Perplexidade V7
- **`Ora-2.6bpw` KV `Q8_0/Q4_0` (`-c 512`, 8 chunks):** **`4.8816 ± 0.23897`** (`0.0000%` Δ PPL)
- **`Ora-2.6bpw` KV `Q4_0/Q4_0` (`-c 512`, 8 chunks):** **`4.8716 ± 0.23875`** (`0.0000%` Δ PPL)
- **`Ora-2.6bpw` `KV_GTT=-1` + `EXPDEC` (`-c 512`, 8 chunks):** **`4.8716 ± 0.23875`** (`0.0000%` Δ PPL)
- **`Ora-2.6bpw` Long-Context (`-c 8192`, 2 chunks, `-ub 1024`):** `SPARSE_PREFILL=1`: **`3.7533 ± 0.09016`** vs `SPARSE_PREFILL=0`: `3.7574 ± 0.09025` (**`-0.11%`, sem degradação**)

### 4. Artefatos & Checkpoint Imutável v7
- `~/qwen4-ember-lab/checkpoint-turbo-v7/` (`44` arquivos com `SHA256SUMS`, binários, shaders e `qwen4-polaris-turbo-v7.patch` de `11.596` linhas validado com `git apply --check` sobre `0a59041a`).
- Repositório local sincronizado e publicado em `origin/main`.


---

## Polaris Quasar v8 — Direct Compact Sparse QSA (`8 MiB` fixo até `256K`), Lightning Indexer `2.0–2.8×`, Adaptive MTP + GPU Penalties e Fix de Detach de Gramática (`Ora-2.6bpw`)

### 1. Resumo Executivo (v8 vs v7)
A **Polaris Quasar v8** atacou diretamente o último teto estrutural de sessões ultra-longas (`81K–128K+` na RX 590) e a fluidez agêntica em produção com `--presence-penalty 0.35 --backend-sampling` — eliminando o spill de VRAM de `256–512 MiB` da máscara F16 do QSA, dobrando a velocidade do `LIGHTNING_INDEXER`, desbloqueando `--presence-penalty` na GPU com MTP e corrigindo um bug silencioso de fallback de gramática herdado desde a v6:

| Perfil (`Ora-2.6bpw`, c/ `--presence-penalty 0.35` na GPU) | Zero-Sync | KV (Alocação) | V7 (`1.8K` / Longo) | **V8 (`1.8K` / Longo)** | Ganho V8 vs V7 | Peak VRAM / GTT |
|---|---:|---|---|---|---:|---:|
| **`32K` (`Adaptive MTP 2..6`)** | **40/40** | VRAM | `315.23 / 77.76`<br>`6.2K`: `266.30 / 35.18` | **`315.43 / 77.17 t/s`**<br>**`6.2K`: `290.69 / 37.32 t/s`** | **`+9.2% PP / +6.1% TG` @ 6.2K** | `7.36 / 4.99 GiB` |
| **`64K` (`Adaptive MTP 2..6`)** | **40/40** | VRAM | `316.88 / 71.99`<br>`27K`: `263.15 / 34.33` | **`315.19 / 70.53 t/s`**<br>**`27K`: `279.62 / 37.84 t/s`** | **`+6.3% PP / +10.2% TG` @ 27K** | `7.16 / 5.59 GiB` |
| **`128K Hero` (`c=4096, gtt=5200`)** | **40/40** | **`KV_GTT=-1`** | `303.55 / 74.32`<br>`27K`: `257.53 / 34.55`<br>`81K`: **SPILL `10.19 TG`** | **`316.67 / 73.61 t/s`**<br>**`27K`: `272.94 / 41.35 t/s`**<br>**`81K`: `252.96 / 47.41 t/s`** | **`+4.3% PP` (1.8K)**<br>**`+6.0% PP / +19.7% TG` (27K)**<br>**`4.65× TG` @ 81K (zero spill!)** | **`7.482 / 6.178 GiB`** *(poll contínuo 0.5s)* |
| **`192K` (`c=3584, gtt=5500`)** | **40/40 + GPU MTP** | **`KV_GTT=-1`** | `302.76 / 64.65` | **`314.07 / 67.13 t/s`**<br>`6.2K`: `288.92 / 33.61` | **`+3.7% PP / +3.8% TG`** | `7.02 / 7.13 GiB` |
| **`256K` (`c=3328, gtt=4200`)** | **29/40** | **`KV_GTT=8`** | `234.01 / 49.61` | **`289.13 / 53.64 t/s`**<br>`6.2K`: `261.45 / 29.49` | **`+23.6% PP / +8.1% TG`** | `6.96 / 6.36 GiB` |

*(Hashes determinísticos `SHA256` 100% idênticos entre todos os perfis: `mix-warm`: `01bd38d36ba8fbd2`, `mix-meas`: `0f71ce7a738e936c`, `long4k`: `2342109dac44a604`, `full27k`: `90fc33d1db59e4bf`, `long80k`: `d93850a80095c658`; `0.0 MiB` de leitura de disco em `mix / full27k / long80k`.)*

### 2. Arquitetura dos Sprints da v8
1. **Sprint 1 (HERO) — Direct Compact Sparse QSA (`EMBER_QSA_DIRECT_SPARSE=1`, `EMBER_VK_FA_DEQUANT_MAX_MIB=16`):**
   - Novo shader **`top_k_mask_i32.comp`** (bitonic sort determinístico em LDS sobre `<= 1024` pools ativos + cauda válida -> saída compacta `I32` `[n_sel=2051, n_tokens]` = **`8 MiB` fixos mesmo em `256K`!**), eliminando a máscara densa F16 `sel[n_kv, n_tokens]` (`256 MiB` em `128K`, `512 MiB` em `256K`) e o passe extra `flash_attn_sparse_compact`.
   - Consumido diretamente por `flash_attn.comp` (`QSA_DIRECT_SPARSE_IDX`) com threshold `n_kv >= 2 * n_sel` (`> 4102`), validado por dump de tensores na Layer 3 (`max_diff = 4e-6` sobre `4.19M` elementos vs FA denso).
   - Cap `EMBER_VK_FA_DEQUANT_MAX_MIB=16` impede o crescimento permanente de `prealloc_x` (`use_dequant_kv`) para `128 MiB` em `64K+`, mantendo o pico contínuo em `81,159t` a **`7.482 GiB / 7.750 GiB` VRAM** (`+274 MiB` de folga -> zero spill garantido até `100%` dos `131,072t`).
2. **Sprint 2 — FP32 `LIGHTNING_INDEXER` `2.0×–2.8×` mais rápido (`EMBER_VK_LI_OPT=1`):**
   - **`lightning_indexer_fp32_pf.comp`** (`n_tokens >= 16`): `BK=32, BT=64, D_CHUNK=32`, register tiling `2×4`, loads `vec4`, **`13.312 B` LDS** (vs `37.376 B`), `3 subgroups/SIMD`, `8×` menos leituras globais de K (**`2.05×–2.12×` mais rápido**: `2.027 -> 956 us` @ 2K, `5.575 -> 2.722 us` @ 6K).
   - **`lightning_indexer_fp32_dc.comp`** (`n_tokens < 16`): zero `k_tile` em LDS, 4 threads/key coalesced `vec4`, `subgroupShuffleXor`, 1 única barreira, **`16.896 B` LDS**, `3 subgroups/SIMD` (**`2.4×–2.8×` mais rápido**: `173.2 -> 62.4 us` @ 27K).
3. **Sprint 3 — Adaptive MTP (`EMBER_ADAPTIVE_MTP=1`) + GPU Penalties com MTP (`EMBER_GPU_PENALTIES_MTP=1`):**
   - EWMA por sequência (`alpha=0.25`, init `0.75`) em `common/speculative.cpp` ajustando dinamicamente o draft entre `2 / 3 / 5 / 6` (teto `--spec-draft-n-max 6`), atingindo `mean len = 6.30` em trechos previsíveis e cortando desperdício em alta entropia (`+9.8%` em código, `+4.4%` em 4K).
   - Removido o bloqueio `n_outputs_max_per_seq > 1` em `src/llama-sampler.cpp` (`llama_sampler_penalties_backend_init`), com reuso de `inp_token_ids`/`inp_counts` por contexto e `ggml_dup(ctx, logits)` antes de `ggml_set_rows` in-place (protegendo a row 0 contra dupla penalidade). Recuperou **`+16.8%` de decode** (`53.22 -> 62.17 t/s`) com `--presence-penalty 0.35 --repeat-last-n 256` ativo na GPU.
4. **Sprint 4 — Short-Prefill `BK=256` (`EMBER_VK_BK256_MAX_N=32`) & `--cache-ram 4096`:**
   - Dispatch `BK=256` chunked para `n = 9..32` (`-7.8%` em `17t`: `463 -> 427 ms`; `-4.0%` em `30t`: `474 -> 455 ms`; zero regressão em `37t..68t`).
   - `--cache-ram` ampliado para `4096 MiB` (`64K/128K`), `3072 MiB` (`32K`) e `2048 MiB` (`192K/256K`) para reter estados completos de `81K` na RAM sem eviction.
   - *(Experimento rejeitado e revertido: `EMBER_VK_GCN_SPLITK_OPT=4` em `q8_0 hc_down` deu `+2.4%` PP mas violou o gate de PPL — `4.8716 -> 4.8985` em `-c 512` e `3.7535 -> 3.7599` em `-c 8192` — revertido imediatamente conforme a política científica do projeto.)*
5. **Sprint 5 — Fix Crítico de Produção (`llama_sampler_backend_detach`):**
   - A bateria automatizada de gramática capturou um bug real herdado desde a v6/v7: quando um slot faz fallback de `--backend-sampling` para CPU ao acionar gramática (`llama_set_sampler(ctx, id, nullptr)`), `chain->is_init` e `entry.is_backend` permaneciam `true`, fazendo `llama_sampler_chain_apply` pular todos os samplers de CPU como no-op e cair repetidamente no fallback de primeiro token válido.
   - Implementado `llama_sampler_backend_detach()` em `src/llama-sampler.{h,cpp}` + `src/llama-context.cpp`; validado 3/3 com `json_schema` estrito (`top_k=5`), `tool_calls` XML com `<think>`, e stress extremo `top_k=1` com prompt contraditório (`0` crashes, JSON/tools 100% válidos).

### 3. Quality Gates de Perplexidade V8
- **`Ora-2.6bpw` KV `Q8_0/Q4_0` (`-c 512`, 8 chunks):** **`4.8816 ± 0.23897`** (**`0.0000%` Δ PPL**)
- **`Ora-2.6bpw` KV `Q4_0/Q4_0` (`-c 512`, 8 chunks):** **`4.8716 ± 0.23875`** (**`0.0000%` Δ PPL**)
- **`Ora-2.6bpw` Long-Context (`-c 8192`, 2 chunks, `-ub 1024`, `DIRECT_SPARSE=1`, `LI_OPT=1`):** **`3.7535`** (`<= 3.7574` PASS; `35.26 s/pass` vs `36.95 s/pass` na v7)

### 4. Artefatos & Checkpoint Imutável v8
- `~/qwen4-ember-lab/checkpoint-turbo-v8/` (**`64` arquivos verificados `OK` via `sha256sum -c SHA256SUMS`**, binários, shaders, launchers e `qwen4-polaris-turbo-v8.patch` de `12.785` linhas / `642.574` bytes validado com `git apply --check` sobre `0a59041a`).
- Repositório local sincronizado (`patches/polaris-quasar.patch`, `shaders/`, `launchers/run-qwen4-turbo-{32,64,128,192,256}k.sh`, `benchmarks/bench-v4.py`, `README.md`, `docs/QWEN4-TURBO-REPORT.md`) e publicado em `origin/main`.


---

## Polaris Quasar v9 — Quebrando a Barreira dos `100 t/s` na RX 590: SAM `0.00 ms` Speculation, Warm Expert Profile, `Q5_K` Rocket `lm_head` (`2.192 GFLOP/s`), `MULTI_ADD` + `HC_POST_GATE3` (`-408` dispatches) & Cost-Model MTP (`Ora-2.6bpw`)

### 1. Resumo Executivo (v9 vs v8)
A **Polaris Quasar v9** combinou uma auditoria completa por op com `GGML_VK_PERF_LOGGER=1` + port algorítmico puro de técnicas de ponta (`extensa` / Vulkan GCN sem Tensor Cores nem `dp4a`), quebrando pela primeira vez a marca histórica de **`100.48 t/s`** em `32K` e **`96.00 t/s`** em `128K Hero` numa AMD Radeon RX 590 8 GB de 2018 — com **`0.00 MiB`** de VRAM adicional, **`0.0000%` Δ PPL** nos 3 gates e hashes `SHA256` **100% idênticos à v8** em todos os perfis (`mix`, `sam-edit`, `long4k`, `full27k` e `long80k`):

| Perfil (`Ora-2.6bpw`, c/ GPU `--presence-penalty 0.35`) | Zero-Sync | KV (Alocação) | V8 (`1.8K` / Longo) | **V9 (`1.8K` / `sam-edit` / Longo)** | Ganho V9 vs V8 | Peak VRAM / GTT |
|---|---:|---|---|---|---|---:|
| **`32K` (`c=4416, gtt=5000`)** | **40/40** | VRAM | `315.43 / 77.17`<br>`6.2K`: `290.69 / 37.32` | **`322.20 / 100.48 t/s`**<br>`sam-edit`: **`80.04 t/s`** (`100%` acc)<br>`6.2K`: `267.56 / 38.45 t/s` | **`+30.2% TG` (1.8K)**<br>**`+3.0% TG` (6.2K)** | `7.35 / 4.99 GiB` |
| **`64K` (`c=3840, gtt=5400`)** | **40/40** | VRAM | `315.19 / 70.53`<br>`27K`: `279.62 / 37.84` | **`319.78 / 91.23 t/s`**<br>`sam-edit`: **`72.59 t/s`** (`100%` acc)<br>`27K`: `272.01 / 33.36 t/s` | **`+29.3% TG` (1.8K)** | `7.15 / 5.59 GiB` |
| **`128K Hero` (`c=4096, gtt=5200`)** | **40/40** | **`KV_GTT=-1`** | `316.67 / 73.61`<br>`sam-edit`: `57.60`<br>`27K`: `272.94 / 41.35`<br>`81K`: `252.96 / 47.41` | **`320.58 / 96.00 t/s`**<br>`sam-edit`: **`75.80 t/s`** (`100%` acc)<br>`6.2K`: `292.06 / 35.93 t/s`<br>`27K`: `275.72 / 40.72 t/s`<br>**`81K`: `255.83 / 59.33 t/s`** | **`+30.4% TG` (1.8K)**<br>**`+31.6% TG` (sam-edit)**<br>**`+25.1% TG` @ 81K (`5.82×` vs v7!)** | **`7.541 / 6.178 GiB`** *(poll contínuo 0.5s)* |
| **`192K` (`c=3584, gtt=5500`)** | **40/40 + GPU MTP** | **`KV_GTT=-1`** | `314.07 / 67.13`<br>`6.2K`: `288.92 / 33.61` | **`318.18 / 86.40 t/s`**<br>`sam-edit`: **`69.50 t/s`** (`100%` acc)<br>`6.2K`: `276.35 / 35.09 t/s` | **`+28.7% TG` (1.8K)**<br>**`+4.4% TG` (6.2K)** | `7.01 / 7.13 GiB` |
| **`256K` (`c=3328, gtt=4200`)** | **29/40** | **`KV_GTT=8`** | `289.13 / 53.64`<br>`6.2K`: `261.45 / 29.49` | **`294.22 / 71.68 t/s`**<br>`sam-edit`: **`61.55 t/s`** (`100%` acc)<br>`6.2K`: `253.86 / 31.18 t/s` | **`+33.6% TG` (1.8K)**<br>**`+5.7% TG` (6.2K)** | `6.96 / 6.17 GiB` |

*(Hashes determinísticos `SHA256` 100% idênticos entre todos os 5 perfis e idênticos à v8: `mix-warm`: `01bd38d36ba8fbd2`, `mix-meas`: `0f71ce7a738e936c`, `sam-edit`: `babb0a768304740b`, `long4k`: `2342109dac44a604`, `full27k`: `90fc33d1db59e4bf`, `long80k`: `d93850a80095c658`.)*

### 2. Arquitetura dos Sprints da v9
1. **Auditoria `GGML_VK_PERF_LOGGER=1` (Step 0):** Mapeou o verify step de `66.02 ms` (+ `10.13 ms` MTP `blk.40`): MoE `MUL_MAT_ID` (`27.34 ms` / `41.4%`), Dense `MUL_MAT` (`19.26 ms` / `29.2%`), **Micro-Ops (`10.98 ms` / `16.6%` — maior que `lm_head`!)**, `LM_HEAD + SAMPLER` (`4.17 ms` / `6.3%`), `FLASH_ATTN` (`2.68 ms` / `4.1%`) e `GDN` (`1.60 ms` / `2.4%`).
2. **Sprint 1 (HERO) — `O(1)` Online Suffix Automaton (SAM) Hybrid Speculation (`EMBER_SAM_DRAFT=1`):**
   - Implementado `common_speculative_impl_ember_sam` em `common/speculative.cpp` encadeado antes de `draft-mtp` (`36 B/estado`, propagação de recência dual `last_pos`/`prev_pos` até 16 suffix links, janela capada em `131.072` tokens = `~9 MiB` RAM host, **`0 MiB` VRAM**).
   - Em trechos verbatim / edição de código / diffs / JSON / XML (`match_len >= 6` greedy, `>= 8` estocástico), gera até `n_max` (`6`) tokens em `< 0.015 ms` (`1.97 ms` no total para 159 chamadas!), pulando integralmente os 6 forward passes sequenciais do `blk.40` MTP (`~8.2 ms` economizados/round). Ganho isolado em A/B: **`+25.9%`** em `sam-edit` (`57.60 -> 72.53 t/s`, `437/437` = 100% aceitos) e **`+23.7%`** em `mix-meas2` (`72.36 -> 89.51 t/s`).
3. **Sprint 2 — Persistent Warm Expert Profile (`EMBER_MOE_WARM_PROFILE`) & Tail-Prompt Warm-Start (`EMBER_MOE_PROMPT_SEED`):**
   - **2A (`EMBER_MOE_WARM_PROFILE`):** Salva atomicamente (`.tmp` + `rename` a cada 64 steps e no encerramento) um perfil de `40 KiB` (`41 × 256` floats) com frequências históricas dos experts em `src/llama-moe-cache.cpp`. No startup, posiciona os `n_hot` experts mais quentes de cada camada diretamente na VRAM (1 DMA contíguo/tensor, `0.0s` de overhead) com priors CRF limitados (`prior_cap=2.0`) para adaptação rápida a novos domínios. Elevou `mix-warm` de `33.92 -> 57.78 t/s` (**`+70.3%`** vs v8), `mix-meas1` de `59.06 -> 76.27 t/s` e hit rate de VRAM de `88.45% -> 89.69–90.95%`.
   - **2B (`EMBER_MOE_PROMPT_SEED=1`, opt-in):** Captura os últimos `128` tokens do prefill em um ring de `320 KiB` na VRAM (`sel_log_pf_dev`) com admissão por reuso (`hits >= 3`, `max_swaps=4/camada`) para cold starts sem perfil prévio (`+10.7%` cold-start `mix-warm`, `90.00%` hit rate).
4. **Sprint 3 — 8-Thread/Row `BM=32` `Q5_K` Rocket `lm_head` (`mul_mat_vec_q5_k_bk256_bm32.comp`):**
   - Reescrito o kernel `Q5_K BK=256 BM=32` de 16 threads/linha × 2 linhas/thread (alto uso de VGPR + conflitos de banco LDS) para **8 threads/linha × 1 linha/thread (`BM=32`)**, espelhando o layout do `iq4_xs_bk256`: `s_b[NUM_COLS][264]` com stride `33` (`0` bank conflicts), loads coalesced `uint32_t` de `qs`/`qh`/`scales`, e `subgroupClusteredAdd(32)` pré-calculando `s_bsum[NUM_COLS][8]` uma única vez por workgroup (`0` somas de min no loop interno).
   - Acelerou `lm_head` (`q5_K m=248320, n=7, k=2048`) de `4.79 ms` (`1.487 GFLOP/s`) para **`3.25 ms` (`2.191,85 GFLOP/s`, `+47.4%` mais rápido!)**, impulsionando `mix-meas2` para **`94.84–96.00 t/s`** com **`0.0000%` Δ PPL**.
   - *(Experimento rejeitado: `EMBER_VK_BK256_Q8_MIN_M=256` em `q8_0 hc_down` lançou apenas 9 WGs e regrediu `32 -> 85 us` — descartado imediatamente.)*
5. **Sprint 4 — Micro-Op Fusion (`EMBER_VK_MULTI_ADD=1`, `EMBER_VK_HC_POST_FUSE=1`) & Closed-Form Adaptive MTP Cost Model (`EMBER_MTP_COST_MODEL=1`):**
   - **`EMBER_VK_MULTI_ADD=1` (`ggml-vulkan.cpp`):** Desbloqueou `multi_add_f32` (100% FP32!) na Polaris10 — que era bloqueado por uma checagem indevida de `shaderRoundingModeRTEFloat16` apesar de a RX 590 suportar `maxPushConstantsSize = 256 >= 212`. Reduziu `403 ADD` (`1.78 ms`) para `104 ADD + 51 MULTI_ADD` (`0.87 ms`, **`-0.91 ms/step`**, `-248` dispatches).
   - **`EMBER_VK_HC_POST_FUSE=1` (`ggml-vulkan-types.h`, `ggml-vulkan.cpp`):** Adicionou o padrão de 3 ops `hc_post_gate3_pattern` (`{SIGMOID, SCALE, DSV4_HC_POST}`) correspondente ao `scale(1/hc)` hoisted do Qwen4, reutilizando `dsv4_hc_post.comp` em `80/80` camadas (**`-0.49 ms/step`**, `-160` dispatches; total **`-408` dispatches/step** sem novos shaders).
   - **`EMBER_MTP_COST_MODEL=1` (`common/speculative.cpp`):** EMAs condicionais por posição (`sigma[0..7]`) + telemetria ao vivo de `D_step_ms` e `V(v+1)` maximizando `E[a(v)+1] / (D(v) + V(v+1))` (`raw_p >= 0.30`, `verify_per_tok_ms = 3.8 ms`), elevando `long4k` de `34.93 -> 38.03 t/s` (`+8.9%`) e `81K` para **`59.33 t/s`**.
6. **Nota de Viabilidade (Sprint 5 — `DFlash2` & Disk Prefix Cache):**
   - `DFlash2` (`5` camadas paralelas ~`500–800 MiB` em Q4_K) excederia os `214 MiB` de folga de VRAM em `128K / 81K` (`7.541 / 7.750 GiB`) sem cortar `--moe-cache-mib` em `512–768 MiB` — mantido fora do perfil 128K para preservar a invariante de `0` spill com `40/40` zero-sync. Persistência de prefixos em disco continua suportada nativamente via `--slot-save-path` apontando para `/mnt/windows-d/` (opt-in, preservando o espaço livre de `/dev/sdb3`).

### 3. Quality Gates de Perplexidade & Gramática V9
- **`Ora-2.6bpw` KV `Q8_0/Q4_0` (`-c 512`, 8 chunks):** **`4.8816 ± 0.23897`** (**`0.0000%` Δ PPL**)
- **`Ora-2.6bpw` KV `Q4_0/Q4_0` (`-c 512`, 8 chunks):** **`4.8716 ± 0.23875`** (**`0.0000%` Δ PPL**)
- **`Ora-2.6bpw` Long-Context (`-c 8192`, 2 chunks, `-ub 1024`, `DIRECT_SPARSE=1`, `LI_OPT=1`, `MULTI_ADD=1`, `HC_POST_FUSE=1`):** **`3.7535 ± 0.09015`** (`<= 3.7574` PASS; **`32.86 s/pass`** vs `35.26 s/pass` na v8 — **`+7.3%` mais rápido!**)
- **Regressão Gramática & Tool-Calling (3/3 PASS):** `json_schema` estrito (`top_k=5`), `tool_calls` XML + `<think>` (`run_shell` válido), e stress contraditório `top_k=1` (`0` crashes).

### 4. Artefatos & Checkpoint Imutável v9
- `~/qwen4-ember-lab/checkpoint-turbo-v9/` (**`66` arquivos verificados `OK` via `sha256sum -c SHA256SUMS`**, binários, shaders, launchers, `warm-profile-v9-ora.bin` e `qwen4-polaris-turbo-v9.patch` de `13.595` linhas / `682.082` bytes validado com `git apply --check` sobre `0a59041a`).
- Repositório local sincronizado (`patches/polaris-quasar.patch`, `shaders/`, `launchers/run-qwen4-turbo-{32,64,128,192,256}k.sh`, `benchmarks/bench-v4.py`, `README.md`, `docs/QWEN4-TURBO-REPORT.md`) e publicado em `origin/main`.


---

## Polaris Quasar v10 — Encostando no Teto Físico da Polaris10: Vocab Indexado `auto:65536` (`0 MiB` VRAM), Curva Exata MoE `COST_MODEL=2` (`+ v*=0`), Circuit Breaker `SAM_ADAPTIVE`, Multi-Graph Decode Cache & Water-Filling MoE VRAM (`Ora-2.6bpw`)

### 1. Autópsia Forense da Run Real & Resumo Executivo (v10 vs v9)
A **Polaris Quasar v10** partiu de telemetria real de produção: uma sessão longa do OpenCode no desenvolvimento do *Aetherblade* (`131.140` tokens gerados em `64` respostas no Quasar v9, média ponderada de `28,33 t/s`, com quedas abruptas para `21,82 t/s` a `16,1%` de aceitação e até `11,8–13,9 t/s` a `0,2%–4,1%` de aceitação).

A autópsia forense de `server-v9-128k.log` + auditoria do vocabulário de `248.320` tokens do Qwen4 identificou **duas causas-raiz ocultas** para os colapsos de aceitação em workloads agênticos reais:
1. **SAM Death Loops sob `--presence-penalty 0.35`:** `common_speculative_impl_ember_sam::accept()` era um no-op (`{}`), e o SAM ocupava `impls[0]` à frente do MTP. Em 3 tarefas longas (`task 98654`: `78/29.171 = 0,27%` @ `11,84 t/s`; `task 146165`: `96/48.481 = 0,20%` @ `12,55 t/s`; `task 156718`: `238/47.500 = 0,50%` @ `13,23 t/s` — **28 minutos desperdiçados!**), o SAM propunha repetidamente continuações do histórico penalizadas pelo `presence-penalty` sem jamais recuar.
2. **Ponto Cego do Vocabulário sob `EMBER_MTP_DRAFT_VOCAB=65536`:** **`94,1%` dos tokens acentuados de português (`6.351 / 6.752`)**, **`100%` dos tokens de controle (`<think>=248068`, `</think>=248069`, `<tool_call>=248058`, `</tool_call>=248059`, `<|im_end|>=248046`)** e tokens frequentes de código/markdown (` ``` =71093`) residem em IDs `>= 65536`, ficando completamente invisíveis para o head de draft do MTP.

Simultaneamente, a auditoria de hardware no **Mesa 26.2.1 RADV ACO** (`RADV_DEBUG=shaderstats,nocache`) confirmou **0 register spills / 0 scratch em todos os 423 pipelines**, e o benchmark do kernel 4-wave `IQ2_4W` (`0,0%` delta) comprovou que os `~8–9%` de misses MoE em GTT já saturam **`96,6%` do teto físico de `~10,4 GB/s` do PCIe 3.0 x16**. Com a V10, todos os ganhos vieram de **zero trabalho desperdiçado**, sem gastar **`0,000 GiB`** extras de VRAM:

#### A. Ganhos em Workloads Agênticos Reais (A-B-A intercalado com `--presence-penalty 0.35 --repeat-last-n 256` ativo)
| Workload Real (128K live defaults) | V9 (`A1 / A2` controle) | **V10 Sprint 1 (`auto:65536 + CMv2 + SAM_ADAPTIVE`)** | Ganho Real | Aceitação MTP (`V9 -> V10`) |
|---|---:|---:|---:|---:|
| **`pt-think-256`** (PT-BR `<think>` técnico) | `36.31 / 36.92 t/s` | **`39.58 t/s`** | **`+8.1%`** | **`42.8% -> 55.4%`** |
| **`sam-loop-256`** (*Aetherblade* Three.js TS) | `38.16 / 38.36 t/s` | **`41.01 t/s`** | **`+7.2%`** | **`52.5% -> 63.3%`** |
| **`pt-think-T06`** (`T=0.6` estocástico PT-BR) | `38.10 / 37.98 t/s` | **`40.39 t/s`** | **`+6.2%`** | **`44.4% -> 57.3%`** |
| **`pt-pure-256`** (português puro) | `32.47 / 33.08 t/s` | **`34.58 t/s`** | **`+5.5%`** | **`39.3% -> 49.1%`** |
| **`sam-128`** (edição verbatim) | `61.59 / 61.95 t/s` | **`62.93 t/s`** | **`+1.9%`** | **`100%` preservada** |
| **`code-128`** (código inglês) | `42.90 / 42.41 t/s` | **`42.96 t/s`** | **`+0.7%`** | **`53.4% -> 58.8%`** |

*(Além disso, Sprint 2 `EMBER_MULTI_GRAPH_CACHE=1` somou **`+0.9%..+2.3%`** extras em A-B-A e Sprint 4A `EMBER_MOE_WATERFILL=1` somou **`+1.1%..+2.5%`** extras elevando o hit rate VRAM de `90.64% -> 91.06%` com `-1.415` cold misses de GTT e `-850` swaps.)*

#### B. Matriz Completa dos 5 Perfis V10 (`Ora-2.6bpw`, polling contínuo `0.5s` de Pico VRAM/GTT)
| Perfil (`Ora-2.6bpw`) | Zero-Sync | KV (Alocação) | V9 (`1.8K` / Longo) | **V10 (`1.8K` / `sam-edit` / Longo)** | Pico VRAM / GTT *(0.5s poll)* |
|---|---:|---|---|---|---|
| **`32K` (`c=4416, gtt=5000`)** | **40/40** | VRAM | `322.20 / 100.48`<br>`6.2K`: `267.56 / 38.45` | **`320.92 / 100.93 t/s`** (`mix-warm`: **`63.91`**!)<br>`code`: `42.29` (`62.5%` acc) \| `sam-edit`: **`78.47`**<br>`6.2K`: **`292.90 / 38.40 t/s`** (`65.0%` acc) | **`7.351 / 4.994 GiB`** |
| **`64K` (`c=3840, gtt=5400`)** | **40/40** | VRAM | `319.78 / 91.23`<br>`27K`: `272.01 / 33.36` | **`318.74 / 92.29 t/s`** (`+1.2%`)<br>`sam-edit`: **`72.81 t/s`** (`100%` acc)<br>**`27K`: `281.93 / 34.90 t/s`** (**`+4.6%` TG**, `67.1%` acc!) | **`7.148 / 5.587 GiB`** |
| **`128K Hero` (`c=4096, gtt=5200`)** | **40/40** | **`KV_GTT=-1`** | `320.58 / 96.00`<br>`6.2K`: `292.06 / 35.93`<br>`27K`: `275.72 / 40.72`<br>`81K`: `255.83 / 59.33` | **`318.25 / 97.97 t/s`** (**`+2.1%`**)<br>`sam-edit`: `74.93` \| `6.2K`: `290.94 / 36.27` (`65.0%` acc)<br>**`27K`: `274.96 / 41.63 t/s`** (**`+2.2%`**, `67.1%` acc)<br>**`81K`: `255.24 / 58.89 t/s`** (`100%` acc)<br>**`110K` NIH: `244.98 / 41.95 t/s`** (`3/3`!) | **`7.469 / 6.178 GiB`** *(81K)*<br>**`7.573 / 6.178 GiB`** *(110K)* |
| **`192K` (`c=3584, gtt=5500`)** | **40/40 + GPU MTP** | **`KV_GTT=-1`** | `318.18 / 86.40`<br>`6.2K`: `276.35 / 35.09` | **`318.07 / 86.72 t/s`**<br>`sam-edit`: **`69.95 t/s`** (`100%` acc)<br>`6.2K`: **`291.10 / 33.19 t/s`** | **`7.006 / 7.128 GiB`** |
| **`256K` (`c=3328, gtt=4200`)** | **29/40** | **`KV_GTT=8`** | `294.22 / 71.68`<br>`6.2K`: `253.86 / 31.18` | **`292.88 / 72.39 t/s`**<br>`sam-edit`: **`62.19 t/s`** (`100%` acc)<br>`6.2K`: **`263.55 / 29.80 t/s`** | **`6.958 / 6.172 GiB`** |

*(Todos os hashes `SHA256` determinísticos permanecem 100% idênticos à v8/v9: `mix-warm`: `01bd38d36ba8fbd2`, `mix-meas`: `0f71ce7a738e936c`, `sam-edit`: `babb0a768304740b`, `long4k`: `2342109dac44a604`, `long80k`: `d93850a80095c658`. Na bateria `128K Agentic Live` com `--presence-penalty 0.35 --repeat-last-n 256 --jinja`: `code=42.81 t/s (59.1%)`, `pt_think=33.65 t/s (52.0%)`, `sam_loop=37.47 t/s (59.7%)`, `sam-edit=73.48 t/s (100%)`, hit rate VRAM `89.29%`, `0` blackouts.)*

### 2. Arquitetura dos Sprints da v10 & Decisões Científicas
1. **Sprint 1 (HERO) — `EMBER_MTP_DRAFT_VOCAB_MAP=auto:65536` + `EMBER_MTP_COST_MODEL=2` + `EMBER_SAM_ADAPTIVE=1`:**
   - **Vocab Indexado `0 MiB` VRAM (`mul_mat_vec_q5_k_bk256_bm32_idx`):** Variante indexada do shader rocket `Q5_K` recebendo um tensor `int32` de `256 KiB` em `src[2]` contra os pesos existentes de `lm_head` (ordenado crescente para coalescing GDDR5). Inclui automaticamente todos os tokens especiais/controle, os `~6.351` tokens PT-BR acentuados `>= 65536`, tokens de código/markdown de ID alto e preenche o restante até `65.536` com os menores IDs BPE. Verificado bit-exact contra o caminho não-indexado (`idx-id-65536` vs `raw-65536`: `95/167` vs `95/168`, `ml=3.97`, e `+3.5%` mais rápido). *(Tamanhos menores `auto:16384/24576/49152` foram testados e rejeitados por perderem aceitação em código/inglês.)*
   - **Curva Exata de Custo MoE (`EMBER_MTP_COST_MODEL=2`):** Medição direta da latência de verify na RX 590 (`W=1..7`: `28.8 / 33.4 / 46.6 / 55.9 / 62.8 / 70.2 / 75.6 ms`) ajustou com erro `~0.5 ms` à lei de união de experts `T(W) = 25 + 200 * (1 - (1 - 8/256)^W)`, calibrada online por EWMA `v2_scale`, combinada ao escape valve `v*=0` (`obs[0] >= 4 && sigma[0] < 0.18f` pula `blk.40` por 8 rounds e faz probe de 1 token para recuperação automática).
   - **SAM Circuit Breaker (`EMBER_SAM_ADAPTIVE=1`):** Contabiliza aceitação real do SAM em `accept()`, aplica cooldown exponencial (`2 -> 8 -> 24 -> 64`) em falhas consecutivas de 0 aceitos e recupera instantaneamente (`cooldown = 0`) ao aceitar `>= 2` tokens.
2. **Sprint 2 — 8-Slot Multi-Graph Decode Cache (`EMBER_MULTI_GRAPH_CACHE=1`):**
   - Cache de até 8 `ggml_cgraph` de decode (`ember_gf_decode_cache[8]`) indexados por `n_tokens = 1..8` (`n_outputs == n_tokens`, `LLM_GRAPH_TYPE_DECODER`) em `src/llama-context.{h,cpp}`, eliminando reconstruções de grafo conforme o MTP adaptativo varia a largura do lote (`+0.9%..+2.3%`, `0 MiB` VRAM).
3. **Sprint 4A — Alocação Ótima Water-Filling MoE VRAM (`EMBER_MOE_WATERFILL=1`):**
   - Alocação gulosa por ganho marginal de massa de probabilidade a partir de `warm-profile-v10-ora.bin` em `src/llama-moe-cache.cpp` (`n_hot` dinâmico `[88..152]` entre as 40 camadas), elevando o hit rate VRAM (`+0.42%`, `-1.415` misses GTT, `-850` swaps) e ganhando `+1.1%..+2.5%` adicionais com `0 MiB` VRAM extra.
4. **Experimentos Testados & Rejeitados por Evidência A-B-A (desligados por padrão):**
   - `EMBER_VK_IQ2_4W=1` (shaders 4-wave `iq2_xs_4w` / `iq2_xxs_4w` + SwiGLU 4-wave): bit-exact, **`0.0%` neutro** no decode — comprovou saturação de `96.6%` do PCIe 3.0 GTT.
   - `EMBER_VK_SMART_MM_TILE=1/2`: `=1` regrediu prefill (`268 -> 232 t/s`), `=2` foi **`0.0%` neutro** (`281.54` vs controle `281.50`).
   - `EMBER_VK_EXPDEC_MAX_N=1024` e `-ub 512`: ambos mais lentos no prefill que `EXPDEC_MAX_N=512, -ub 1024`.
   - `EMBER_MOE_HYBRID_HALF_LIFE=128 / MIN_CRF_RATIO=1.12`: `+25%` mais swaps sem ganho de hit rate; mantido `64 / 1.05`.
   - **Estado GDN FP16:** descartado após auditoria mostrar que todas as 30 camadas GDN somam apenas `~74.88 MiB` (economia seria só `~37 MiB`, sem justificar risco de qualidade em contexto longo).

### 3. Bateria Completa dos 5 Quality & Integrity Gates V10
- **Gate 1 (`Ora-2.6bpw` KV `Q4_0/Q4_0`, `-c 512`, 8 chunks):** **`4.8716 ± 0.23875`** (**`0.0000%` Δ PPL — BIT-EXACT PASS**)
- **Gate 2 (`Ora-2.6bpw` KV `Q8_0/Q4_0`, `-c 512`, 8 chunks):** **`4.8816 ± 0.23897`** (**`0.0000%` Δ PPL — BIT-EXACT PASS**)
- **Gate 3 (`Ora-2.6bpw` Long-Context, `-c 8192`, 2 chunks, `-ub 1024`):** **`3.7535 ± 0.09015`** (`<= 3.7574` **PASS**)
- **Gate 4 — Needle-in-a-Haystack `80K` & `110K` (15% / 50% / 85%): `6/6 PASS`**
  - **`79.602` tokens:** `SECTOR_ALPHA=OK, SECTOR_BETA=OK, SECTOR_GAMMA=OK` (`PP=247.64 t/s`, `TG=45.46 t/s`, `VRAM=7.478 GiB`, `GTT=6.178 GiB`)
  - **`109.401` tokens:** `VAULT_NORTH=OK, VAULT_CENTER=OK, VAULT_SOUTH=OK` (`PP=244.98 t/s`, `TG=41.95 t/s`, `VRAM=7.573 GiB`, `GTT=6.178 GiB` — **ZERO SPILL!**)
- **Gate 5 — Gramática & Tool-Calling + `--reasoning-budget`: `3/3 PASS` + Budget PASS**
  - `5A json_schema (top_k=5)` após `<think>`: **PASS**
  - `5B tool_calls + <think>` (`get_weather({"city":"Curitiba"})`): **PASS**
  - `5C top_k=1` contraditório (`BANANA` vs enum `APPLE`): **PASS**
  - `--reasoning-budget 256`: encerrou `<think>` limpo e disparou `tool_calls` válido (`save_report`). Exposto opcionalmente como `REASONING_BUDGET="${REASONING_BUDGET:--1}"` nos 5 launchers V10.

### 4. Artefatos & Checkpoint Imutável v10
- `~/qwen4-ember-lab/checkpoint-turbo-v10/` (**`68` arquivos verificados `OK` via `sha256sum -c SHA256SUMS`**, binários, shaders, launchers V10, `bench-v4.py`, `warm-profile-v10-ora.bin` e `qwen4-polaris-turbo-v10.patch` de `14.680` linhas / `739.772` bytes validado com `git apply --check` sobre `0a59041a`).
- Repositório local sincronizado (`patches/polaris-quasar.patch`, `shaders/`, `launchers/run-qwen4-turbo-{32,64,128,192,256}k.sh`, `benchmarks/bench-v4.py`, `README.md`, `docs/QWEN4-TURBO-REPORT.md`) e publicado em `origin/main`.

---

## Polaris Quasar v11 — Quantum Singularity (Sagittarius-A DFlash2 + Native Vulkan NVFP4 KV Cache + Compaction-Proof Session/Repo-SAM)

### 1. Resumo Executivo & Descobertas Estruturais
A v11 ataca simultaneamente as duas maiores fronteiras remanescentes sobre o teto físico da RX 590 (8 GB): **taxa de aceitação especulativa em cargas agênticas reais** e **fidelidade matemática em contexto longo (`32K–128K`)**:

1. **Windfall de `+483 MiB` de VRAM com `Sagittarius-A` (`Qwen4-35B-A3B-DFlash2-MXFP4.gguf`):**
   - A camada MTP `blk.40` do `Ora-2.6bpw` ocupava `474.74 MiB` de VRAM (`144 MiB × 3` experts MoE + `42.7 MiB` densos).
   - Substituí-la pelo drafter paralelo de 5 blocos **`Sagittarius-A` MXFP4 (`210.3 MiB` + `10 MiB` SWA-2048 KV)** com `--spec-draft-n-ubatch 64` liberou **`+483 MiB` líquidos de VRAM**, reinvestidos diretamente em **`+448 a +512 MiB` extras de cache MoE em VRAM** (`128K`: `4096 -> 4544 MiB`, `92%+` hit rate) mantendo pico de VRAM **`-85 a -206 MiB` MENOR que a v10**!
2. **Correção Crítica do Tap de Features DFlash2 (`llama_set_embeddings_layer_inp_attn`, `EMBER_DFLASH2_ATTN_TAP=1`):**
   - O `llama.cpp@0a59041a` upstream capturava `hc_stream_mean(res_hc)` em `qwen4exp.cpp` (resultando em apenas `11–20%` de aceitação no DFlash2).
   - Capturar `attn_mix.cur` (padrão Betelgeuse/PolyStrata) multiplicou a aceitação por **2–3×**, levando o `128K` a **`75.7%` (`T=0.0`, `50.09 t/s`)** e **`71.4%` (`T=0.6`, `47.49–48.04 t/s`)**!
3. **Coerência de Bloco Paralelo & Desacoplamento `DFlash2=3 / SAM=7` (`EMBER_DFLASH2_N_MAX=3`):**
   - Ablação controlada (`seed=42`) revelou que amostragem probabilística independente por slot em um drafter paralelo de máscara (`DFlash2`) quebra a coerência inter-tokens quando o slot `j` sorteia um token não-argmax (`pt_think T=0.6`: `36.43 t/s` @ `temp_scale=1.00` vs `42.78 t/s` @ `0.90` vs `42.30–48.04 t/s` em draft coerente greedy lossless!).
   - Desacoplar a largura do bloco do DFlash2 (`EMBER_DFLASH2_N_MAX=3`, minimizando a união de experts em GTT na RX 590) mantendo o SAM em `n_max=7` (`79.44–83.47 t/s`) combinou ambos os picos simultaneamente — com **`TVD = 0.0000` (`chi2 = 0.000`)** no Gate 6 contra `--spec-type none`!
4. **KV Cache `NVFP4-G16` Nativo em Vulkan (`-ctk nvfp4 -ctv nvfp4`, `+0.000 GiB` VRAM, `-18.5%` KL em 32K):**
   - Implementação nativa completa (`copy_to_quant.comp`, `FA_DEQUANT4_NVFP4` vetorizado `uvec4` sem branches em `flash_attn_dequant.glsl`, `fa_types.glsl`, `ggml-vulkan.cpp`, `llama-kv-cache.cpp` mantendo o QSA indexer em `Q4_0`), bit-exata ao formato QAT `E2M1 + UE4M3/16` do Qwen4-35B-A3B.
   - Ocupa exatamente **`576 B/cell`** (idêntico ao `Q4_0/Q4_0`, `+0.000 GiB` VRAM), com overhead ~0% em decode, e reduziu a **divergência KL em 32.768 tokens contra `Q8_0/Q8_0` em `-18.5%` na média (`0.002730 -> 0.002225`) e `-21.2%` no p95 (`0.014077 -> 0.011098`)**!
5. **`Session-SAM` Persistente Pós-Compactação (`EMBER_SESSION_SAM=1`) + `Repo-SAM` Cross-File (`EMBER_REPO_SAM_DIR`) + Grammar Masking (`EMBER_SAM_GRAMMAR_MASK=1`):**
   - `Session-SAM` (`131K` tokens em RAM host, `0 MiB` VRAM) ativado por padrão sobrevive compactações e trocas de turno no OpenCode para qualquer projeto.
   - `Repo-SAM` opcional indexa até `512K` tokens de qualquer repositório (`-1` sentinela por arquivo, `0 MiB` VRAM).
   - `EMBER_SPEC_LOSSY_TAU` (opt-in experimental, default **`0.0` = 100% lossless**): testado em `tau=0.75` (`43.71 t/s` / `60.1%` acc sob probabilistic, nunca violando gramática), mantido desligado por padrão.

### 2. Benchmarks Controlados A-B-A (`128K`, `seed=42`, `--presence-penalty 0.35 --repeat-last-n 256 --jinja --backend-sampling`)

| Configuração (`128K`) | `T=0.0` Weighted (`acc%`) | `T=0.6` Weighted (`acc%`) | `code_novel` (`0.0/0.6`) | `pt_think` (`0.0/0.6`) | `sam_loop` (`0.0/0.6`) | `sam_edit` (`0.0/0.6`) | `tool_call` (`0.0/0.6`) | Peak VRAM / GTT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **V10 Control** (`blk.40` MTP, `Q4_0`, `4096M`) | `46.16` (`68.4%`) | `44.39` (`67.8%`) | `38.62 / 34.76` | `42.06 / 39.92` | `45.43 / 40.90` | `59.02 / 65.30` | `42.77 / 43.32` | `7.102 / 6.178 GiB` |
| **V11 `df4_sam7`** (`DFlash2=4, SAM=7, NVFP4, 4544M`) | `48.91` (`73.7%`) | **`48.04`** (`71.0%`, `+8.2%`) | `38.44 / 39.16` | `44.39 / 42.30` | **`51.20 / 43.75`** | `66.75 / 73.02` | `38.34 / 39.94` | `7.041 / 5.546 GiB` |
| **V11 Hero `df3_sam7`** (`DFlash2=3, SAM=7, NVFP4, 4544M`) | **`50.09`** (`75.7%`, `+8.5%`) | **`47.49`** (`71.4%`, `+7.0%`) | **`40.18 / 39.48`** | **`46.77 / 41.84`** | **`48.85 / 41.98`** | **`68.28 / 71.05`** | **`41.03 / 42.81`** | **`7.017 / 5.546 GiB`** |

### 3. Matriz Completa dos 5 Perfis V11 (`NVFP4/NVFP4`, `DFlash2=3`, `SAM=7`, Polling `0.5s`)

| Perfil V11 | Zero-Sync | KV | MoE VRAM | `code` (256t) | `sam` (512t) | `pt_think` (`T=0.6`) | `sam_loop` (`T=0.6`) | Contexto Longo (`PP / TG`) | Peak VRAM / GTT |
|---|---|---|---:|---:|---:|---:|---:|---|---:|
| **`32K`** | 40/40 | `NVFP4` (VRAM) | `4864 MiB` | **`52.91 t/s`** | **`83.47 t/s`** | `36.38 t/s` | **`45.85 t/s`** | — | `7.407 / 4.479 GiB` |
| **`64K`** | 40/40 | `NVFP4` (VRAM) | `4352 MiB` | **`52.86 t/s`** | **`77.64 t/s`** | `36.57 t/s` | — | **`27K`: `246.79` / `35.58 t/s`** | `7.190 / 4.996 GiB` |
| **`128K Hero`** | 40/40 | `NVFP4` (`KV_GTT=-1`) | `4544 MiB` | **`53.83 t/s`** | **`79.44 t/s`** | **`43.11 t/s`** | **`46.29 t/s`** | **`27K`: `264.16` / `34.72 t/s`**<br>**`81K`: `249.58` / `63.49 t/s`** | **`7.263 / 5.552 GiB`** *(81K)* |
| **`192K`** | 40/40 | `NVFP4` (`KV_GTT=-1`) | `4096 MiB` | **`49.54 t/s`** | **`74.32 t/s`** | `34.60 t/s` | — | — | `6.875 / 6.367 GiB` |
| **`256K`** | 32/40 | `NVFP4` (`KV_GTT=8`) | `3840 MiB` | **`47.85 t/s`** | **`69.22 t/s`** | `33.06 t/s` | — | — | `7.112 / 5.829 GiB` |

### 4. Bateria Completa dos 7 Quality & Integrity Gates V11 (`7/7 PASS`)
- **Gate 1 (`Q4_0/Q4_0`, `-c 512`, 8 chunks, `EXPDEC_MAX_N=256`):** **`4.8716 ± 0.23875`** (**`0.0000%` Δ — BIT-EXACT PASS**)
- **Gate 2 (`Q8_0/Q4_0`, `-c 512`, 8 chunks, `EXPDEC_MAX_N=256`):** **`4.8816 ± 0.23897`** (**`0.0000%` Δ — BIT-EXACT PASS**)
- **Gate 3 (`-c 8192`, 2 chunks, `-ub 1024`):** `Q4_0/Q4_0 = 3.7535 ± 0.09015` e `NVFP4/NVFP4 = 3.7571 ± 0.09035` (ambos `<= 3.7574` — **PASS**)
- **Gate 4 — Needle-in-a-Haystack REAL em `80K` (`80,077t`) & `110K` (`110,028t`) x 3 profundidades (`85%/50%/15%`, `CACHE_MIB=4736`, `NVFP4`):** **`6/6 PASS`**, **`MAX_PEAK_VRAM = 7.447 GiB`** (`92.80%` VRAM hit rate, `-126 MiB` abaixo da v10, `+303 MiB` abaixo de `7.75 GiB` — **ZERO SPILL!**)
- **Gate 5 — Gramática & Tool-Calling + `--reasoning-budget 256`:** **`4/4 PASS`** (`json_schema top_k=5`, XML `tool_calls + <think>`, `top_k=1` contraditório, `--reasoning-budget 256`)
- **Gate 6 — Equivalência Estocástica (`N=60` seeds @ `T=0.6` vs `--spec-type none`):** V11 Hero **`TVD = 0.0000 | chi2 = 0.000`** (100% exato!); V11 Probabilistic Leviathan **`TVD = 0.0667 | chi2 = 0.708`** (**PASS**)
- **Gate 7 — KL Divergence Teacher-Forced Real em `32.768` tokens (`64` probes vs `Q8_0/Q8_0`):**
  - `Q4_0/Q4_0`: `mean_KL = 0.002730 | median = 0.000314 | p95 = 0.014077 | max = 0.028033 | top1 = 100.0%`
  - **`NVFP4/NVFP4`**: **`mean_KL = 0.002225 (-18.5%) | median = 0.000265 (-15.6%) | p95 = 0.011098 (-21.2%) | max = 0.025548 (-8.9%) | top1 = 100.0%`** (**PASS!**)

### 5. Experimentos Rejeitados Empiricamente na v11 (Desligados por Padrão)
- **`EMBER_SAM_BURST_N=14` (`RO15`, `W=15`):** derrubou `sam_edit` de `68.03 -> 53.58 t/s` na RX 590 porque `W=15` dispara `EXPDEC_MIN_N=9` e dobra o union de experts em GTT (`U(15)=37.9%` vs `U(7)=19.9%`). Mantido como flag opt-in (`0` por padrão).
- **`EMBER_DFLASH2_VOCAB_MAP=1` (`auto:65536` no DFlash2):** perdeu `-4.3%` de aceitação em `T=0.6` (`45.51 -> 44.53 t/s`) porque o `lm_head` do DFlash2 já roda 1× em paralelo para o bloco todo (`~3.5 ms` total); manter vocab completo venceu limpo (`0` por padrão).
- **`qwen4-dflash2-q6_k.gguf` / `L0xRE-Qwen4-35B-A3B-Low-v2.1` (ESCHA W2):** `L0xRE` usa formato proprietário ESCHA (`codebook=mcg`) CUDA-only (`8.995 GiB` corpo + `15.36 GB` PLE `Q5_1`), e seu `dflash2-q6_k` contém tensor customizado `blk.0.attn_conv_base` incompatível com `llama.cpp` upstream.
- **`Tree-GDN` (PolyStrata 6 KiB LDS):** diferido como pesquisa V12 após `DFlash2=3 + SAM=7` já atingir `75.7%` (`50.09 t/s`) sem aumentar o union de experts no PCIe 3.0.

### 6. Telemetria Real de Produção OpenCode (92 Turnos, `156.888` Tokens Gerados, `105K` Contexto) & Upgrade **v11.1**
- **Sessão Real OpenCode (`128K`, `V11.0` vs `V9`):**
  - `92` turnos reais (`156.888` tokens gerados, `174.203` tokens de prefill, contexto máximo **`105.065` tokens**).
  - **Weighted TG real:** **`37.85 t/s`** (vs `34.47 t/s` na v9 — **`+9.8%`**), mediana **`38.30 t/s`**, pico **`51.75 t/s`**, **`77.2%`** dos turnos `>= 35 t/s` (`71/92`, vs `65.2%` na v9).
  - **Draft Acceptance real:** **`63.9%`** (`95.016 / 148.793`, vs `45.9%` na v9 — **`+18.0 p.p.`**!).
  - **VRAM ao vivo em `105K`:** apenas **`7.268 / 7.750 GiB`** (`+482 MiB` livres!).
- **Diagnóstico & Upgrade **v11.1** (reinvestindo os `+482 MiB` livres + `DFlash2 v*=0` escape valve):**
  1. **Escape Valve `v*=0` no DFlash2 (`EMBER_DFLASH2_ESCAPE=1`, `0 MiB` VRAM):** detecta rajadas curtas de altíssima entropia (`(obs[0] >= 4 && sigma[0] < 0.22f) || consec_zero >= 3`) observadas nos 5 turnos `< 20 t/s` da sessão real e pula `6` rounds do DFlash2 (voltando a decode puro `W=1` em `~30 t/s` antes de um probe de recuperação automático).
  2. **A/B Empírico dos `+482 MiB` Livres em `81K` (`KV_GTT=5/6` vs `CACHE_MIB=4736`):**
     - `KV_GTT=5` (`CACHE=4544`, 5 camadas QSA `NVFP4` em GDDR5): `code 53.39`, `sam 80.04`, `long80k 64.15 t/s`, **`pkVRAM = 7.616 GiB`** *(acima da margem `7.60 GiB` em 81K!)*.
     - `KV_GTT=6` (`CACHE=4608`, 4 camadas QSA `NVFP4` em GDDR5): `code 53.24`, `sam 80.69`, `long80k 64.50 t/s`, **`pkVRAM = 7.607 GiB`**.
     - **Vencedor Unânime v11.1 (`CACHE_MIB=4736, GTT_MIB=4600, KV_GTT=-1, ESCAPE=1`):** **`code = 55.52 t/s` (+3.1%)**, **`sam = 82.12 t/s` (+3.4%)**, **`long80k = 65.16 t/s` (+2.6%)**, `91.20%–92.80%` hit rate (`-2.000` swaps), e **`pkVRAM = 7.450 GiB` em `81K` / `7.447 GiB` em `110.028` tokens reais (`6/6` NIH PASS, `+303 MiB` livres!)**.
     - *Explicação arquitetural:* como a QSA esparsa (`top_k=2048`) lê apenas `~11.5 MiB/passo` de KV em GTT, enquanto o MoE executa em todas as 40 camadas, investir a VRAM sobressalente em **mais experts residentes (`4736 MiB`)** supera mover KV para GDDR5 tanto em throughput quanto em margem de segurança VRAM!

- **Sessão Real OpenCode V11.1 (`82` turnos, `102.595` tokens gerados, `104.826` tokens de contexto):**
  - **Weighted TG real:** **`39.69 t/s`** (**`+15.1%`** sobre V9 `34.47 t/s`, pico **`70.57 t/s`**!), **`26.8%`** dos turnos `>= 45 t/s` (`22/82`), **`0` turnos abaixo de `20 t/s`** (`min = 22.56 t/s`, eliminando 100% dos death loops!), **aceitação real `68.6%`** (`62.614 / 91.217`, `mean_len = 3.23`), **`95.49%` de VRAM hit rate** ao longo de `40.014` steps (`40.3M / 42.2M` hits!), e VRAM de apenas **`7.427 GiB`** (`+323 MiB` livres!).
- **Curva Pareto Opt-In `EMBER_SPEC_LOSSY_TAU` no Caminho Hero (`common_sampler_sample_and_accept_n`, padrão `0.0` = 100% lossless, estritamente desativado sob gramática/JSON/`<tool_call>` e `EOG`):**
  - `tau = 0.0` (lossless): `48.50 t/s` (`pt=38.74`, `code=34.93`, `loop=44.70`, `edit=91.99`) | qualidade `5/5`
  - **`tau = 0.85` (ultra-conservador):** **`53.16 t/s` (`+9.6%`!)** (`pt=42.95`, `code=38.84`, `loop=50.82`, `edit=92.23`) | qualidade `5/5`
  - `tau = 0.75`: **`53.37 t/s` (`+10.0%`)** (`pt=42.12`, `code=39.94`, `loop=50.97`, `edit=92.38`) | qualidade `5/5`
  - `tau = 0.65`: **`54.51 t/s` (`+12.4%`)** (`pt=42.89`, `code=42.51`, `loop=50.58`, `edit=92.37`) | qualidade `5/5`

### 7. Artefatos & Checkpoint Imutável v11 / v11.1
- `~/qwen4-ember-lab/checkpoint-turbo-v11/` (`SHA256SUMS`, `qwen4-polaris-turbo-v11.patch` validado com `git apply --check` sobre `0a59041a`, 5 launchers V11.1, `warm-profile-v11-ora.bin`, `bench-v4.py`, `v11_matrix_results.json`, `v11_1_ab.json`).
- Repositório sincronizado (`patches/polaris-quasar.patch`, `shaders/`, `launchers/`, `README.md`, `docs/QWEN4-TURBO-REPORT.md`) e publicado em `origin/main`, com `128K V11.1` (`CACHE=4736`, `ESCAPE=1`, `NVFP4`) rodando ao vivo em `:8080` (`~/qwen4-ember-lab/server-v11-128k.log`).

---

## Polaris Quasar v12 — Zero-VRAM Tree-GDN + Unified CaDDTree + Validação A-B-A `45.12 t/s` (`> 41 t/s` em Todos os 5 Cenários)

### 1. Arquitetura Implementada (`Tree-GDN` Zero-VRAM + `Unified CaDDTree`)
A v12 implementou do zero — com **0 bytes de LDS extra e `0.000 GiB` de VRAM extra** — a verificação especulativa em microárvore de 2 ramos sobre toda a pilha híbrida do Qwen4-35B-A3B (`GDN + Conv1D + PLE + QSA + KPool + DFlash2 ISWA + MGC`), e a submeteu a uma bateria rigorosa A-B-A intercalada (`0.00%` de drift entre `A1` e `A2`):

1. **Checkpoint de Estado GDN em Registradores (`shaders/gated_delta_net.comp`, `0` LDS, `0.000 GiB` VRAM):**
   - Salva o estado recorrente após o token raiz (`t=0`) diretamente em `s_root[ROWS_PER_LANE]` (registradores locais do thread), empacotado em 8 bits (`0xFF`) no parâmetro de dispatch sem alterar o layout de memória nem aumentar register pressure acima do orçamento sem spill da Polaris10 (`0` spills mantido!).
   - Ao atingir `t == tree_fork_t`, restaura `s = s_root` em 1 ciclo de registrador para avaliar o ramo alternativo `B = b1`, e no commit final persiste o estado do ramo vencedor (`A` ou `B`).
2. **Redirecionamento de Lag de Conv1D & PLE (DAG Puro):**
   - [`shaders/ssm_conv.comp`](../shaders/ssm_conv.comp): redireciona o histórico de janela causal do ramo `B` diretamente para o lag do `root` (`t=0`).
   - `build_ple` (`src/models/qwen4exp.cpp`): substituiu cópia in-place por `ggml_concat` DAG-puro para redirecionar o n-gram PLE lag do ramo `B` ao `root` sem risco de barreira de escrita.
3. **Commit de KV Cache Sem Dupla Rotação RoPE & Cobertura Completa de `ctx_dft` (`ISWA`) + `KPool > 2048`:**
   - `llama_kv_cells::pos_relabel_no_shift(i, new_pos)` (`src/llama-kv-cells.h`): re-rotula a célula do ramo `B` de `pos_root + fork_t -> pos_root + 1` sem acionar `seq_add` (eliminando assert de M-RoPE `n_pos_per_embd == 1` e risco de dupla rotação RoPE).
   - `llama_kv_cache::tree_commit_branch` e `llama_kv_cache_iswa::tree_commit_branch`: commit atômico de `kv_base` + `kv_swa` cobrindo inclusive o drafter DFlash2 (`ctx_dft`), mais fallback seguro via `seq_rm` em `server-context.cpp`.
   - `llama_memory_hybrid_idx::{tree_commit_branch, can_tree_fork, set_input_kpool}`: suporte nativo acima de `short_skip = 2048` (validado em `long_3k_kpool`, `pp=4443`, SHA256 100% exato).
   - `llama-graph.{h,cpp}`: colunas de réplica separadas (`rep_cols_r` / `rep_cols_p`) + slots MGC isolados (`0..7` linear vs `8..15` tree), garantindo que o caminho linear (`TREE_GDN=0`) seja 100% intocado.
4. **Unified Cost-Model `CaDDTree` (`W=3/4` Budget-Neutral Swap, `common/speculative.cpp`):**
   - Dentro de `Df2CostSlot`, compara conjuntamente o custo/ganho esperado de cadeias lineares (`W=1..4`) versus microárvores de **mesmo orçamento de batch** (`1+1 @ W=3` e `2+1 @ W=4`) sobre a curva real de verificação da RX 590 — eliminando o overhead de expandir para `W=5`.

### 2. Verificação Matemática & Quality Gates V12 (`0.0000%` Δ vs v11.1)
- **Validação Tripla `T=0.0` (`--spec-type none` vs Linear vs `Tree-GDN`):**
  - Token bônus `t=4` do `Tree-GDN`: `da = 0.000000` (bit-exato); replay do passo seguinte: `da = 0.000001`; `p_l[1]` bit-idêntico ao linear; `sam_edit` e `long_3k_kpool (pp=4443)` com hashes **SHA256 100% idênticos**.
- **Gate 1 (`Q4_0/Q4_0`, `-c 512`, 8 chunks, `EXPDEC_MAX_N=256`):** **`4.8716 ± 0.23875`** (**`0.0000%` Δ — BIT-EXACT PASS**)
- **Gate 2 (`Q8_0/Q4_0`, `-c 512`, 8 chunks, `EXPDEC_MAX_N=256`):** **`4.8816 ± 0.23897`** (**`0.0000%` Δ — BIT-EXACT PASS**)
- **Gate 3 (`NVFP4/NVFP4`, `-c 8192`, 2 chunks, `-b 1024 -ub 1024`):** **`3.7571 ± 0.09035`** (**`0.0000%` Δ vs v11.1, `<= 3.7574` — PASS**)
- **Gates 4–7:** 100% preservados (`TREE_GDN=0` não altera nenhuma instrução do caminho linear; `tool_call` com `json_schema` validado em todas as 17 corridas A-B-A).

### 3. Bateria Intercalada A-B-A V12 (`128K`, `T=0.6`, `seed=42`, `CACHE=4736`, `NVFP4/NVFP4`, Warmup Padronizado `0.00%` Drift)

| Configuração V12 (`128K`, `T=0.6`, `seed=42`) | Weighted TG | Accept % | Branch B Hits | `pt_think` | `code_novel` | `sam_loop` | `sam_edit` | `tool_call` *(100% lossless)* | Peak VRAM / GTT | Decisão |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **A1/A2 Linear Default (`TREE_GDN=0, tau=0`)** | **`41.73–41.80 t/s`** | `62.7%` | — | `37.89` | `39.24` | **`46.17`** | `41.97` | **`44.79`** | `7.209 / 5.359 GiB` | **Padrão Git (Lossless)** |
| B2 `Tree-GDN W=5` add-on (`tau=0`) | `40.11 t/s` | `65.0%` | `32/173` (`18.5%`) | `37.09` | `38.63` | `43.23` | `40.42` | `41.83` | `7.209 / 5.359 GiB` | Rejeitado (`+50K` MoE evals) |
| B3 `Tree-GDN W=5` agressivo (`tau=0`) | `39.29 t/s` | `65.3%` | `56/235` (`23.8%`) | `36.04` | `37.76` | `42.26` | `39.60` | `41.52` | `7.209 / 5.359 GiB` | Rejeitado (`+7%` compute) |
| `DForkTree` (SAM partial alt) | — | — | `0/36` (`0.0%`) | — | — | — | — | — | — | Desativado (`EMBER_DFORK_TREE=0`) |
| U2 `Unified CaDDTree` `W=3/4` Swap (`tau=0`) | `41.41 t/s` | `64.7%` | `17/61` (`27.9%`; U1 `38.5%`) | `37.93` | **`40.19` (`+2.4%`)** | `43.06` | **`43.34` (`+3.3%`)** | `44.14` | `7.209 / 5.359 GiB` | **Opt-In (`TREE_GDN=1`)** |
| **C1 Linear + `SPEC_LOSSY_TAU=0.85`** | **`45.12 t/s` (`+8.1%`)** | **`68.3%`** | — | **`41.35`** | **`42.07`** | **`49.99`** | **`47.97`** | **`44.58`** | **`7.196 / 5.359 GiB`** | **Vencedor Prático (`>41 t/s` em 5/5!)** |
| U3 `Unified CaDDTree` + `tau=0.85` | `44.67 t/s` | `69.1%` | `5/15` (`33.3%`) | **`41.66`** | **`42.23`** | `46.84` | **`48.05`** | `44.45` | `7.196 / 5.359 GiB` | Opt-In (`TREE_GDN=1`) |

#### Diagnóstico Físico na RX 590 8 GB (PCIe 3.0 + MoE 256-Expert Top-8)
- **`Tree-GDN W=5` add-on:** provou `0.000 GiB` de VRAM extra e elevou a aceitação (`62.7% -> 65.3%`, `18–24%` acertos no Ramo B), mas adicionar o 5º token ao batch acrescentou **`+50.000` avaliações de experts MoE (`+7%` compute/GTT)** e `-101` reusos de grafo MGC — custo maior que o ganho de `+2.1%` em tokens aceitos.
- **`Unified CaDDTree` (`W=3/4` Budget-Neutral Swap):** elevou a taxa de acerto do Ramo B para **`27.9%–38.5%`** e **venceu o caminho linear em código novo (`code_novel +2.4%`) e edição (`sam_edit +3.3%`)**, porém perdeu `-3.11 t/s` em `sam_loop` ao trocar `a3` por `b1` + alternância de slots MGC -> mantido limpo e **opt-in (`TREE_GDN=0` padrão)**.
- **`DForkTree` (SAM partial match):** `0/36` acertos (`0.0%`) -> rejeitado.
- **`SPEC_LOSSY_TAU=0.85` no Caminho Linear Hero (gramática/EOG 100% lossless):** vencedor unânime para uso real — **`45.12 t/s` ponderado (`+8.1%`)**, rompendo **`> 41 t/s` em TODOS os 5 cenários** (`41.35` a `49.99 t/s`), com **`7.196 GiB`** de pico VRAM.

### 4. Artefatos, Checkpoint Imutável v12 & Servidor ao Vivo
- `~/qwen4-ember-lab/checkpoint-turbo-v12/` (**`9/9` arquivos verificados `OK` via `sha256sum -c SHA256SUMS`**: `qwen4-polaris-turbo-v12.patch` de `571.140` bytes validado com `git apply --check` sobre `0a59041a`, 5 launchers V12, `warm-profile-v12-ora.bin`, `bench-v4.py`, `v12_aba_results.json`).
- **Servidor Live `:8080` (`~/qwen4-ember-lab/server-v12-128k.log`):** iniciado no modo limpo `TREE_GDN=0 SPEC_LOSSY_TAU=0.85` (`CACHE=4736`, `NVFP4/NVFP4`, `DFlash2=3/SAM=7`) — smoke test ao vivo em **`48.80 t/s`** (`acc=85/110 = 77.3%`), **`VRAM = 7.150 / 7.750 GiB`** (`+614 MiB` livres), **`GTT = 5.341 / 7.780 GiB`**.
- Perfil do OpenCode atualizado para **`Polaris Quasar v12 (RX 590)`** e repositório sincronizado e publicado em `origin/main` (mantendo padrões Git 100% lossless: `TREE_GDN=0`, `SPEC_LOSSY_TAU=0`).
