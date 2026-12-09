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

> Blueprint completo da **Polaris Quasar v5** (metas **`65–75+ t/s` TG em 32K/64K**, **`54–60 t/s` em MTP2 steady**, **`330–365+ t/s` PP**, preservando `0,00%` Δ PPL) documentado em [`docs/HANDOFF-V5.md`](HANDOFF-V5.md).
