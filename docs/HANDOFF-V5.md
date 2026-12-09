# Polaris Quasar v5 — Auditoria de Roofline & Arquitetura Audaciosa

> **Baseline de entrada:** Polaris Quasar v4 (`commit df9c17d`, `checkpoint-turbo-v4`, `OPT_V1` em Btrfs, `0.00%` Δ PPL vs v3, 100% bit-exato).
> **Hardware alvo:** AMD Radeon RX 590 8 GB (Polaris10 / gfx803, `SCLK 1545 MHz`, `MCLK 2000 MHz`, `VRAM 7.75 GiB`, `GTT 7.78 GiB`, `PCIe 3.0 x16`) + Intel Core i7-7700 (4c/8t, 4.2 GHz) + 16 GB DDR4 + CachyOS Linux.

---

## 1. Onde Estamos Hoje (% do Teto Físico do Hardware)

### 1.1 Tetos Físicos Medidos & Datasheet da RX 590 8 GB
| Recurso | Teto Teórico (Datasheet) | Teto Efetivo Real (Medido Polaris10) | Alcançado na v4 | Aproveitamento Efetivo |
|---|---:|---:|---:|---:|
| **GDDR5 VRAM Bandwidth** (`2000 MHz × 256-bit`) | `256.0 GB/s` | `~218.0 GB/s` *(~85%)* | **`194.7 GB/s`** *(LM Head Q4_K `n=1`)* | **89.3%** *(76.1% teo.)* |
| **PCIe 3.0 x16 GTT Read** (`8.0 GT/s × 16`) | `15.75 GB/s` | `10.45 GB/s` *(SDMA max)* | **`10.40 GB/s`** *(shader GTT direto)* | **99.5%** *(66.0% teo.)* |
| **FP32 Compute** (`36 CU × 64 ALU × 2 × 1.545 GHz`) | `7.12 TFLOPS` | `~4.20 TFLOPS` *(dequant+GEMM)* | **`3.97 TFLOPS`** *(`iq4_xs` prefill)* | **94.5%** *(55.8% teo.)* |
| **Prefill MoE / `hc_down_inject` Compute** | `7.12 TFLOPS` | `~4.20 TFLOPS` | **`1.30–2.06 TFLOPS`** | **31%–49%** *(18%–29% teo.)* |

### 1.2 Inventário Exato de Bytes Ativos da `OPT_V1` (Extraído do Header GGUF)
- **Trunk Denso GPU (`40L` + `output.weight`):** **`1.479,08 MiB` (`1,551 GB`)** por passe
  - `attn`: `650,65 MiB` (`Q5_K 286`, `IQ4_XS 178.5`, `Q4_K 108`, **`BF16 65.0`**, `Q6_K 13.1`)
  - `output.weight` (`248.320 × 2048` Q4_K): **`272,81 MiB`**
  - `hc_*`: `191,94 MiB` (`Q4_K 181.4`, `BF16 8.0`, `F32 2.5`)
  - `ssm/gdn`: `175,71 MiB` (`Q5_K 88.0`, `Q6_K 45.9`, `IQ4_XS 17.0`, `Q4_K 13.5`, `BF16 7.5`)
  - `routers` (`ffn_gate_inp` F32): `80,00 MiB`
  - `shexp` (`Q4_K`): `67,81 MiB` | `norms/other`: `40,16 MiB`
- **Trunk MoE Ativo (`k=8` em 40 camadas):** **`360,88 MiB` (`0,378 GB`)** por token (`IQ3_S 226.9`, `IQ2_S 56.4`, `IQ3_XXS 30.6`, `IQ2_XXS 22.7`, `IQ2_XS 20.8`, `IQ1_M 3.5`)
- **Draft `blk.40` GPU:** **`45,74 MiB`** (`dense 32.24` + `k=8 MoE 13.50`) **+ `output.weight` (`272,81 MiB`) = `318,55 MiB` (`0,334 GB`) POR TOKEN RASCUNHADO**!

### 1.3 Tabela de Roofline End-to-End (32K `OPT_V1`)
| Regime | Medido v4 | Teto Físico Efetivo *(218 GB/s + 10.4 GB/s / 4.2 TFLOPS)* | Teto Teórico *(256 GB/s / 7.12 TFLOPS)* | **% do Teto Efetivo** | **% do Teto Teórico** | Margem Real de Ganho |
|---|---:|---:|---:|---:|---:|---|
| **Decode Puro (`n=1`, sem MTP)** | `~31.5 t/s` *(29.32 c/ perf)* | `79.2 t/s` (`12.6 ms`) | `88.2 t/s` (`11.3 ms`) | **39.8%** | **35.7%** | `+15–20 t/s` (elementwise + host) |
| **Decode Steady (`MTP2`, `mean=2.95`)** | **`46.99 t/s`** | `102.9 t/s` (`28.7 ms/3t`) | `111.4 t/s` (`26.5 ms/3t`) | **45.7%** | **42.2%** | **`+8–12 t/s`** → `55–59 t/s` |
| **Decode Pico (`MTP5`, `mean=6.00`)** | **`51.89 t/s`** (`115.6 ms/6t`) | `109.7 t/s` *(sem dedup)* / **`137.8 t/s`** *(c/ dedup)* / **`158.9 t/s`** *(c/ shortlist)* | `117.2 t/s` *(sem dedup)* | **47.3%** *(37.7% c/ dedup)* | **44.3%** | **`+15–25 t/s`** → **`67–77 t/s`** |
| **Prefill `1836t` (`MTP5` / `NO-MTP`)** | **`277.9` / `291.3 t/s`** | `420 t/s` *(aditivo)* / `622 t/s` *(overlap)* | `1055 t/s` *(compute)* | **66.1% / 69.3%** | **26.3% / 27.6%** | **`+55–85 t/s`** → **`335–365 t/s`** |

---

## 2. Raio-X Empírico dos 5 Grandes Gargalos Remanescentes (`GGML_VK_PERF_LOGGER=1`)

Decomposição exata da execução `v4 32K MTP5` (`mix-meas2`, 128 tokens: `Wall real = 2426 ms`, `GPU = 2057 ms [84.8%]`, `Host+CPU+Submit+PLE = 369 ms [15.2%]`):

### Gargalo #1 — O Cliff de `4.05×–4.87×` em `MUL_MAT_VEC` com `NUM_COLS = 6` (`~423 ms` / `17.4%` do Wall!)
Na Polaris10 (GCN 4, 256 VGPRs/SIMD), `mul_mat_vec_max_cols = 8` aciona `NUM_COLS = 6` na verificação do `MTP5`. Porém, `#if NUM_COLS <= 4` desativa o hoisting de `B` e `temp[6][NUM_ROWS]` + unroll estouram os VGPRs causando **register spilling direto para VRAM scratch**:

| Kernel Denso | Tamanho | `n=1` (BW) | `n=6` (Atual v4) | Razão `n=6 / n=1` | Ideal `n=6` (~1.25×) | Desperdício / 128t |
|---|---:|---:|---:|---:|---:|---:|
| `LM Head q4_K (248320×2048)` | `272.81 MiB` | `1469 us` (`194.7 GB/s`) | **`5946 us`** (`48 GB/s`!) | **`4.05×`** | `~1840 us` | **`~85 ms`** |
| `Dense iq4_xs (12288 & 8192×2048)` | `12.75 MiB` | `93.6 us` (`142.8 GB/s`) | **`455.7 us`** (`29 GB/s`!) | **`4.87×`** | `~120 us` | **`~98 ms`** |
| `Dense q4_K hc_up (8192×256)` | `1.12 MiB` | `10.1 us` (`116.8 GB/s`) | **`47.3 us`** (`25 GB/s`!) | **`4.68×`** | `~13 us` | **`~60 ms`** |
| `Dense q5_K (12288 & 2048×4096)` | `16.5 / 5.5 MiB` | `107.4 / 42.7 us` | **`317.8 / 118.6 us`** | **`2.96× / 2.78×`** | `~135 / 54 us` | **`~85 ms`** |
| `Dense q4_K (12288 / 260×8192 / 512)` | vários | `77.9 / 17.8 / 8.2 us` | **`301 / 46.8 / 22.3 us`** | **`2.63×–3.87×`** | ~1.25× | **`~95 ms`** |

**Total desperdiçado só pelo cliff `n=6`:** **`~423 ms` em `2426 ms`** — corrigir isso sozinho equivale a saltar **`51.9 → ~63–64 t/s`** em 32K MTP5!

### Gargalo #2 — `MUL_MAT_ID` Sem Deduplicação de Experts no Batch `n=6` + 10 Camadas Não-`IQ3_S` Não Fundidas (`592 ms` GPU = `28.8%` GPU!)
- Em `batch=6`, `ggml-vulkan.cpp` dispara 6 loops independentes (`expert_i1 = 0..5`): `IQ3_S Fused` sobe de `97.2 us (n=1)` para **`471.5 us (batch=6)` (`4.85×`)**, e qualquer expert frio em GTT (`10.4 GB/s`) selecionado por múltiplos tokens dos 6 é lido **N vezes pelo PCIe 3.0 x16**!
- Além disso, as 10 camadas `IQ2_S / IQ3_XXS / IQ2_XXS / IQ2_XS / IQ1_M` (`212.6 ms` = `10.3%` GPU) ainda executam `gate`, `up` e `SwiGLU` em 3 kernels separados.

### Gargalo #3 — Draft `MTP5` Pagando `5× 248.320` Vocab + `104 MB` D2H PCIe + `105×` CPU Softmax (`~320 ms` Wall!)
- Cada um dos 5 tokens rascunhados em `blk.40` executa `LM Head Q4_K (248320×2048)` (`1.48 ms` × `108` = **`159.9 ms` GPU**), transfere **`993 KB` de logits F32** da VRAM para a CPU (`105 × 993 KB = 104 MB` PCIe D2H!) e executa `softmax + argmax` sobre `248.320` elementos na CPU i7-7700 (`~150–180 ms` Host)!
- A verificação target continua 100% intocada em `output.weight Q4_K` — **qualquer aceleração no draft preserva `0.00%` Δ PPL e 100% de fidelidade de distribuição** (rejection sampling exato!).

### Gargalo #4 — Tempestade de Micro-Dispatches Elementwise (`273 ms` em MTP5 / `980 ms` em `n=1`!)
- Em `n=1`, `49.280` `ADD`, `29.824` `SCALE`, `12.928` `CPY` e `10.670` `RMS_NORM_MUL` somam **`980 ms` (`28.1%` da GPU)**; mesmo amortizado em `MTP5`, ainda consome **`273 ms` (`13.3%` da GPU)**.

### Gargalo #5 — Prefill (`6606 ms` MTP5 / `6302 ms` NO-MTP)
- **`MUL_MAT_ID` prefill (`1850 ms` = `34.1%` GPU)** rodando a apenas `1.87–2.06 TFLOPS` (`26–29%` do teto FP32) + **`sched_copy_experts` síncrono/CPU** dentro dos `1241 ms` (`18.6%`) de overhead Host!
- **`MUL_MAT q4_K m=260 k=8192` (`hc_down_inject`, `387 ms` = `7.1%` GPU)** rodando a apenas **`1.30 TFLOPS` (`18.2%` do teto)** por falta de Split-K (`m=260` ocupa só ~4 tiles nos 36 CUs!).
- **Prefill de `blk.40` (`+363 ms` = `-16 t/s`)** executado no caminho crítico sobre todos os tokens do prompt.

---

## 3. A Audaciosa Arquitetura **Polaris Quasar v5** (6 Frentes Cirúrgicas)

| Frente | Otimização | Impacto Alvo (128t / 1836t) | Δ PPL | Complexidade / Risco |
|---|---|---|---:|---|
| **V5-1 (P0 — Maior ROI)** | **Kernels `MUL_MAT_VEC` `n=5..8` com Staging de `B` em LDS + `NUM_ROWS=1` (Zero VGPR Spill)** para `q4_K`, `q5_K`, `iq4_xs`, `q6_K` + `hwk2` | **`-350 a -420 ms`** em decode `MTP5` (**`+10 a +14 t/s`**) | **`0.00%`** | Média / Baixo (100% bit-exato) |
| **V5-2 (P0 — Breakthrough MoE)** | **Hybrid GTT-Aware Batched/Deduplicated `MUL_MAT_ID` (`n=2..8`) + Fused `gate+up+SwiGLU` para `IQ2_S/IQ3_XXS/IQ2_XXS/IQ2_XS/IQ1_M`** | **`-180 a -260 ms`** em decode `MTP5`, **`-60 a -90 ms`** em `MTP2`, enorme ganho em **64K–256K** | **`0.00%`** | Alta / Médio |
| **V5-3 (P1 — Draft Zero-Copy)** | **GPU-Side Argmax + Top-1 Softmax Prob para Draft `blk.40` (8 bytes D2H vs `993 KB`!) + Draft-Only LM Head `IQ3_S` / Vocab Shortlist** | **`-180 a -250 ms`** em decode `MTP5` (**`+6 a +10 t/s`**) + reduz latência `MTP2` | **`0.00%`** *(target intocada)* | Média / Baixo |
| **V5-4 (P1 — Prefill Rocket)** | **Split-K `MUL_MAT` para `m<=512, k>=4096` (`hc_down_inject` `1.3→3.5 TFLOPS`) + Prefill Direct Hybrid-GTT `MUL_MAT_ID` (elimina `sched_copy_experts` em prefill!) + Async/Lazy `blk.40` prefill** | **`+55 a +85 t/s` em Prefill** (`278 → 335–365 t/s`) | **`0.00%`** | Média-Alta / Médio |
| **V5-5 (P2 — Dispatch Killer)** | **Megakernel Fusion para Hyper-Connections (`DSV4_HC_PRE/POST + RMS_NORM + ADD + SCALE`) & Residual Chains** | **`-90 a -140 ms`** em `MTP5`, **`-350 ms`** em `n=1` | **`0.00%`** | Média / Baixo |
| **V5-6 (P2 — Speculative Turbo)** | **Árvore / `MTP7–8` com Early-Stop Dinâmico + Calibração de `p_min` (habilitado pelos ganhos V5-1 + V5-2 + V5-3!)** | Empurra pico 32K/64K acima de **`70–80+ t/s`** em código/texto estruturado | **`0.00%`** | Baixa / Baixo |

---

## 4. Metas Audaciosas da Polaris Quasar v5 (Mantendo `0.00%` Δ PPL e `32K–256K`)

| Perfil (`OPT_V1`, RX 590 8 GB) | v3 | v4 (Atual) | **Meta Realista v5** | **Meta Audaciosa v5** | % Teto Efetivo na v5 |
|---|---:|---:|---:|---:|---:|
| **32K Pico (`MTP5/7`)** | `48.58 t/s` | `51.89 t/s` | **`65–70 t/s`** | **`75–82 t/s`** | **~60%–68%** |
| **32K Steady (`MTP2`)** | `41.32 t/s` | `46.99 t/s` | **`54–58 t/s`** | **`60–64 t/s`** | **~55%–62%** |
| **64K Diário (`40/40` Zero-Sync)** | `47.31 t/s` | `49.34 t/s` | **`62–66 t/s`** | **`70–75 t/s`** | **~58%–65%** |
| **128K Agêntico** | `34.95 t/s` | `41.85 t/s` | **`50–55 t/s`** | **`58–62 t/s`** | — |
| **256K Máximo** | `24.18 t/s` | `28.88 t/s` | **`34–38 t/s`** | **`40+ t/s`** | — |
| **Prefill `1836t`** | `244–265 t/s` | `278–291 t/s` | **`330–355 t/s`** | **`370–400 t/s`** | **~80%–90%** |
| **Qualidade (`llama-perplexity`)** | `4.6932` / `4.7630` | `4.6932` / `4.7630` | **`4.6932` / `4.7630`** (`0.00%`) | **`4.6932` / `4.7630`** (`0.00%`) | Gate rígido |

---

## 5. Ordem de Ataque Recomendada para a Sessão V5

1. **Quick Nuclear Win (Dia 1 — V5-1):** Implementar `shared float b_lds[...]` + `NUM_ROWS=1` para `NUM_COLS = 5..8` em `mul_mat_vec_{q4_k,q5_k,iq4_xs,q6_k}.comp` (e checar `LM Head` `n=6` via `GGML_VK_PERF_LOGGER=1`: alvo `5.95 ms → <2.0 ms`, `iq4_xs n=6`: `455 us → <130 us`). Expectativa imediata: **`32K MTP5` rompe `60–64 t/s` na primeira hora!**
2. **Draft Zero-Copy (Dia 1–2 — V5-3):** Adicionar shader `argmax_softmax_prob` na GPU para o loop de draft `draft-mtp` (8 bytes D2H em vez de `993 KB` × 5 + eliminar `105×` CPU softmax de `248.320` floats). Testar `draft-only` LM Head `IQ3_S` ou shortlist dinâmico (`0.00%` Δ PPL!).
3. **Deduplicação MoE `batch=2..8` + SwiGLU IQ2/IQ3XXS (Dia 2 — V5-2):** Estender `mul_mat_vec_id_iq3_s_swiglu.comp` para aceitar até `8` tokens agrupados por expert único (VRAM + GTT frio lido 1× por expert único!) e adicionar variante fundida para `IQ2_S` (`1804 MiB`) e `IQ3_XXS` (`980 MiB`).
4. **Prefill Rocket (Dia 3 — V5-4):** Split-K `q4_K` para `hc_down_inject` (`m=260, k=8192`), leitura direta Hybrid GTT em prefill (eliminando `sched_copy_experts`), e otimização do prefill de `blk.40`.
5. **Elementwise Fusion & `MTP7` Retune (Dia 3 — V5-5 & V5-6):** Fundir cadeias `ADD/SCALE/RMS_NORM/HC` e recalibrar `MTP5/MTP7` + `p_min` sobre a engine V5.

### Invariantes Obrigatórios (Nunca Quebrar)
- Tiel produção (`~/bin/tiel-agentic`, `~/llama.cpp`, `~/models/Tiel`) e modelos originais (`/mnt/windows-d/qwen4-ember-models/ISTA-IQ3_XXS/`) 100% intocados.
- Contextos `32K / 64K / 128K / 192K / 256K` todos operacionais sem OOM e dentro de `7.75 GiB` VRAM / `7.78 GiB` GTT.
- Gate de PPL (`4.6932` Q8/Q4 e `4.7630` Q4/Q4) e hashes determinísticos verificados a cada frente.
- Backup/checkpoint imutável `~/qwen4-ember-lab/checkpoint-turbo-v5/` com `SHA256SUMS` ao final.
