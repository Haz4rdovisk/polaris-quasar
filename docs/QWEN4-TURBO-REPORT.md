# Qwen4-35B-A3B Polaris Turbo v3 â€” RelatÃ³rio Final

**Hardware:** AMD Radeon RX 590 8 GB (RADV POLARIS10, VRAM 7.75 GiB, GTT 7.78 GiB, MCLK 2000 MHz) + Intel i7-7700 (4c/8t, 4.2 GHz) + 16 GB DDR4 + CachyOS Linux.
**PreservaÃ§Ã£o:** InstalaÃ§Ã£o de produÃ§Ã£o do Tiel (`~/bin/tiel-agentic`, `~/llama.cpp`, `~/models/Tiel`) e arquivos originais ISTA/PLE BF16 em `/mnt/windows-d/qwen4-ember-models/ISTA-IQ3_XXS/` mantidos 100% intactos.

## 1. Principais OtimizaÃ§Ãµes Implementadas

### Kernels Vulkan Polaris / GCN (`0,00%` perda de qualidade)
1. **Quarter-Wave (`4Ã—16` lanes) & Half-Wave (`2Ã—32` lanes) com `subgroupClusteredAdd` para `k=512` e `k=256`:**
   - Em `mul_mat_vec_iq3_s/iq1_m/iq2_s/iq2_xxs/iq2_xs/iq3_xxs.comp` (`ffn_down`, `k=512`) e `mul_mat_vec_q4_k.comp` (`hc_*_up`, `k=256`), 75% das 64 lanes da Wave64 ficavam ociosas (`16/64` ativas). Com reduÃ§Ã£o clusterizada em hardware (`16`/`32` lanes), **64/64 lanes ficam ativas**:
     - `MUL_MAT_ID iq3_s m=2048 k=512` (`ffn_down`): **`144,8 ms -> 58,9 ms` (2,46Ã— mais rÃ¡pido)**
     - `MUL_MAT_VEC q4_K m=8192 k=256` (`hc_*_up`): **`139,1 ms -> 73,3 ms` (1,90Ã— mais rÃ¡pido)**
2. **Activation & LUT Hoisting (`Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`):**
   - Hoisting de ativaÃ§Ãµes `B` para `NUM_COLS <= 4` e eliminaÃ§Ã£o de lookups redundantes de `kvalues_iq4nl` em `mul_mat_vec_iq4_xs.comp` (**1,35â€“1,37Ã— mais rÃ¡pido**).
   - **Teto puro de compute GPU subiu de `55,8 t/s` (`17,92 ms/tok`) para `64,1 t/s` (`15,60 ms/tok`) sem nenhuma perda de precisÃ£o.**
3. **MTP Draft `blk.40` 100% residente na GPU (`Vulkan0`) + `MTP5` com early-stop dinÃ¢mico (`--spec-draft-p-min 0.5`):**
   - `-ot 'blk\.40\.ffn_.*_exps\.weight=Vulkan0'` posicionado **antes** de `-cmoe` elimina o gargalo de CPU do draft MTP (`-23%` no tempo do draft, `-130` submits/128t).
   - Com `--spec-draft-p-min 0.5`, `MTP5` atinge **`100,0%` de aceitaÃ§Ã£o (`mean_len = 6,00`)** em cÃ³digo/texto estruturado e freia automaticamente em textos de alta entropia (`78,8%` aceitaÃ§Ã£o em `6,2K`).

### MemÃ³ria, DMA e Cache MoE (`llama-moe-cache.cpp` + `ggml-vulkan.cpp`)
4. **Native `Vulkan_Host` GTT Zero-Copy Slabs (`EMBER_VK_GTT_EXPERTS_MIB`, slabs de 512 MiB):**
   - Substitui `userptr` (`~17 ms/submit` de `hmm_range_fault`) por buffers nativos `HOST_VISIBLE | HOST_COHERENT | HOST_CACHED` (`VM_ALWAYS_VALID`): **`0,165 ms/submit`** (100Ã— menor) e **`10,45 GB/s` de DMA zero-copy** (2Ã— o staging `memcpy + DMA`).
5. **Ring de Staging AssÃ­ncrono (`160 MiB`) + Overlap SDMA (`GGML_VK_ASYNC_USE_TRANSFER_QUEUE=1`):**
   - Elimina >23.000 stalls sÃ­ncronos e sobrepÃµe DMA de misses com compute na Polaris.
6. **RecuperaÃ§Ã£o de `+162 MiB` de VRAM morta (`EMBER_MOE_SKIP_MTP=1`) + Warmup + Slots Ponderados (`EMBER_MOE_WARM_CACHE=1`, `EMBER_MOE_WEIGHTED_SLOTS=1`):**
   - Remove alocaÃ§Ã£o ociosa de `blk.40` no cache do contexto alvo e eleva hit rate de decode de `83,63%` para **`85,92%â€“86,86%`** (`-14%` misses).

### Modelo CirÃºrgico (`OPT_V1` em Btrfs) + PLE Q4_0
7. **PLE `BF16 (38,15 GiB) -> Q4_0 (10,73 GiB)`:** 3,55Ã— menor, **`Î” PPL = +0,12%`** (`4,6087 -> 4,6144`).
8. **`OPT_V1` (`13,69 GiB` Btrfs):** Todos os 123 tensores MoE e roteadores F32 preservados bit a bit; apenas `output.weight`, `hc_*`, `shexp` e `token_embd` requantizados (**`+346 MiB` VRAM, `+455 MiB` RAM**). `OPT_V3A` (`attn/ssm -> Q4_K`) foi testado e rejeitado pelo gate de PPL (`4,7917` vs `4,6932`).

## 2. Qualidade Validada (`llama-perplexity`, 8 chunks `-c 512`, `k=8`)

| ConfiguraÃ§Ã£o | PPL | Î” vs Baseline |
|---|---:|---:|
| Original + PLE BF16 + KV Q8/Q8 (baseline) | `4.6087` | `0.00%` |
| Original + PLE Q4_0 + KV Q8/Q8 | `4.6144` | `+0.12%` |
| **OPT_V1 (Btrfs) + PLE Q4_0 + KV Q8/Q4** (`KV_QUALITY=1`) | **`4.6932`** | **`+1.83%`** |
| **OPT_V1 (Btrfs) + PLE Q4_0 + KV Q4/Q4** (padrÃ£o) | **`4.7630`** | **`+3.35%`** |

## 3. Resultados Finais Turbo v3 (32K a 256K â€” hashes bit-exatos)

| Perfil | Contexto | KV | MTP (`p_min`) | Cache / GTT (MiB) | `1836t` PP | `1836t` TG | `6238t` PP | `6238t` TG | VRAM Pico |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| Baseline inicial (antes do projeto) | 8K | Q8/Q8 | 2 (0) | 4352 / 0 | 170.88 | 24.71 | â€” | â€” | ~7.4 GiB |
| Baseline 32K (engine original, MCLK 2000) | 32K | Q8/Q8 | 2 (0) | 4096 / 0 | 207.87 | 20.74 | 150.14 | 18.11 | ~7.3 GiB |
| **Turbo v3 â€” 32K (Pico, `blk.40` GPU)** | **32K** | **Q4/Q4** | **5 (0.5)** | **4544 / 6656** | **244.01** | **48.58** | **214.98** | **29.06** | **7.38 GiB** |
| **Turbo v3 â€” 32K (`MTP7`, `blk.40` GPU)** | **32K** | **Q4/Q4** | **7 (0.5)** | **4544 / 6656** | **265.17** | **48.21** | **202.53** | **25.47** | **7.39 GiB** |
| **Turbo v3 â€” 32K (`MTP2` Steady, `blk.40` GPU)** | **32K** | **Q4/Q4** | **2 (0)** | **4544 / 6656** | **242.46** | **41.32** | **215.11** | **31.92** | **7.38 GiB** |
| **Turbo v3 â€” 64K (DiÃ¡rio, `blk.40` GPU)** | **64K** | **Q4/Q4** | **5 (0.5)** | **4160 / 7000** | **263.31** | **47.31** | **212.56** | **27.91** | **7.39 GiB** |
| **Turbo v3 â€” 64K (Prompt Real 27.053t)** | **64K** | **Q4/Q4** | **5 (0.5)** | **4160 / 7000** | **179.37** *(27K)* | **22.99** *(27K)* | â€” | â€” | **7.47 GiB** |
| **Turbo v3 â€” 128K (AgÃªntico, `blk.40` GPU)** | **128K** | **Q4/Q4** | **5 (0.5)** | **3200 / 6656** | **214.85** | **34.95** | **187.97** | **24.77** | **7.40 GiB** |
| **Turbo v3 â€” 192K (Safe)** | **192K** | **Q4/Q4** | **5 (0.5)** | **2816 / 6144** | **211.69** | **32.28** | **180.22** | **22.21** | **6.76 GiB** |
| **Turbo v3 â€” 256K (MÃ¡ximo Contexto)** | **256K** | **Q4/Q4** | **5 (0.5)** | **2176 / 5120** | **186.00** | **24.18** | **170.49** | **19.11** | **7.34 GiB** |

## 4. Launchers Prontos (`~/qwen4-ember-lab/`)
- `~/qwen4-ember-lab/run-qwen4-turbo-32k.sh` (`48,58 TG / 244â€“265 PP`; use `MTP_DRAFT=2 MTP_PMIN=0` para `31,92 TG` em `6,2K`, ou `KV_QUALITY=1` para `KV Q8/Q4`)
- `~/qwen4-ember-lab/run-qwen4-turbo-64k.sh` *(recomendado para uso diÃ¡rio: **`47,31 TG / 263,31 PP`** em 64K!)*
- `~/qwen4-ember-lab/run-qwen4-turbo-128k.sh` *(agÃªntico longo: **`34,95 TG / 214,85 PP`** em 128K)*
- `~/qwen4-ember-lab/run-qwen4-turbo-192k.sh` (**`32,28 TG / 211,69 PP`**)
- `~/qwen4-ember-lab/run-qwen4-turbo-256k.sh` (**`24,18 TG / 186,00 PP`**)

## 5. Checkpoints & Patches
- `~/qwen4-ember-lab/checkpoint-turbo-v1/` (v1 imutÃ¡vel)
- `~/qwen4-ember-lab/checkpoint-turbo-v2/` (v2 imutÃ¡vel)
- `~/qwen4-ember-lab/checkpoint-turbo-v3/` (v3 final imutÃ¡vel com `SHA256SUMS`)
- `~/qwen4-ember-lab/qwen4-polaris-turbo.patch` (patch consolidado v3)
