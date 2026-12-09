# Polaris Quasar v4

**51.89 t/s generation & 279.48 t/s prefill on Qwen4-35B-A3B MoE — running on a 2018 AMD Radeon RX 590 (8 GB) + i7-7700 + 16 GB DDR4 (Vulkan / Mesa RADV).**

Supports **32K, 64K, 128K, 192K, and 256K** context lengths within the RX 590's 7.75 GiB VRAM ceiling, with strict `llama-perplexity` quality gating (**`0.00%` Δ PPL vs v3**) and **100% bit-exact output verification**.

> Full Portuguese engineering report: [`docs/QWEN4-TURBO-REPORT.md`](docs/QWEN4-TURBO-REPORT.md)

---

## Highlights & Measured Benchmarks (v4 vs v3 & Baseline)

Tested on **AMD Radeon RX 590 8 GB** (Polaris10 / gfx803, MCLK pinned to 2000 MHz, Mesa RADV), **Intel Core i7-7700** (4c/8t, 4.2 GHz), **16 GB DDR4**, **CachyOS Linux**, running **Qwen4-35B-A3B ISTA GSQ-RCO IQ3_XXS (`OPT_V1`)** (`k=8` active experts preserved, all 123 MoE expert tensors and F32 routers preserved bit-exact).

| Profile | Context | Zero-Sync Layers | KV Cache | MTP (`p_min`) | `1836t` Prefill | `1836t` Decode | `6238t` Prefill | `6238t` Decode | Peak VRAM |
|---|---:|---|---|---|---:|---:|---:|---:|---:|
| Initial baseline (before project) | 8K | 0/40 | Q8/Q8 | 2 (`0`) | 170.88 t/s | 24.71 t/s | — | — | ~7.4 GiB |
| Baseline 32K (upstream engine, MCLK 2000) | 32K | 0/40 | Q8/Q8 | 2 (`0`) | 207.87 t/s | 20.74 t/s | 150.14 t/s | 18.11 t/s | ~7.3 GiB |
| Turbo v3 — 32K (Peak, `blk.40` GPU) | 32K | 0/40 | Q4/Q4 | 5 (`0.5`) | 244.01 t/s | 48.58 t/s | 214.98 t/s | 29.06 t/s | 7.38 GiB |
| Turbo v3 — 32K (`MTP2` Steady) | 32K | 0/40 | Q4/Q4 | 2 (`0`) | 242.46 t/s | 41.32 t/s | 215.11 t/s | 31.92 t/s | 7.38 GiB |
| **Quasar v4 — 32K (Peak, `blk.40` GPU)** | **32K** | **40/40** | **Q4/Q4** | **5 (`0.5`)** | **277.91 t/s** | **51.89 t/s** | **224.09 t/s** | **28.91 t/s** | **7.39 GiB** |
| **Quasar v4 — 32K (`MTP2` Steady)** | **32K** | **40/40** | **Q4/Q4** | **2 (`0`)** | **279.48 t/s** | **46.99 t/s** | **226.88 t/s** | **31.86 t/s** | **7.39 GiB** |
| **Quasar v4 — 64K (Daily Driver, 40/40)** | **64K** | **40/40** | **Q4/Q4** | **5 (`0.5`)** | **277.75 t/s** | **49.34 t/s** | **225.78 t/s** | **28.05 t/s** | **7.46 GiB** |
| **Quasar v4 — 64K (Real `27,053t` Prompt)** | **64K** | **40/40** | **Q4/Q4** | **5 (`0.5`)** | **187.21 t/s** *(27K)* | **23.22 t/s** *(27K)* | — | — | **7.54 GiB** |
| **Quasar v4 — 128K (Long Agentic)** | **128K** | **33/40** | **Q4/Q4** | **5 (`0.5`)** | **265.37 t/s** | **41.85 t/s** | **216.52 t/s** | **25.33 t/s** | **7.41 GiB** |
| **Quasar v4 — 192K (Safe)** | **192K** | **26/40** | **Q4/Q4** | **5 (`0.5`)** | **240.54 t/s** | **34.70 t/s** | **197.14 t/s** | **22.12 t/s** | **6.65 GiB** |
| **Quasar v4 — 256K (Max Context)** | **256K** | **23/40** | **Q4/Q4** | **5 (`0.5`)** | **201.84 t/s** | **28.88 t/s** | **191.70 t/s** | **19.57 t/s** | **7.35 GiB** |

**Key v4 gains over v3 (`0.00%` PPL loss, 100% bit-exact hashes):**
- **32K `MTP5`:** `48.58 -> 51.89 t/s` TG (`+6.8%`), `244.01 -> 277.91 t/s` PP (`+13.9%`)
- **32K `MTP2` Steady:** `41.32 -> 46.99 t/s` TG (`+13.7%`), `242.46 -> 279.48 t/s` PP (`+15.3%`)
- **64K Daily (`40/40` zero-sync):** `47.31 -> 49.34 t/s` TG, `263.31 -> 277.75 t/s` PP, `27K` prompt `179.37 -> 187.21 t/s` PP
- **128K Long Agentic:** `34.95 -> 41.85 t/s` TG (**`+19.7%`**), `214.85 -> 265.37 t/s` PP (**`+23.5%`**)
- **192K Safe:** `32.28 -> 34.70 t/s` TG (`+7.5%`), `211.69 -> 240.54 t/s` PP (`+13.6%`)
- **256K Max Context:** `24.18 -> 28.88 t/s` TG (**`+19.4%`**), `186.00 -> 201.84 t/s` PP (`+8.5%`)

### Quality Validation (`llama-perplexity`, 8 chunks `-c 512`, `k=8`)

| Configuration | PPL | Δ vs Original | Δ vs v3 |
|---|---:|---:|---:|
| Original ISTA + PLE BF16 + KV Q8/Q8 | `4.6087` | `0.00%` | — |
| Original ISTA + PLE Q4_0 + KV Q8/Q8 | `4.6144` | `+0.12%` | — |
| **Quasar v4 (`OPT_V1`) + PLE Q4_0 + KV Q8/Q4** (`KV_QUALITY=1`) | **`4.6932`** | **`+1.83%`** | **`0.00%`** |
| **Quasar v4 (`OPT_V1`) + PLE Q4_0 + KV Q4/Q4** (default) | **`4.7630`** | **`+3.35%`** | **`0.00%`** |

*(Aggressive shortcuts like `k=7` expert pruning, `attn/ssm -> Q4_K`, or `OPT_V4_LOSSLESS` (`blk.40 Q3_K` + `IQ4_XS -> Q4_K`) were empirically tested and rejected due to PPL degradation or high-entropy MTP acceptance loss.)*

---

## Core Engineering Optimizations

### 1. Zero-Sync Disjoint VRAM + GTT Hybrid MoE (`EMBER_MOE_HYBRID_GTT=1`) — **New in v4**
- **Direct GTT Shader Read on RX 590 (`10.25–10.40 GB/s`):** Hardware microbenchmarking confirmed Polaris10 shaders read `Vulkan_Host` GTT (`HOST_VISIBLE | HOST_COHERENT | HOST_CACHED`, `VM_ALWAYS_VALID`) directly over PCIe 3.0 x16 at full wire speed (**`10.4 GB/s`**, matching SDMA) with zero staging copies and zero CPU↔GPU synchronization.
- **Zero-Sync Execution (`42 -> 2` graph splits/step):** In v3, every MoE layer required a CPU↔GPU round-trip callback (`sched_copy_experts`) to read selected expert IDs, update LRU, and enqueue miss uploads (`~42` splits/step). In v4, each hybrid layer's experts are **disjointly partitioned** (`0 MiB` duplicated) between VRAM (`n_hot` slots) and pinned GTT (`n_cold` slots), indexed by a GPU-resident `slot_map_dev` (`>= 0` = VRAM slot, `<= -2` = GTT cold slot `-(slot+2)`). Shaders branch wave-uniformly with zero hit-path overhead across `iq3_s`, `iq2_s`, `iq3_xxs`, `iq2_xxs`, `iq2_xs`, and `iq1_m`.
- **Async End-of-Step CRF Promotion with 2-Hit Admission Filter:** Selected expert IDs are logged into a tiny GPU buffer (`sel_log_dev`) and read back once per step alongside the existing logits sync. Cold experts that exceed the 2-hit CRF threshold (`min_crf_abs=1.5`, `ratio=1.05`, `max_swaps_layer=4`, `half_life=64`) are swapped asynchronously between VRAM and GTT via batched Vulkan copies (`~0.2 ms/step`).
- **True Linux Page-Cache Eviction (`MADV_PAGEOUT` + `MADV_DONTNEED`):** Replacing glibc's no-op `posix_madvise(POSIX_MADV_DONTNEED)` with `madvise(MADV_PAGEOUT)` + `madvise(MADV_DONTNEED)` immediately reclaims `~11.5 GiB` of source mmap `file-rss` and page cache during startup disjoint copy, eliminating OOM kills and swap thrashing on 16 GiB RAM systems.

### 2. Fused `MUL_MAT_ID(gate) + MUL_MAT_ID(up) + SwiGLU` Kernel (`EMBER_VK_FUSE_MMID_SWIGLU=1`) — **New in v4**
- Single-pass GLSL compute shader (`shaders/mul_mat_vec_id_iq3_s_swiglu.comp`) for all 30 `IQ3_S` MoE layers (supporting both VRAM and Hybrid GTT cold banks via bindings 0..6).
- Eliminates 2 intermediate dispatch barriers, 2 intermediate activation buffers, and redundant input vector `B` loads per layer, while preserving the exact FP32 FMA accumulation order of `mul_mat_vec_iq3_s.comp` for **100% bit-exact outputs**.

### 3. Polaris / GCN Wave64 Shader Optimizations (`0.00%` quality loss)
- **Quarter-Wave (`4×16` lanes) & Half-Wave (`2×32` lanes) clustered reductions (`subgroupClusteredAdd`):** On `ffn_down` (`k=512`, 2 superblocks) across `iq3_s / iq1_m / iq2_s / iq2_xxs / iq2_xs / iq3_xxs` and `hc_*_up` (`k=256`, 1 superblock) in `q4_K`, upstream Wave64 shaders left **75% of lanes idle (`16/64` active)**. Splitting the Wave64 into 4×16 or 2×32 hardware-clustered row groups brings lane utilization to **64/64 (100%)**:
  - `MUL_MAT_ID iq3_s m=2048 k=512` (`ffn_down`): **`144.8 ms -> 58.9 ms` (`2.46×` faster)**
  - `MUL_MAT_VEC q4_K m=8192 k=256` (`hc_*_up`): **`139.1 ms -> 73.3 ms` (`1.90×` faster)**
- **Activation & LUT hoisting (`q4_k`, `q5_k`, `q6_k`, `iq4_xs`):** Extended activation hoisting to `NUM_COLS <= 4` (for MTP decode batches) and eliminated redundant `B` loads and `kvalues_iq4nl` table lookups in `mul_mat_vec_iq4_xs.comp` (**`1.35–1.37×` faster**).
- **Polaris FP32 QSA Lightning Indexer** (`shaders/lightning_indexer_fp32.comp`) for numerical stability on gfx803.

### 4. Native `Vulkan_Host` GTT Slabs + Async Staging Ring + GPU-Resident MTP Draft
- **Native `Vulkan_Host` GTT (`VM_ALWAYS_VALID`):** Avoids `VK_EXT_external_memory_host` (`userptr`) `hmm_range_fault()` (~`17 ms/submit`) by packing host experts into `<= 512 MiB` native GTT slabs (`0.165 ms/submit`, `10.45 GB/s`).
- **Async Staging Ring (`EMBER_VK_ASYNC_STAGING=1`, 64 MiB in v4) + Hardware SDMA (`GGML_VK_ASYNC_USE_TRANSFER_QUEUE=1`)** for non-hybrid fallback layers (128K–256K).
- **GPU-Resident `blk.40` MTP Draft (`-ot 'blk\.40\.ffn_.*_exps\.weight=Vulkan0'` before `-cmoe`) + `EMBER_MOE_SKIP_MTP=1` (`+162 MiB` VRAM reclaimed) + Dynamic Early-Stop (`--spec-draft-n-max 5 --spec-draft-p-min 0.5`).**

### 5. Surgical Model & PLE Optimization (`tools/gguf-surgical-quant.cpp`)
- **PLE `BF16 (38.15 GiB) -> Q4_0 (10.73 GiB)`:** `3.55×` smaller, **`Δ PPL = +0.12%`**, eliminating SATA/NTFS page-fault thrashing.
- **Surgical `OPT_V1` (`13.69 GiB`):** Preserves all 123 MoE expert tensors and all F32 routers byte-exact; requantizes only `output.weight` (`Q6_K -> Q4_K`), `hc_*` (`Q8_0 -> Q4_K`), `shexp` (`Q8_0 -> Q4_K`), and `token_embd` (`BF16 -> Q8_0`), freeing **`+346 MiB` VRAM** and **`+455 MiB` RAM**.

---

## Repository Structure

```text
polaris-quasar/
├── apply-and-build.sh              # Clones llama.cpp @ 0a59041, applies patch, builds binaries + tool
├── patches/
│   └── polaris-quasar.patch        # Complete v4 unified diff against ggml-org/llama.cpp@0a59041
├── shaders/                        # Modified & added Vulkan GLSL compute shaders (v3 + v4 hybrid & fused SwiGLU)
├── tools/
│   ├── gguf-surgical-quant.cpp     # Streaming C++/OpenMP selective GGUF tensor requantizer
│   └── build-surgical-quant.sh     # Standalone build script for gguf-surgical-quant
├── launchers/
│   ├── run-qwen4-turbo-32k.sh      # 32K OpenAI-compatible server (51.89 TG / 277.91 PP; MTP2: 46.99 TG / 279.48 PP)
│   ├── run-qwen4-turbo-64k.sh      # 64K daily driver 40/40 zero-sync (49.34 TG / 277.75 PP; 27K: 187.21 PP / 23.22 TG)
│   ├── run-qwen4-turbo-128k.sh     # 128K long-context agentic (41.85 TG / 265.37 PP)
│   ├── run-qwen4-turbo-192k.sh     # 192K safe profile (34.70 TG / 240.54 PP)
│   └── run-qwen4-turbo-256k.sh     # 256K max context (28.88 TG / 201.84 PP)
├── benchmarks/
│   ├── bench-32k-suite.py          # v3 benchmark suite
│   └── bench-v4.py                 # v4 automated throughput, I/O, VRAM & output-hash suite
└── docs/
    ├── QWEN4-TURBO-REPORT.md       # Detailed Portuguese engineering report (v3 + v4)
    └── HANDOFF-V4.md               # v4 design & architecture handoff
```

---

## Quick Start

### 1. Clone & Build
```bash
git clone https://github.com/Haz4rdovisk/polaris-quasar.git
cd polaris-quasar
./apply-and-build.sh
```

### 2. Optional: Surgical PLE & Model Optimization
```bash
# Quantize PLE BF16 (38.15 GiB) -> Q4_0 (10.73 GiB), Δ PPL = +0.12%
./tools/gguf-surgical-quant \
  /path/to/Qwen4-35B-A3B-ngram-BF16.gguf \
  /path/to/Qwen4-35B-A3B-ngram-Q4_0.gguf \
  --rule 'per_layer_token_embd\.weight=q4_0'

# Surgical OPT_V1 (preserves all 123 MoE expert tensors & F32 routers byte-exact, saves +346 MiB VRAM)
./tools/gguf-surgical-quant \
  /path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  /path/to/Qwen4-35B-A3B-ISTA-OPT-00001-of-00002.gguf \
  --rule '^output\.weight$=q4_K' \
  --rule 'hc_.*\.weight$=q4_K' \
  --rule 'ffn_(gate|up|down)_shexp\.weight$=q4_K' \
  --rule '^token_embd\.weight$=q8_0'
```

### 3. Run OpenAI-Compatible Server
```bash
# 64K daily driver — 40/40 zero-sync (49.34 t/s TG / 277.75 t/s PP)
MODEL=/path/to/Qwen4-35B-A3B-ISTA-OPT-00001-of-00002.gguf \
PLE=/path/to/Qwen4-35B-A3B-ngram-Q4_0.gguf \
BIN_DIR=$PWD/llama.cpp/build/bin \
./launchers/run-qwen4-turbo-64k.sh

# 32K peak (51.89 t/s TG / 277.91 t/s PP)
./launchers/run-qwen4-turbo-32k.sh

# 32K max steady decode on high-entropy prompts (46.99 t/s @ 1.8K, 31.86 t/s @ 6.2K)
MTP_DRAFT=2 MTP_PMIN=0 ./launchers/run-qwen4-turbo-32k.sh

# High-quality KV mode (Q8/Q4, Δ PPL = +1.83% vs original)
KV_QUALITY=1 ./launchers/run-qwen4-turbo-32k.sh
```

---

## Key Environment Variables

| Variable | Default | Description |
|---|---|---|
| `EMBER_MOE_HYBRID_GTT` | `0` (`1` in v4 launchers) | Enables Zero-Sync Disjoint VRAM + GTT Hybrid MoE (`42 -> 2` splits/step, direct GPU shader read at `10.4 GB/s` with `0 MiB` duplication). |
| `EMBER_VK_FUSE_MMID_SWIGLU` | `0` (`1` in v4 launchers) | Fuses `MUL_MAT_ID(gate) + MUL_MAT_ID(up) + SwiGLU` into a single bit-exact compute shader for `IQ3_S` layers (VRAM & Hybrid GTT). |
| `EMBER_VK_GTT_EXPERTS_MIB` | `0` | Budget (MiB) for native `Vulkan_Host` GTT slabs (`VM_ALWAYS_VALID`). Calibrated defaults: `7040` (32K), `7360` (64K 40/40), `7000` (128K), `5632` (192K), `5120` (256K). |
| `EMBER_MOE_HYBRID_MIN_CRF_ABS` | `1.5` | 2-hit CRF admission threshold for promoting cold GTT experts into VRAM (prevents 1-hit thrash). |
| `EMBER_MOE_HYBRID_MIN_CRF_RATIO` | `1.05` | Minimum CRF advantage required to swap a cold expert over the coldest hot VRAM slot. |
| `EMBER_MOE_HYBRID_MAX_SWAPS_PER_LAYER` | `4` | Per-layer cap on async VRAM↔GTT swaps per decode step. |
| `EMBER_MOE_HYBRID_HALF_LIFE` | `64` | CRF exponential decay half-life (in decode steps). |
| `EMBER_VK_ASYNC_STAGING` | `1` | Enables the async Vulkan staging ring (`EMBER_VK_ASYNC_STAGING_MIB=64` in v4) for non-hybrid fallback layers. |
| `EMBER_VK_HALFWAVE_K2` | `1` | Enables quarter-wave (`k=256`) and half-wave (`k=512`) clustered reductions for `Q4_K`/`Q6_K`. |
| `GGML_VK_ASYNC_USE_TRANSFER_QUEUE` | `0` | Set to `1` alongside `EMBER_VK_GTT_EXPERTS_MIB` to overlap SDMA transfers with compute. |
| `EMBER_MOE_SKIP_MTP` | `1` | Skips allocating target MoE cache slots for draft-only MTP layers (`il >= n_layer`), reclaiming `~162 MiB` VRAM. |
| `EMBER_MOE_WARM_CACHE` | `0` | Set to `1` to pre-populate MoE cache slots at startup. |
| `EMBER_MOE_WEIGHTED_SLOTS` | `0` | Set to `1` to weight per-group MoE cache slots toward high-entropy edge layers and smaller expert groups. |

---

## Credits & Upstream
Built on top of [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) (`0a59041a`) with inspiration from Ember/Tiel Vulkan optimizations. Licensed under MIT.
