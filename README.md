# Polaris Quasar

**48.58 t/s generation & 265.17 t/s prefill on Qwen4-35B-A3B MoE — running on a 2018 AMD Radeon RX 590 (8 GB) + i7-7700 + 16 GB DDR4 (Vulkan / Mesa RADV).**

Supports **32K, 64K, 128K, 192K, and 256K** context lengths within the RX 590's 7.75 GiB VRAM ceiling, with strict `llama-perplexity` quality gating and bit-exact output verification.

> Full Portuguese engineering report: [`docs/QWEN4-TURBO-REPORT.md`](docs/QWEN4-TURBO-REPORT.md)

---

## Highlights & Measured Benchmarks

Tested on **AMD Radeon RX 590 8 GB** (Polaris10 / gfx803, MCLK pinned to 2000 MHz, Mesa RADV), **Intel Core i7-7700** (4c/8t, 4.2 GHz), **16 GB DDR4**, **CachyOS Linux**, running **Qwen4-35B-A3B ISTA GSQ-RCO IQ3_XXS** (`k=8` active experts preserved, all 123 MoE expert tensors and F32 routers preserved bit-exact).

| Profile | Context | KV Cache | MTP (`p_min`) | `1836t` Prefill | `1836t` Decode | `6238t` Prefill | `6238t` Decode | Peak VRAM |
|---|---:|---|---|---:|---:|---:|---:|---:|
| Initial baseline (before project) | 8K | Q8/Q8 | 2 (`0`) | 170.88 t/s | 24.71 t/s | — | — | ~7.4 GiB |
| Baseline 32K (upstream engine, MCLK 2000) | 32K | Q8/Q8 | 2 (`0`) | 207.87 t/s | 20.74 t/s | 150.14 t/s | 18.11 t/s | ~7.3 GiB |
| **Polaris Quasar — 32K (Peak, `blk.40` GPU)** | **32K** | **Q4/Q4** | **5 (`0.5`)** | **244.01 t/s** | **48.58 t/s** | **214.98 t/s** | **29.06 t/s** | **7.38 GiB** |
| **Polaris Quasar — 32K (`MTP7`, `blk.40` GPU)** | **32K** | **Q4/Q4** | **7 (`0.5`)** | **265.17 t/s** | **48.21 t/s** | **202.53 t/s** | **25.47 t/s** | **7.39 GiB** |
| **Polaris Quasar — 32K (`MTP2` Steady)** | **32K** | **Q4/Q4** | **2 (`0`)** | **242.46 t/s** | **41.32 t/s** | **215.11 t/s** | **31.92 t/s** | **7.38 GiB** |
| **Polaris Quasar — 32K (`KV_QUALITY=1`, ΔPPL +1.83%)** | **32K** | **Q8/Q4** | **2 (`0`)** | **236.07 t/s** | **35.68 t/s** | **201.67 t/s** | **26.46 t/s** | **7.38 GiB** |
| **Polaris Quasar — 64K (Daily Driver)** | **64K** | **Q4/Q4** | **5 (`0.5`)** | **263.31 t/s** | **47.31 t/s** | **212.56 t/s** | **27.91 t/s** | **7.39 GiB** |
| **Polaris Quasar — 64K (Real `27,053t` Prompt)** | **64K** | **Q4/Q4** | **5 (`0.5`)** | **179.37 t/s** *(27K)* | **22.99 t/s** *(27K)* | — | — | **7.47 GiB** |
| **Polaris Quasar — 128K (Long Agentic)** | **128K** | **Q4/Q4** | **5 (`0.5`)** | **214.85 t/s** | **34.95 t/s** | **187.97 t/s** | **24.77 t/s** | **7.40 GiB** |
| **Polaris Quasar — 192K (Safe)** | **192K** | **Q4/Q4** | **5 (`0.5`)** | **211.69 t/s** | **32.28 t/s** | **180.22 t/s** | **22.21 t/s** | **6.76 GiB** |
| **Polaris Quasar — 256K (Max Context)** | **256K** | **Q4/Q4** | **5 (`0.5`)** | **186.00 t/s** | **24.18 t/s** | **170.49 t/s** | **19.11 t/s** | **7.34 GiB** |

### Quality Validation (`llama-perplexity`, 8 chunks `-c 512`, `k=8`)

| Configuration | PPL | Δ vs Original |
|---|---:|---:|
| Original ISTA + PLE BF16 + KV Q8/Q8 | `4.6087` | `0.00%` |
| Original ISTA + PLE Q4_0 + KV Q8/Q8 | `4.6144` | `+0.12%` |
| **OPT_V1 + PLE Q4_0 + KV Q8/Q4** (`KV_QUALITY=1`) | **`4.6932`** | **`+1.83%`** |
| **OPT_V1 + PLE Q4_0 + KV Q4/Q4** (default) | **`4.7630`** | **`+3.35%`** |

*(Aggressive shortcuts like `k=7` expert pruning or requantizing `attn/ssm` projections to `Q4_K` were empirically tested and rejected due to PPL degradation or MTP acceptance collapse.)*

---

## Core Engineering Optimizations

### 1. Polaris / GCN Wave64 Shader Optimizations (`0.00%` quality loss)
- **Quarter-Wave (`4×16` lanes) & Half-Wave (`2×32` lanes) clustered reductions (`subgroupClusteredAdd`):** On `ffn_down` (`k=512`, 2 superblocks) across `iq3_s / iq1_m / iq2_s / iq2_xxs / iq2_xs / iq3_xxs` and `hc_*_up` (`k=256`, 1 superblock) in `q4_K`, upstream Wave64 shaders left **75% of lanes idle (`16/64` active)**. Splitting the Wave64 into 4×16 or 2×32 hardware-clustered row groups brings lane utilization to **64/64 (100%)**:
  - `MUL_MAT_ID iq3_s m=2048 k=512` (`ffn_down`): **`144.8 ms -> 58.9 ms` (`2.46×` faster)**
  - `MUL_MAT_VEC q4_K m=8192 k=256` (`hc_*_up`): **`139.1 ms -> 73.3 ms` (`1.90×` faster)**
- **Activation & LUT hoisting (`q4_k`, `q5_k`, `q6_k`, `iq4_xs`):** Extended activation hoisting to `NUM_COLS <= 4` (for MTP decode batches) and eliminated redundant `B` loads and `kvalues_iq4nl` table lookups in `mul_mat_vec_iq4_xs.comp` (**`1.35–1.37×` faster**).
- **Pure GPU decode ceiling** (hardware `GGML_VK_PERF_LOGGER=1` timestamps) improved from **`55.8 t/s` (`17.92 ms/tok`) to `64.1 t/s` (`15.60 ms/tok`)**.
- **Polaris FP32 QSA Lightning Indexer** (`shaders/lightning_indexer_fp32.comp`) for numerical stability on gfx803.

### 2. Native `Vulkan_Host` GTT Zero-Copy Slabs + Async Staging Ring + SDMA Overlap
- **Why `VK_EXT_external_memory_host` (`userptr`) fails on Polaris/AMDGPU:** `userptr` BOs are not `AMDGPU_GEM_CREATE_VM_ALWAYS_VALID`, forcing kernel `hmm_range_fault()` revalidation across every page on every `vkQueueSubmit` (~`17 ms/submit`, collapsing decode to `1.4 t/s`).
- **The fix (`EMBER_VK_GTT_EXPERTS_MIB`):** Migrate the largest MoE expert tensors at startup into packed `512 MiB` native `Vulkan_Host` GTT slabs (`HOST_VISIBLE | HOST_COHERENT | HOST_CACHED`, `VM_ALWAYS_VALID`), releasing the original mmap pages via `MADV_DONTNEED`. Submit latency drops **100×** to **`0.165 ms/submit`** with true **`10.45 GB/s` zero-copy PCIe DMA** (`2.0×` faster than staging `memcpy + DMA`).
- **Async Staging Ring (`EMBER_VK_ASYNC_STAGING=1`, 160 MiB + parallel `memcpy`):** Eliminates >23,000 synchronous `ggml_vk_synchronize()` stalls per prompt on remaining unpinned mmap experts.
- **Hardware SDMA overlap (`GGML_VK_ASYNC_USE_TRANSFER_QUEUE=1`):** Overlaps PCIe miss uploads with Polaris compute.

### 3. MoE Cache Architecture & GPU-Resident MTP Draft
- **Reclaim `+162 MiB` dead VRAM (`EMBER_MOE_SKIP_MTP=1`):** Target context's `llama_moe_cache` previously allocated 94 slots (`162 MiB`) for MTP layer `blk.40` despite 0 hits / 0 misses (the draft context uses `moe_cache_size = 0`). Redirected straight into the 40 active trunk layers.
- **Startup Cache Warmup + Miss-Weighted Group Allocation (`EMBER_MOE_WARM_CACHE=1`, `EMBER_MOE_WEIGHTED_SLOTS=1`):** Pre-populates cache slots at startup and weights slot budgets toward high-entropy edge layers and smaller expert groups, lifting decode hit rate from `83.63%` to **`85.92%–86.86%`** (`-14%` misses) and prefill cache reuse by **`+19%`**.
- **GPU-Resident `blk.40` MTP Draft + Dynamic Early-Stop (`--spec-draft-n-max 5 --spec-draft-p-min 0.5`):** Placing `-ot 'blk\.40\.ffn_.*_exps\.weight=Vulkan0'` **before** `-cmoe` keeps the MTP draft layer 100% resident in VRAM (`-23%` draft latency, `-130` submits/128t), while `p_min=0.5` achieves up to **100% draft acceptance (`mean_len = 6.00`)** on code/structured text and automatically stops early on high-entropy prompts.

### 4. Surgical Model & PLE Optimization (`tools/gguf-surgical-quant.cpp`)
- **PLE `BF16 (38.15 GiB) -> Q4_0 (10.73 GiB)`:** `3.55×` smaller, **`Δ PPL = +0.12%`**, eliminating SATA/NTFS page-fault thrashing.
- **Surgical `OPT_V1` (`13.69 GiB`):** Preserves all 123 MoE expert tensors and all F32 routers byte-exact; requantizes only `output.weight` (`Q6_K -> Q4_K`), `hc_*` (`Q8_0 -> Q4_K`), `shexp` (`Q8_0 -> Q4_K`), and `token_embd` (`BF16 -> Q8_0`), freeing **`+346 MiB` VRAM** and **`+455 MiB` RAM**.

---

## Repository Structure

```text
polaris-quasar/
├── apply-and-build.sh              # Clones llama.cpp @ 0a59041, applies patch, builds binaries + tool
├── patches/
│   └── polaris-quasar.patch        # Complete unified diff against ggml-org/llama.cpp@0a59041
├── shaders/                        # Modified & added Vulkan GLSL compute shaders (for easy inspection)
├── tools/
│   ├── gguf-surgical-quant.cpp     # Streaming C++/OpenMP selective GGUF tensor requantizer
│   └── build-surgical-quant.sh     # Standalone build script for gguf-surgical-quant
├── launchers/
│   ├── run-qwen4-turbo-32k.sh      # 32K OpenAI-compatible server (up to 48.58 t/s TG)
│   ├── run-qwen4-turbo-64k.sh      # 64K daily driver (47.31 t/s TG / 263.31 t/s PP)
│   ├── run-qwen4-turbo-128k.sh     # 128K long-context agentic (34.95 t/s TG)
│   ├── run-qwen4-turbo-192k.sh     # 192K safe profile (32.28 t/s TG)
│   └── run-qwen4-turbo-256k.sh     # 256K max context (24.18 t/s TG)
├── benchmarks/
│   └── bench-32k-suite.py          # Automated throughput, I/O, VRAM & output-hash benchmark suite
└── docs/
    └── QWEN4-TURBO-REPORT.md       # Detailed Portuguese engineering report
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
# 64K daily driver (47.31 t/s TG / 263.31 t/s PP)
MODEL=/path/to/Qwen4-35B-A3B-ISTA-OPT-00001-of-00002.gguf \
PLE=/path/to/Qwen4-35B-A3B-ngram-Q4_0.gguf \
BIN_DIR=$PWD/llama.cpp/build/bin \
./launchers/run-qwen4-turbo-64k.sh

# 32K high-quality KV mode (Q8/Q4, Δ PPL = +1.83%)
KV_QUALITY=1 ./launchers/run-qwen4-turbo-32k.sh

# 32K max steady decode on high-entropy prompts (31.92 t/s at 6.2K tokens)
MTP_DRAFT=2 MTP_PMIN=0 ./launchers/run-qwen4-turbo-32k.sh
```

---

## Key Environment Variables

| Variable | Default | Description |
|---|---|---|
| `EMBER_VK_GTT_EXPERTS_MIB` | `0` | Migrates up to `N` MiB of largest MoE expert tensors into native `Vulkan_Host` GTT slabs (`VM_ALWAYS_VALID`, `10.45 GB/s` zero-copy DMA). Use `5120–7000` on 8 GB VRAM / 16 GB RAM Polaris systems. |
| `EMBER_VK_ASYNC_STAGING` | `1` | Enables the async Vulkan staging ring (`EMBER_VK_ASYNC_STAGING_MIB=160`) to eliminate sync stalls on unpinned mmap experts. |
| `EMBER_VK_HALFWAVE_K2` | `1` | Enables quarter-wave (`k=256`) and half-wave (`k=512`) clustered reductions for `Q4_K`/`Q6_K`. |
| `GGML_VK_ASYNC_USE_TRANSFER_QUEUE` | `0` | Set to `1` alongside `EMBER_VK_GTT_EXPERTS_MIB` to overlap SDMA transfers with compute. |
| `EMBER_MOE_SKIP_MTP` | `1` | Skips allocating target MoE cache slots for draft-only MTP layers (`il >= n_layer`), reclaiming `~162 MiB` VRAM. |
| `EMBER_MOE_WARM_CACHE` | `0` | Set to `1` to pre-populate MoE cache slots at startup. |
| `EMBER_MOE_WEIGHTED_SLOTS` | `0` | Set to `1` to weight per-group MoE cache slots toward high-entropy edge layers and smaller expert groups. |
| `EMBER_MOE_PREFETCH` | `0` | Set to `1` to issue `POSIX_MADV_WILLNEED` on host experts at startup. |
| `EMBER_MOE_GROUP_STATS` | `0` | Set to `1` (with `-lv 4`) to print per-group hit/miss statistics at shutdown. |
| `EMBER_VK_GROUPED_MMVID_IQ` | `0` | Opt-in grouped `mul_mat_vec_id` shaders for IQ types (off by default; native `mul_mat_vec_id` is faster on Polaris L2). |

---

## Credits & Upstream
Built on top of [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) (`0a59041a`) with inspiration from Ember/Tiel Vulkan optimizations. Licensed under MIT.
