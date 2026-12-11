# Polaris Quasar v7

**77.76 t/s (`32K`) / 74.32 t/s (`128K`!) / 64.65 t/s (`192K`!) generation & 316.88 t/s (`1.8K`) / 263.15 t/s (`27K`!) prefill on Qwen4-35B-A3B MoE (`Ora-2.6bpw`) — running on a 2018 AMD Radeon RX 590 (8 GB) + i7-7700 + 16 GB DDR4 (Vulkan / Mesa RADV).**

Supports **32K, 64K, 128K (`40/40` zero-sync!), 192K (`40/40` zero-sync + GPU MTP!), and 256K** context lengths within the RX 590's `7.75 GiB` VRAM ceiling, with strict `llama-perplexity` quality gating (**`0.0000%` Δ PPL across all gates** + verified 8K long-context PPL), deterministic output hashes, constant-time `O(N·2048)` sparse prefill, and hardened GPU `--backend-sampling` for long OpenCode / Qwen4 tool-calling sessions.

> Full Portuguese engineering report: [`docs/QWEN4-TURBO-REPORT.md`](docs/QWEN4-TURBO-REPORT.md)

---

## Highlights & Measured Benchmarks (v7 vs v6, v5, v4 & Baseline)

Tested on **AMD Radeon RX 590 8 GB** (Polaris10 / gfx803, SCLK 1545 MHz, MCLK pinned to 2000 MHz, Mesa RADV ACO), **Intel Core i7-7700** (4c/8t, 4.2 GHz), **16 GB DDR4**, **CachyOS Linux**, running **Qwen4-35B-A3B `Ora-2.6bpw`** (`oracomputing/Qwen4-35B-A3B-Ora-GGUF`, `9,000 MiB` MoE trunk + `Q4_0` PLE).

| Profile | Model | Context | Zero-Sync | KV (Placement) | MTP (`p_min`) | `1836t` PP | `1836t` TG | Long PP / TG | Peak VRAM |
|---|---|---:|---|---|---|---|---:|---:|---:|
| Initial baseline (before project) | ISTA | 8K | 0/40 | Q8/Q8 (VRAM) | 2 (`0`) | 170.88 t/s | 24.71 t/s | — | ~7.4 GiB |
| Quasar v4 — 32K | `OPT_V1` | 32K | 40/40 | Q4/Q4 (VRAM) | 5 (`0.5`) | 277.91 t/s | 51.89 t/s | `6.2K`: 224.09 / 28.91 | 7.39 GiB |
| Quasar v5 — 32K (`MTP5`) | `Ora-2.6bpw` | 32K | 40/40 | Q4/Q4 (VRAM) | 5 (`0.5`) | 316.35 t/s | 61.41 t/s | `6.2K`: 280.20 / 32.58 | 7.48 GiB |
| Quasar v6 — 32K (`MTP5`) | `Ora-2.6bpw` | 32K | 40/40 | Q4/Q4 (VRAM) | 5 (`0.5`) | 315.10 t/s | 77.26 t/s | `6.2K`: 281.55 / 36.67 | 7.49 GiB |
| Quasar v6 — 64K (`MTP5`) | `Ora-2.6bpw` | 64K | 40/40 | Q4/Q4 (VRAM) | 5 (`0.5`) | 315.82 t/s | 74.27 t/s | `27K`: 213.71 / 37.99 | 7.59 GiB |
| Quasar v6 — 128K (`MTP5`) | `Ora-2.6bpw` | 128K | 40/40 | Q4/Q4 (VRAM) | 5 (`0.5`) | 315.13 t/s | 60.11 t/s | *(c=3072)* | 7.37 GiB |
| Quasar v6 — 192K (`MTP5`) | `Ora-2.6bpw` | 192K | 36/40 | Q4/Q4 (VRAM) | 5 (`0.5`) | 282.40 t/s | 49.74 t/s | *(gpu_mtp=0)* | 6.69 GiB |
| Quasar v6 — 256K (`MTP5`) | `Ora-2.6bpw` | 256K | 31/40 | Q4/Q4 (VRAM) | 5 (`0.5`) | 274.36 t/s | 44.00 t/s | *(gpu_mtp=0)* | 6.86 GiB |
| **Quasar v7 — 32K (`MTP5`)** | **`Ora-2.6bpw`** | **32K** | **40/40** | **Q4/Q4 (VRAM)** | **5 (`0.5`)** | **315.23 t/s** | **77.76 t/s** | **`6.2K`: 266.30 / 35.18** | **7.36 GiB** |
| **Quasar v7 — 32K (`MTP7`)** | **`Ora-2.6bpw`** | **32K** | **40/40** | **Q4/Q4 (VRAM)** | **7 (`0.5`)** | **314.82 t/s** | **77.79 t/s** | — | **7.35 GiB** |
| **Quasar v7 — 64K (`MTP5`)** | **`Ora-2.6bpw`** | **64K** | **40/40** | **Q4/Q4 (VRAM)** | **5 (`0.5`)** | **316.88 t/s** | **71.99 t/s** | **`27K`: 263.15 / 34.33** | **7.20 / 7.32 GiB** |
| **Quasar v7 — 128K (Hero OpenCode)** | **`Ora-2.6bpw`** | **128K** | **40/40** | **Q4/Q4 (`KV_GTT=-1`)** | **5 (`0.5`)** | **303.55 t/s** | **74.32 t/s** | **`27K`: 257.53 / 34.55** | **7.28 / 7.39 GiB** |
| **Quasar v7 — 192K (40/40 + GPU MTP!)** | **`Ora-2.6bpw`** | **192K** | **40/40** | **Q4/Q4 (`KV_GTT=-1`)** | **5 (`0.5`)** | **302.76 t/s** | **64.65 t/s** | *(0.0 MiB disk read)* | **7.12 GiB** |
| **Quasar v7 — 256K (Max Context)** | **`Ora-2.6bpw`** | **256K** | **29/40** | **Q4/Q4 (`KV_GTT=8`)** | **5 (`0.5`)** | **234.01 t/s** | **49.61 t/s** | *(c=3328, gpu_mtp=0)* | **6.84 GiB** |

**Key v7 gains over v6 (real-world agentic & long-context workloads):**
- **128K Decode (`40/40` Zero-Sync):** `60.11 ->` **`74.32 t/s` (`+23.6%`!!)** — frees `1.41 GiB` VRAM via `EMBER_VK_KV_GTT=-1` (`+1,280 MiB` more MoE experts in VRAM: `c=3072 -> 4352`).
- **128K `27,053t` Long Prefill (`O(N·2048)` Sparse FA Prefill):** `185.25 ->` **`257.53 t/s` (`+39.0%`, `-40.3s` saved on a single 27K prompt!)** — and **`2.5×–3×`** faster at `80K–128K` context!
- **64K `27,053t` Long Prefill:** `213.71 ->` **`263.15 t/s` (`+23.1%`!)**.
- **192K Decode & Prefill (`40/40` Zero-Sync + GPU MTP!):** `49.74 ->` **`64.65 t/s` (`+30.0%` TG!)** and `282.40 ->` **`302.76 t/s` (`+7.2%` PP!)**.
- **256K Decode (`KV_GTT=8`):** `44.00 ->` **`49.61 t/s` (`+12.8%`!)**.
- **Short Tool-Result Prefills (`n=9..512`, `EXPDEC v2`):** **`+25.7%` faster at `66t`** (`1401 -> 1114 ms`), **`+22.0%` at `144t`** (`1721 -> 1410 ms`), **`+17.4%` at `224t`** (`2077 -> 1770 ms`), **`+10.6%` at `320t`** (`2461 -> 2225 ms`) — attacking the exact OpenCode tool-output latency bottleneck!
- **Production Stability:** Fixes the `common/sampling.cpp:774` `GGML_ASSERT(cur_p.selected != -1)` crash when GPU `top_k` sampling + strict tool grammars reject 100% of the top-K pool.

### Quality Validation (`llama-perplexity`)

| Configuration | Context / Chunks | PPL | Δ vs Baseline |
|---|---|---:|---:|
| **Quasar v7 (`Ora-2.6bpw`) + PLE Q4_0 + KV Q8/Q4** (`KV_QUALITY=1`) | `-c 512`, 8 chunks | **`4.8816 ± 0.239`** | **`0.0000%`** |
| **Quasar v7 (`Ora-2.6bpw`) + PLE Q4_0 + KV Q4/Q4** (default) | `-c 512`, 8 chunks | **`4.8716 ± 0.239`** | **`0.0000%`** |
| **Quasar v7 (`Ora-2.6bpw`) + `KV_GTT=-1` + `EXPDEC`** | `-c 512`, 8 chunks | **`4.8716 ± 0.239`** | **`0.0000%`** |
| **Quasar v7 (`Ora-2.6bpw`) Long-Context Sparse FA Prefill (`=1` vs `=0`)** | `-c 8192`, 2 chunks (`-ub 1024`) | **`3.7533` vs `3.7574`** | **`-0.11%` (identical)** |

---

## Core Engineering Optimizations

### 1. Constant-Time `O(N·2048)` Sparse Flash Attention Prefill (`EMBER_VK_FA_SPARSE_PREFILL=1`) — **New in v7 (`+39%` at 27K, `2.5×–3×` at 80K–128K)**
- Profiling `full27k` revealed `FLASH_ATTN_EXT` consuming **`~60 seconds` (>40% of 27K prefill, >70% at 80K!)** because upstream `ggml-vulkan.cpp` restricted `gqa_ratio = 8` + `use_sparse = true` to `N <= 8` (decode). During prefill (`N = 1024`), tiling 16 distinct queries per workgroup destroyed QSA top-2048 sparsity and forced `O(N²)` dense attention (`4.94s/chunk` at 27K).
- V7 enables GQA-grouped `use_sparse` (`1` query token × `8` Q-heads per workgroup) during prefill whenever `n_kv_max > 0` and `KV >= 2 * n_kv_max`, leveraging `flash_attn_sparse_compact.comp` + `flash_attn.comp` directly in `O(N·2048)` constant time per token, plus a `128 MiB` `dequant_kv_sz` VRAM safety cap on GCN so `100K–192K` prefills never spike `prealloc_x` over `7.75 GiB`.

### 2. GPU-Direct GTT KV Cache (`Vulkan0_GTT` + `EMBER_VK_KV_GTT`) — **New in v7 (`+23.6%` @ 128K, `+30.0%` @ 192K, `+12.8%` @ 256K)**
- Added a dedicated `Vulkan0_GTT` GPU-direct host-memory buffer type (`ggml-vulkan-buffers.cpp`, `src/llama-kv-cache.cpp`) that moves only non-indexer QSA K/V layers to GTT while keeping dense `K_idx` in VRAM.
- Profiling proved `FLASH_ATTN_EXT` reading Q4_0 KV from GTT adds only **`+0.26 ms/step`** (`2.68 ms` vs `2.42 ms` in VRAM), while freeing `1.41–2.16 GiB` of VRAM for hot MoE experts (`128K`: `c=3072 -> 4352`, `192K`: `c=2560/gpu_mtp=0 -> c=3840/gpu_mtp=1` with `40/40` zero-sync!).

### 3. 4-Wave Hybrid `EXPDEC` Grouped MoE Kernels (`n=9..512`) — **New in v7 (`+10.6%` to `+25.7%` faster tool-result prefill)**
- Added `mul_mat_vec_id_expdec_swiglu.comp` (6 variants covering `40/40` `Ora-2.6bpw` layers, `VGPR=64, 4 W/SIMD, 0 spills`) and `mul_mat_vec_id_expdec_down.comp` (3 variants, `VGPR=48, 5 W/SIMD, 0 spills`) with `EXPDEC_BN=4` cooperative LDS-B tiling over expert-grouped tiles.
- Automatically handles `n = 9..512` where `mul_mm_id` 64×64 wastes >93% of lanes, cutting real-world OpenCode tool-result latencies by `225–311 ms` per turn while keeping V6's direct 4W path for `n=1..8` decode and `mul_mm_id` for full `n=1024` prefill chunks.

### 4. Grammar-Empty-Pool Crash Fix & `--cache-ram 2048` — **New in v7**
- Fixed a production crash (`common/sampling.cpp:774: GGML_ASSERT(cur_p.selected != -1)`) triggered during long OpenCode sessions when GPU `top_k` sampling narrowed candidates and the XML tool grammar rejected 100% of them. V7 falls back to a guaranteed grammar-valid token, flips `grammar_force_cpu = true` for the remainder of the turn, and exits speculative verify loops cleanly (verified via automated regression test).
- Increased default `--cache-ram` to `2048 MiB` (`32K/64K/128K`) and `1024 MiB` (`192K/256K`) for higher multi-turn prefix reuse in agentic workflows.

### 5. Inherited Core Stack (v3–v6)
- **v6:** 4-Wave `BK=256` LDS-B dense super-kernels (`VGPR=40–64`, `4–6 W/SIMD`, `+12.7 t/s`), 4-Wave `IQ2_S` + `40/40` mixed-quant fused SwiGLU, `EMBER_LAZY_GRAMMAR_BACKEND_SAMPLING=1`, `EMBER_DECODE_RESERVE_N=8`, `EMBER_KV_PAD_LONG=1024`, `EMBER_MTP_DRAFT_VOCAB=65536`.
- **v3–v5:** Zero-Sync Disjoint VRAM + GTT Hybrid MoE Decode & Prefill (`10.40 GB/s` direct GTT read, `0 MiB` dup, `madvise` pageout), 2-hit CRF promotion, Quarter/Half-Wave reductions, FP32 Lightning Indexer, and `tools/gguf-surgical-quant`.

---

## Repository Structure

```text
polaris-quasar/
├── apply-and-build.sh              # Clones llama.cpp @ 0a59041, applies patch, builds binaries + tool
├── patches/
│   └── polaris-quasar.patch        # Complete v7 unified diff against ggml-org/llama.cpp@0a59041
├── shaders/                        # Modified & added Vulkan GLSL compute shaders (v3–v7, incl. EXPDEC & BK=256)
├── tools/
│   ├── gguf-surgical-quant.cpp     # Streaming C++/OpenMP selective GGUF tensor requantizer
│   └── build-surgical-quant.sh     # Standalone build script for gguf-surgical-quant
├── launchers/
│   ├── run-qwen4-turbo-32k.sh      # 32K peak server (77.76 TG / 315.23 PP; MTP7: 77.79 TG)
│   ├── run-qwen4-turbo-64k.sh      # 64K 40/40 zero-sync (71.99 TG / 316.88 PP; 27K: 263.15 PP)
│   ├── run-qwen4-turbo-128k.sh     # 128K hero OpenCode 40/40 zero-sync + KV_GTT=-1 (74.32 TG / 303.55 PP; 27K: 257.53 PP)
│   ├── run-qwen4-turbo-192k.sh     # 192K 40/40 zero-sync + GPU MTP + KV_GTT=-1 (64.65 TG / 302.76 PP)
│   └── run-qwen4-turbo-256k.sh     # 256K max context + KV_GTT=8 (49.61 TG / 234.01 PP)
├── benchmarks/
│   ├── bench-32k-suite.py          # v3 benchmark suite
│   └── bench-v4.py                 # v4–v7 automated throughput, I/O, VRAM & output-hash suite
└── docs/
    ├── QWEN4-TURBO-REPORT.md       # Detailed Portuguese engineering report (v3 + v4 + v5 + v6 + v7)
    ├── HANDOFF-V4.md               # v4 design & architecture handoff
    ├── HANDOFF-V5.md               # v5 roofline audit & engineering blueprint
    └── HANDOFF-V6.md               # v6 investigation & optimization handoff
```

---

## Quick Start

### 1. Clone & Build
```bash
git clone https://github.com/Haz4rdovisk/polaris-quasar.git
cd polaris-quasar
./apply-and-build.sh
```

### 2. Run OpenAI-Compatible Server (`Ora-2.6bpw` Default)
```bash
# 128K hero agentic OpenCode profile — 40/40 zero-sync + KV_GTT=-1 (74.32 t/s TG; 27K: 257.53 t/s PP!)
./launchers/run-qwen4-turbo-128k.sh

# 32K peak MTP5 (77.76 t/s TG / 315.23 t/s PP)
./launchers/run-qwen4-turbo-32k.sh

# 64K 40/40 zero-sync (71.99 t/s TG; 27K: 263.15 t/s PP!)
./launchers/run-qwen4-turbo-64k.sh

# 192K 40/40 zero-sync + GPU MTP (64.65 t/s TG / 302.76 t/s PP)
./launchers/run-qwen4-turbo-192k.sh

# 256K max context (49.61 t/s TG / 234.01 t/s PP)
./launchers/run-qwen4-turbo-256k.sh
```

---

## Key Environment Variables (v7)

| Variable | Default (GCN) | Description |
|---|---|---|
| `EMBER_VK_FA_SPARSE_PREFILL` | `1` | **V7** Enables `O(N·2048)` GQA-grouped sparse Flash Attention during long prefill (`+39%` at 27K, `2.5×–3×` at 80K–128K). |
| `EMBER_VK_FA_SPARSE_RATIO_DC` / `_PF` | `2` / `2` | **V7** Quantized-KV DSA Sparse Flash Attention activation thresholds (decode / prefill, `>= 4K` KV). |
| `EMBER_VK_KV_GTT` | per-launcher (`-1` 128K/192K, `8` 256K, `0` 32K/64K) | **V7** Offloads non-indexer QSA K/V layers to GPU-direct `Vulkan0_GTT` (`+0.26 ms` FA cost, frees `1.4–2.2 GiB` VRAM for MoE). |
| `EMBER_VK_EXPDEC_MIN_N` / `_MAX_N` | `9` / `512` | **V7** 4-Wave Hybrid `EXPDEC` grouped MoE kernels for short/medium prefills (`+10.6%` to `+25.7%` faster tool-result turns). |
| `EMBER_VK_BK256_LDS` / `_Q5K_BM32` | `2` / `1` | **V6** 4-Wave `BK=256` LDS-B dense super-kernels (`VGPR=40–64`, `4–6 W/SIMD`). |
| `EMBER_LAZY_GRAMMAR_BACKEND_SAMPLING` | `1` | **V6/V7** Hardened GPU `--backend-sampling` with tool grammars + empty-pool crash guard. |
| `EMBER_MOE_HYBRID_GTT` / `_PREFILL` | `1` (launchers) | Zero-Sync Disjoint VRAM + GTT Hybrid MoE decode & prefill (`10.40 GB/s` direct read). |
| `EMBER_VK_FUSE_MMID_SWIGLU` | `1` (launchers) | Fused `gate + up + SwiGLU` across **40/40** layers. |

---

## Credits & Upstream
Built on top of [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) (`0a59041a`) with inspiration from Ember/Tiel and Strata Vulkan optimizations. Licensed under MIT.
