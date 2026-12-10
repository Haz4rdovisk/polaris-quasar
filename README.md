# Polaris Quasar v6

**77.26 t/s (`MTP5`) / 78.75 t/s (`MTP7`) generation & 315.10 t/s prefill on Qwen4-35B-A3B MoE (`Ora-2.6bpw`) — running on a 2018 AMD Radeon RX 590 (8 GB) + i7-7700 + 16 GB DDR4 (Vulkan / Mesa RADV).**

Supports **32K, 64K, 128K (`40/40` zero-sync!), 192K, and 256K** context lengths within the RX 590's `7.75 GiB` VRAM ceiling, with strict `llama-perplexity` quality gating (**`0.0000%` Δ PPL across all 3 gates**), deterministic output hashes, and full GPU `--backend-sampling` even with OpenCode / Qwen4 tool-calling grammars.

> Full Portuguese engineering report: [`docs/QWEN4-TURBO-REPORT.md`](docs/QWEN4-TURBO-REPORT.md)

---

## Highlights & Measured Benchmarks (v6 vs v5, v4 & Baseline)

Tested on **AMD Radeon RX 590 8 GB** (Polaris10 / gfx803, SCLK 1545 MHz, MCLK pinned to 2000 MHz, Mesa RADV ACO), **Intel Core i7-7700** (4c/8t, 4.2 GHz), **16 GB DDR4**, **CachyOS Linux**, running **Qwen4-35B-A3B `Ora-2.6bpw`** (`oracomputing/Qwen4-35B-A3B-Ora-GGUF`, `9,000 MiB` MoE trunk + `Q4_0` PLE) and verified on **`OPT_V1`**.

| Profile | Model | Context | Zero-Sync | KV | MTP (`p_min`) | `1836t` PP | `1836t` TG | Long PP / TG | Peak VRAM |
|---|---|---:|---|---|---|---:|---:|---:|---:|
| Initial baseline (before project) | ISTA | 8K | 0/40 | Q8/Q8 | 2 (`0`) | 170.88 t/s | 24.71 t/s | — | ~7.4 GiB |
| Quasar v4 — 32K | `OPT_V1` | 32K | 40/40 | Q4/Q4 | 5 (`0.5`) | 277.91 t/s | 51.89 t/s | `6.2K`: 224.09 / 28.91 | 7.39 GiB |
| Quasar v5 — 32K (`MTP5`) | `OPT_V1` | 32K | 40/40 | Q4/Q4 | 5 (`0.5`) | 298.10 t/s | 55.54 t/s | `6.2K`: 261.71 / 28.55 | 7.39 GiB |
| Quasar v5 — 32K (`MTP5`) | `Ora-2.6bpw` | 32K | 40/40 | Q4/Q4 | 5 (`0.5`) | 316.35 t/s | 61.41 t/s | `6.2K`: 280.20 / 32.58 | 7.48 GiB |
| **Quasar v6 — 32K (`MTP5`, default)** | **`Ora-2.6bpw`** | **32K** | **40/40** | **Q4/Q4** | **5 (`0.5`)** | **315.10 t/s** | **77.26 t/s** | **`6.2K`: 281.55 / 36.67** | **7.49 GiB** |
| **Quasar v6 — 32K (Peak `MTP7`)** | **`Ora-2.6bpw`** | **32K** | **40/40** | **Q4/Q4** | **7 (`0.5`)** | **314.84 t/s** | **78.75 t/s** | **`6.2K`: 280.66 / 35.13** | **7.48 GiB** |
| **Quasar v6 — 32K (`MTP2` Steady)** | **`Ora-2.6bpw`** | **32K** | **40/40** | **Q4/Q4** | **2 (`0`)** | **314.65 t/s** | **62.54 t/s** | **`6.2K`: 281.49 / 41.47** | **7.49 GiB** |
| **Quasar v6 — 64K (Daily Driver)** | **`Ora-2.6bpw`** | **64K** | **40/40** | **Q4/Q4** | **5 (`0.5`)** | **315.82 t/s** | **74.27 t/s** | **`27K`: 213.71 / 37.99** | **7.59 GiB** |
| **Quasar v6 — 128K (40/40 Zero-Sync)** | **`Ora-2.6bpw`** | **128K** | **40/40** | **Q4/Q4** | **5 (`0.5`)** | **315.13 t/s** | **60.11 t/s** | *(c=3328: 61.85 TG)* | **7.37 GiB** |
| **Quasar v6 — 192K (Safe)** | **`Ora-2.6bpw`** | **192K** | **36/40** | **Q4/Q4** | **5 (`0.5`)** | **282.40 t/s** | **49.74 t/s** | *(0.0 MiB disk read)* | **6.69 GiB** |
| **Quasar v6 — 256K (Max Context)** | **`Ora-2.6bpw`** | **256K** | **31/40** | **Q4/Q4** | **5 (`0.5`)** | **274.36 t/s** | **44.00 t/s** | *(0.0 MiB disk read)* | **6.86 GiB** |
| **Quasar v6 — 32K (`OPT_V1` sanity)** | **`OPT_V1`** | **32K** | **40/40** | **Q4/Q4** | **5 (`0.5`)** | **296.59 t/s** | **56.91 t/s** | — | **7.40 GiB** |

**Key v6 gains over v5 (`0.0000%` Δ PPL):**
- **32K `MTP5`:** `55.54 (v5 OPT_V1) -> 61.41 (v5 Ora) ->` **`77.26 t/s` (`+39.1%` vs v5 OPT_V1, `+25.8%` vs v5 Ora)**!
- **32K `MTP7`:** **`78.75 t/s`!!** (`+39.7%` vs v5 OPT_V1 `56.39 t/s`)
- **32K `MTP2` Steady (`long4k`):** `33.06 ->` **`41.47 t/s` (`+25.4%` vs v5 OPT_V1, `+30.7%` vs v5 Ora)**!
- **64K Real `27,053t` Prompt:** `190.08 PP / 22.91 TG ->` **`213.71 PP / 37.99 TG` (`+65.8%` TG @ 27K!!)**
- **128K (`40/40` Zero-Sync):** `42.86 ->` **`60.11 t/s` (`+40.2%`, full `315.13 t/s` PP!)**
- **192K / 256K:** `36.60 ->` **`49.74 t/s` (`+35.9%`)** and `32.22 ->` **`44.00 t/s` (`+36.6%`, `274.36 t/s` PP, `0.0 MiB` disk read!)**

### Quality Validation (`llama-perplexity`, 8 chunks `-c 512`, `k=8`)

| Configuration | PPL | Δ vs Baseline |
|---|---:|---:|
| **Quasar v6 (`Ora-2.6bpw`) + PLE Q4_0 + KV Q8/Q4** (`KV_QUALITY=1`) | **`4.8816 ± 0.239`** | **`0.0000%`** |
| **Quasar v6 (`Ora-2.6bpw`) + PLE Q4_0 + KV Q4/Q4** (default) | **`4.8716 ± 0.239`** | **`0.0000%`** |
| **Quasar v6 (`OPT_V1`) + PLE Q4_0 + KV Q4/Q4** | **`4.7630 ± 0.232`** | **`0.0000%`** |

---

## Core Engineering Optimizations

### 1. 4-Wave `BK=256` LDS-B Super-Kernels (Dense `n=2..8`) — **New in v6 (`+12.7 t/s`)**
- Replaced 1-Wave `VGPR=256 (1 W/SIMD)` dense decode kernels across all major dense quant types (`IQ4_XS`, `IQ3_S`, `Q5_K` (`BM=16` & 2-rows/thread `BM=32`), `Q4_K`, `Q8_0`) with 4-Wave (`256`-thread) `BK=256` kernels that cooperatively stage activation `B` into bank-conflict-free LDS (`s_b[NUM_COLS][264]`), decode each superblock once, and reduce in hardware via `subgroupClusteredAdd`.
- RADV ACO verified drop from **`VGPR=256 (1 W/SIMD, 60 KB)`** down to **`VGPR=40–64 (4–6 W/SIMD, 2–5 KB, 0 spills)`**, cutting `IQ4_XS m=12288 n=6` by **`2.7×`** (`195.1 -> 72.4 ms`), `Q5_K` LM Head by `-35 ms`, and `Q8_0 hc_up` by `-32 ms`.

### 2. 4-Wave Multi-Wave LDS-Shared `IQ2_S` + `40/40` Mixed-Quant Fused SwiGLU — **New in v6 (`+1.8 t/s`)**
- Upgraded `mul_mat_vec_id_iq2_s_swiglu.comp` and added `mul_mat_vec_id_iq2_s_4w.comp` so 4 Wave64s (`256` threads) share ONE `8 KiB` `iq2s_grid[1024]` table in LDS (`2 KiB/wave`), doubling occupancy on Polaris10 from **`2 -> 4 Waves/SIMD` (`VGPR=64, 0 spills`)**.
- Added `mul_mat_vec_id_mixed_swiglu.comp` (3 4-Wave SPIR-V variants for `IQ2_XXS/XS`, `IQ2_XS/S`, `IQ2_S/XS`), bringing `Ora-2.6bpw` from `25/40` to **`40/40` (100%) fused MoE SwiGLU layers** (`0.0 ms` unfused gate+up!).

### 3. Quantized-KV Sparse Flash Attention Thresholds (`EMBER_VK_FA_SPARSE_RATIO_DC=2`, `_PF=4`) — **New in v6**
- Upstream `ggml-vulkan.cpp` hardcoded `min_ratio = 16` for quantized KV, keeping DSA sparse attention disabled up to `32,832` KV tokens. Tuning AMD GCN thresholds to `DC=2` (`>= 4K` KV) and `PF=4` (`>= 8K` KV) enables sparse Flash Attention across `64K–256K` prompts (`full27k`: `190 -> 213.7 t/s` PP, `22.9 -> 38.0 t/s` TG).

### 4. Production Agentic Hardening (OpenCode / Tool-Calling / Long-Context) — **New in v6**
- **Full GPU `--backend-sampling` with Tool Grammars (`EMBER_LAZY_GRAMMAR_BACKEND_SAMPLING=1`):** Qwen4's XML tool parser (`qwen3-coder.cpp`) sets `grammar_lazy = false`, which previously disabled `--backend-sampling` on 99.3% of OpenCode turns. V6 keeps GPU sampling active with `O(1)` single-token grammar validation, GPU top-K pool fallback, and automatic CPU fallback — verified live with `temp=1.0`, `--reasoning on`, and JSON/XML tool calls (`0` warnings, `100%` valid `tool_calls`).
- **Decode Graph Pre-Reserve (`EMBER_DECODE_RESERVE_N=8`) & Long-Context KV Padding (`EMBER_KV_PAD_LONG=1024`):** Eliminates staircase `same-size` graph reallocations / GPU syncs during oscillating MTP decode (`n=2..8`).
- **Zero-Copy MTP Draft Vocab `65536` (`EMBER_MTP_DRAFT_VOCAB=65536`):** Cuts draft LM Head latency by `-33%` vs V5 (`98304`) with identical `0.981` / `0.766` acceptance and `0.0000%` Δ PPL.
- **Prompt Prefix RAM Cache (`--cache-ram 1024` / `512`):** Enabled by default in V6 launchers (`Ora-2.6bpw` frees `2.55 GiB` RAM), achieving **`98.9%` prefix cache hit** even after auxiliary requests evict the active slot.

### 5. Inherited Core Stack (v3 + v4 + v5)
- Zero-Sync Disjoint VRAM + GTT Hybrid MoE Decode & Prefill (`10.40 GB/s` direct GTT read, `0 MiB` dup, `madvise` pageout), 2-hit CRF promotion, Polaris10 Quarter/Half-Wave reductions, FP32 Lightning Indexer, and `tools/gguf-surgical-quant`.

---

## Repository Structure

```text
polaris-quasar/
├── apply-and-build.sh              # Clones llama.cpp @ 0a59041, applies patch, builds binaries + tool
├── patches/
│   └── polaris-quasar.patch        # Complete v6 unified diff against ggml-org/llama.cpp@0a59041
├── shaders/                        # Modified & added Vulkan GLSL compute shaders (v3–v6, incl. BK=256 & 4W IQ2_S/Mixed)
├── tools/
│   ├── gguf-surgical-quant.cpp     # Streaming C++/OpenMP selective GGUF tensor requantizer
│   └── build-surgical-quant.sh     # Standalone build script for gguf-surgical-quant
├── launchers/
│   ├── run-qwen4-turbo-32k.sh      # 32K OpenAI-compatible server (77.26 TG / 315.10 PP; MTP7: 78.75 TG; MTP2 6.2K: 41.47 TG)
│   ├── run-qwen4-turbo-64k.sh      # 64K daily driver 40/40 zero-sync (74.27 TG / 315.82 PP; 27K: 213.71 PP / 37.99 TG)
│   ├── run-qwen4-turbo-128k.sh     # 128K 40/40 zero-sync agentic (60.11 TG / 315.13 PP)
│   ├── run-qwen4-turbo-192k.sh     # 192K safe profile (49.74 TG / 282.40 PP)
│   └── run-qwen4-turbo-256k.sh     # 256K max context (44.00 TG / 274.36 PP)
├── benchmarks/
│   ├── bench-32k-suite.py          # v3 benchmark suite
│   └── bench-v4.py                 # v4/v5/v6 automated throughput, I/O, VRAM & output-hash suite
└── docs/
    ├── QWEN4-TURBO-REPORT.md       # Detailed Portuguese engineering report (v3 + v4 + v5 + v6)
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
# 32K peak MTP5 (77.26 t/s TG / 315.10 t/s PP)
./launchers/run-qwen4-turbo-32k.sh

# 32K max peak MTP7 (78.75 t/s TG / 314.84 t/s PP)
MTP_DRAFT=7 ./launchers/run-qwen4-turbo-32k.sh

# 32K steady long-context decode (41.47 t/s @ 6.2K)
MTP_DRAFT=2 MTP_PMIN=0 ./launchers/run-qwen4-turbo-32k.sh

# 64K daily driver — 40/40 zero-sync (74.27 t/s TG; 27K: 213.71 PP / 37.99 TG)
./launchers/run-qwen4-turbo-64k.sh

# 128K long agentic — 40/40 zero-sync (60.11 t/s TG / 315.13 t/s PP)
./launchers/run-qwen4-turbo-128k.sh

# 192K / 256K max context (49.74 t/s / 44.00 t/s, 0.0 MiB disk read)
./launchers/run-qwen4-turbo-192k.sh
./launchers/run-qwen4-turbo-256k.sh

# Optional: high-quality KV (Q8/Q4) or full CJK/multilingual draft vocab
KV_QUALITY=1 ./launchers/run-qwen4-turbo-64k.sh
DRAFT_VOCAB=0 ./launchers/run-qwen4-turbo-64k.sh
```

---

## Key Environment Variables (v6)

| Variable | Default (GCN) | Description |
|---|---|---|
| `EMBER_VK_BK256_LDS` | `2` | **V6** 4-Wave `BK=256` LDS-B super-kernels for `n >= 2` (`IQ4_XS`, `IQ3_S`, `Q5_K`, `Q4_K`, `Q8_0`). |
| `EMBER_VK_BK256_Q5K_BM32` | `1` | **V6** 2-rows/thread `BM=32` `Q5_K` `BK=256` kernel (`VGPR=64`, `4 W/SIMD`, halves L2 B traffic & barriers). |
| `EMBER_VK_FA_SPARSE_RATIO_DC` / `_PF` | `2` / `4` | **V6** Quantized-KV DSA Sparse Flash Attention activation thresholds (decode / prefill). |
| `EMBER_LAZY_GRAMMAR_BACKEND_SAMPLING` | `1` | **V6** Keeps GPU `--backend-sampling` active with tool/JSON grammars (`O(1)` token check + top-K fallback). |
| `EMBER_DECODE_RESERVE_N` / `EMBER_KV_PAD_LONG` | `8` / `1024` | **V6** Pre-reserves decode graphs at `n=8` and pads KV `> 4096` to `1024` to prevent graph realloc stalls. |
| `EMBER_MTP_DRAFT_VOCAB` | `65536` (`0` = 248K) | **V6** Zero-copy MTP draft LM Head vocab slice (`0 MiB` extra VRAM, `0.0000%` Δ PPL). |
| `EMBER_MOE_HYBRID_GTT` / `_PREFILL` | `1` (launchers) | Zero-Sync Disjoint VRAM + GTT Hybrid MoE decode & prefill (`10.40 GB/s` direct read). |
| `EMBER_VK_FUSE_MMID_SWIGLU` | `1` (launchers) | Fused `gate + up + SwiGLU` across **40/40** layers (incl. V6 4-Wave `IQ2_S` & 3 mixed-quant shaders). |
| `EMBER_VK_GTT_EXPERTS_MIB` | per-launcher | Native `Vulkan_Host` GTT slab budget (`5000` 32K, `5200` 64K, `6000` 128K/192K, `5500` 256K). |

---

## Credits & Upstream
Built on top of [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) (`0a59041a`) with inspiration from Ember/Tiel and Strata Vulkan optimizations. Licensed under MIT.
