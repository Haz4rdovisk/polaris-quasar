# Polaris Quasar v5

**55.54 t/s (`MTP5`) / 56.39 t/s (`MTP7`) generation & 298.10 t/s prefill on Qwen4-35B-A3B MoE — running on a 2018 AMD Radeon RX 590 (8 GB) + i7-7700 + 16 GB DDR4 (Vulkan / Mesa RADV).**

Supports **32K, 64K, 128K, 192K, and 256K** context lengths within the RX 590's 7.75 GiB VRAM ceiling, with strict `llama-perplexity` quality gating (**`0.0000%` Δ PPL vs v3/v4**) and deterministic output verification.

> Full Portuguese engineering report: [`docs/QWEN4-TURBO-REPORT.md`](docs/QWEN4-TURBO-REPORT.md)

---

## Highlights & Measured Benchmarks (v5 vs v4, v3 & Baseline)

Tested on **AMD Radeon RX 590 8 GB** (Polaris10 / gfx803, SCLK 1545 MHz, MCLK pinned to 2000 MHz, Mesa RADV), **Intel Core i7-7700** (4c/8t, 4.2 GHz), **16 GB DDR4**, **CachyOS Linux**, running **Qwen4-35B-A3B ISTA GSQ-RCO IQ3_XXS (`OPT_V1`)** (`k=8` active experts preserved, all 123 MoE expert tensors and F32 routers preserved bit-exact).

| Profile | Context | Zero-Sync Layers | KV Cache | MTP (`p_min`) | `1836t` Prefill | `1836t` Decode | `6238t` Prefill | `6238t` Decode | Peak VRAM |
|---|---:|---|---|---|---:|---:|---:|---:|---:|
| Initial baseline (before project) | 8K | 0/40 | Q8/Q8 | 2 (`0`) | 170.88 t/s | 24.71 t/s | — | — | ~7.4 GiB |
| Baseline 32K (upstream engine, MCLK 2000) | 32K | 0/40 | Q8/Q8 | 2 (`0`) | 207.87 t/s | 20.74 t/s | 150.14 t/s | 18.11 t/s | ~7.3 GiB |
| Turbo v3 — 32K (Peak, `blk.40` GPU) | 32K | 0/40 | Q4/Q4 | 5 (`0.5`) | 244.01 t/s | 48.58 t/s | 214.98 t/s | 29.06 t/s | 7.38 GiB |
| Quasar v4 — 32K (Peak, `blk.40` GPU) | 32K | 40/40 | Q4/Q4 | 5 (`0.5`) | 277.91 t/s | 51.89 t/s | 224.09 t/s | 28.91 t/s | 7.39 GiB |
| **Quasar v5 — 32K (Peak `MTP5`, default)** | **32K** | **40/40** | **Q4/Q4** | **5 (`0.5`)** | **298.10 t/s** | **55.54 t/s** | **261.71 t/s** | **28.55 t/s** | **7.39 GiB** |
| **Quasar v5 — 32K (Max Peak `MTP7`)** | **32K** | **40/40** | **Q4/Q4** | **7 (`0.5`)** | **298.24 t/s** | **56.39 t/s** | **261.23 t/s** | **27.35 t/s** | **7.41 GiB** |
| **Quasar v5 — 32K (`MTP2` Steady)** | **32K** | **40/40** | **Q4/Q4** | **2 (`0`)** | **296.83 t/s** | **48.50 t/s** | **261.17 t/s** | **33.06 t/s** | **7.38 GiB** |
| **Quasar v5 — 64K (Daily Driver, 40/40)** | **64K** | **40/40** | **Q4/Q4** | **5 (`0.5`)** | **295.55 t/s** | **51.77 t/s** | — | — | **7.48 GiB** |
| **Quasar v5 — 64K (Real `27,053t` Prompt)** | **64K** | **40/40** | **Q4/Q4** | **5 (`0.5`)** | **190.08 t/s** *(27K)* | **22.91 t/s** *(27K)* | — | — | **7.59 GiB** |
| **Quasar v5 — 128K (Long Agentic)** | **128K** | **33/40** | **Q4/Q4** | **5 (`0.5`)** | **241.66 t/s*** | **42.86 t/s** | — | — | **7.40 GiB** |
| **Quasar v5 — 192K (Safe)** | **192K** | **26/40** | **Q4/Q4** | **5 (`0.5`)** | **218.72 t/s*** | **36.60 t/s** | — | — | **7.09 GiB** |
| **Quasar v5 — 256K (Max Context)** | **256K** | **23/40** | **Q4/Q4** | **5 (`0.5`)** | **250.20 t/s** | **32.22 t/s** | — | — | **7.82 GiB** |

*\*128K/192K PP measured with 91–120 MiB cold disk read on non-hybrid fallback layers; TG still improved across every single context.*

**Key v5 gains over v4 (`0.0000%` Δ PPL):**
- **32K `MTP5`:** `51.89 -> 55.54 t/s` TG (**`+7.0%`**), `277.91 -> 298.10 t/s` PP (**`+7.3%`**), `6238t` PP `224.09 -> 261.71 t/s` (**`+16.8%`**)
- **32K `MTP7` (enabled by 2.3× faster draft):** **`56.39 t/s`** TG (**`+8.7%`** vs v4 MTP5) & **`298.24 t/s`** PP
- **32K `MTP2` Steady:** `46.99 -> 48.50 t/s` TG, `279.48 -> 296.83 t/s` PP, `6238t` **`261.17 PP / 33.06 TG`** (100% bit-exact hash `85f3aeba3d573e7d`)
- **64K Daily (`40/40` zero-sync):** `49.34 -> 51.77 t/s` TG (**`+4.9%`** — matching v4's 32K speed at double the context!), `277.75 -> 295.55 t/s` PP (**`+6.4%`**), `27K` prompt `187.21 -> 190.08 t/s` PP (100% bit-exact hash `a30d859cb04c61ce`)
- **128K / 192K / 256K:** TG improved across all long contexts (`41.85 -> 42.86`, `34.70 -> 36.60`, **`28.88 -> 32.22 t/s` (+11.6%)**), and **256K PP surged `201.84 -> 250.20 t/s` (+24.0%!)**
- **RX 590 Effective Roofline Utilization:** Decode `MTP5/7` reached **`50.6%–51.4%`** (up from `47.3%` in v4), Prefill `1836t` reached **`71.0%`** (up from `66.1%` in v4).

### Quality Validation (`llama-perplexity`, 8 chunks `-c 512`, `k=8`)

| Configuration | PPL | Δ vs Original | Δ vs v3/v4 |
|---|---:|---:|---:|
| Original ISTA + PLE BF16 + KV Q8/Q8 | `4.6087` | `0.00%` | — |
| Original ISTA + PLE Q4_0 + KV Q8/Q8 | `4.6144` | `+0.12%` | — |
| **Quasar v5 (`OPT_V1`) + PLE Q4_0 + KV Q8/Q4** (`KV_QUALITY=1`) | **`4.6932`** | **`+1.83%`** | **`0.0000%`** |
| **Quasar v5 (`OPT_V1`) + PLE Q4_0 + KV Q4/Q4** (default) | **`4.7630`** | **`+3.35%`** | **`0.0000%`** |

---

## Core Engineering Optimizations

### 1. Zero-Sync Hybrid GTT Prefill (`EMBER_MOE_HYBRID_PREFILL=1`) — **New in v5**
- Extends the disjoint VRAM + GTT cold-bank architecture (`count_experts.comp` bit-31 tagging + `HYBRID_COLD_BANK` in `mul_mm.comp` & `mul_mm_funcs.glsl` across all 6 MoE quant types: `IQ3_S`, `IQ2_S`, `IQ3_XXS`, `IQ2_XXS`, `IQ2_XS`, `IQ1_M`) to **large-batch prefill (`n > 8`)**.
- Eliminates **246 synchronous CPU↔GPU graph splits** and `7.0 GiB/ubatch` staging copies during prefill — executing all 40 hybrid MoE layers in a **single continuous Vulkan graph**, boosting `1836t` PP to **`298.10 t/s`** (`+20.2 t/s`), `6238t` PP to **`261.71 t/s`** (`+37.6 t/s`), and `256K` PP to **`250.20 t/s`** (`+48.4 t/s`) with **100% bit-exact precision**.

### 2. Zero-Copy MTP Draft Vocab Slicing (`EMBER_MTP_DRAFT_VOCAB=98304`) & Fast Top-K Draft Sampler (`EMBER_FAST_DRAFT_SAMPLE=1`) — **New in v5**
- **Zero-Copy Draft LM Head (`0 MiB` extra VRAM):** Qwen4's `248,320`-token vocabulary packs Latin/English/Code/Portuguese into `[0..98303]` (`39.6%` of `272.81 MiB`), while `[98304..248319]` (`60.4%`) is ~90–95% CJK/Cyrillic/Arabic. Slicing `model.output` via `ggml_view_2d` inside `graph_mtp` ONLY cuts `blk.40` draft LM Head latency from `160 ms -> 62 ms` (**2.3× faster draft steps, `1.37 ms/step`**) while keeping **100.00% draft acceptance (`105/105`, mean len `6.00`)** and full `248,320`-vocab target verification (**`0.0000%` Δ PPL**).
- **Fast Top-K Draft Sampler (`common/speculative.cpp`) + One-Time `-INFINITY` Fill (`src/llama-context.cpp`):** Replaces the `3 MiB` `llama_token_data[248320]` allocation + `std::nth_element` on CPU per draft step with a direct linear AVX2 top-10 scan over `98,304` floats (or pure `argmax` when `p_min == 0`), plus `--backend-sampling` on the target context.

### 3. 100% Trunk Fused SwiGLU (`40/40` Layers) & Polaris10 Wide-Batch Kernel Fixes — **New in v5**
- **40/40 Fused SwiGLU + Hybrid GTT:** Expanded single-pass fused `gate + up + SwiGLU` shaders from 30 `IQ3_S` layers (v4) to **all 6 MoE quant types** (`IQ3_S`, `IQ2_S`, `IQ3_XXS`, `IQ2_XXS`, `IQ2_XS`, `IQ1_M` — **100% of trunk MoE layers**, bit-exact FMA ordering).
- **Fixed `#if NUM_COLS <= 4` Spec-Constant Bug (`q4_k`, `q5_k`, `q6_k`):** `NUM_COLS` is a SPIR-V `constant_id`, not a preprocessor macro — fixing it to runtime `if (NUM_COLS <= 2u && NUM_ROWS > 1u)` while preserving `rm_kq = 4` cut `LM Head Q4_K (n=6)` from `124.86 -> 105.47 ms` (**`-19.4 ms`, `1.18×`**) and dense `Q4_K` by `-4.5 ms`.
- **Polaris10 Narrow-N Tiled `IQ4_XS` (`BM=32, BN=8, BK=32`):** Routes `IQ4_XS` at `n=5..8` to a dedicated LDS-shared GEMM tile, cutting `IQ4_XS` decode time from `157.44 -> 124.8 ms` (**`-32.6 ms`**).

### 4. Zero-Sync Disjoint VRAM + GTT Hybrid MoE (`EMBER_MOE_HYBRID_GTT=1`, from v4)
- Direct Polaris10 shader read from native `Vulkan_Host` GTT (`VM_ALWAYS_VALID`) at **`10.40 GB/s`** (**99.5%** of PCIe 3.0 x16 effective wire speed), disjointly partitioned (`0 MiB` duplicated) between VRAM (`n_hot`) and GTT (`n_cold`), with async end-of-step 2-hit CRF promotion (`~0.2 ms/step`) and true Linux `madvise(MADV_PAGEOUT) + madvise(MADV_DONTNEED)` mmap eviction (eliminating 16 GiB RAM OOMs).

### 5. Polaris / GCN Wave64 Quarter/Half-Wave Reductions & Surgical Model/PLE Quantization (`tools/gguf-surgical-quant.cpp`, from v3)
- `4×16` / `2×32` `subgroupClusteredAdd` reductions (`2.46×` on `ffn_down`, `1.90×` on `hc_*_up`), FP32 QSA Lightning Indexer, PLE `BF16 -> Q4_0` (`38.15 -> 10.73 GiB`, `+0.12%` Δ PPL), and Surgical `OPT_V1` (`13.69 GiB`, `+346 MiB` VRAM freed, all 123 MoE tensors & F32 routers preserved byte-exact).

---

## Repository Structure

```text
polaris-quasar/
├── apply-and-build.sh              # Clones llama.cpp @ 0a59041, applies patch, builds binaries + tool
├── patches/
│   └── polaris-quasar.patch        # Complete v5 unified diff against ggml-org/llama.cpp@0a59041
├── shaders/                        # Modified & added Vulkan GLSL compute shaders (v3 + v4 + v5)
├── tools/
│   ├── gguf-surgical-quant.cpp     # Streaming C++/OpenMP selective GGUF tensor requantizer
│   └── build-surgical-quant.sh     # Standalone build script for gguf-surgical-quant
├── launchers/
│   ├── run-qwen4-turbo-32k.sh      # 32K OpenAI-compatible server (55.54 TG / 298.10 PP; MTP7: 56.39 TG; MTP2: 48.50 TG)
│   ├── run-qwen4-turbo-64k.sh      # 64K daily driver 40/40 zero-sync (51.77 TG / 295.55 PP; 27K: 190.08 PP / 22.91 TG)
│   ├── run-qwen4-turbo-128k.sh     # 128K long-context agentic (42.86 TG)
│   ├── run-qwen4-turbo-192k.sh     # 192K safe profile (36.60 TG)
│   └── run-qwen4-turbo-256k.sh     # 256K max context (32.22 TG / 250.20 PP)
├── benchmarks/
│   ├── bench-32k-suite.py          # v3 benchmark suite
│   └── bench-v4.py                 # v4/v5 automated throughput, I/O, VRAM & output-hash suite
└── docs/
    ├── QWEN4-TURBO-REPORT.md       # Detailed Portuguese engineering report (v3 + v4 + v5 + roofline)
    ├── HANDOFF-V4.md               # v4 design & architecture handoff
    └── HANDOFF-V5.md               # RX 590 hardware roofline audit & v5 engineering blueprint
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
# 64K daily driver — 40/40 zero-sync (51.77 t/s TG / 295.55 t/s PP)
MODEL=/path/to/Qwen4-35B-A3B-ISTA-OPT-00001-of-00002.gguf \
PLE=/path/to/Qwen4-35B-A3B-ngram-Q4_0.gguf \
BIN_DIR=$PWD/llama.cpp/build/bin \
./launchers/run-qwen4-turbo-64k.sh

# 32K peak MTP5 (55.54 t/s TG / 298.10 t/s PP)
./launchers/run-qwen4-turbo-32k.sh

# 32K max peak MTP7 (56.39 t/s TG / 298.24 t/s PP)
MTP_DRAFT=7 ./launchers/run-qwen4-turbo-32k.sh

# 32K max steady decode on high-entropy prompts (48.50 t/s @ 1.8K, 33.06 t/s @ 6.2K)
MTP_DRAFT=2 MTP_PMIN=0 ./launchers/run-qwen4-turbo-32k.sh

# High-quality KV mode (Q8/Q4, Δ PPL = +1.83% vs original) or full CJK/multilingual draft vocab
KV_QUALITY=1 ./launchers/run-qwen4-turbo-32k.sh
DRAFT_VOCAB=0 ./launchers/run-qwen4-turbo-32k.sh
```

---

## Key Environment Variables

| Variable | Default | Description |
|---|---|---|
| `EMBER_MOE_HYBRID_GTT` | `0` (`1` in v5 launchers) | Enables Zero-Sync Disjoint VRAM + GTT Hybrid MoE (`10.4 GB/s` direct GPU read, `0 MiB` duplication). |
| `EMBER_MOE_HYBRID_PREFILL` | `1` (when hybrid active) | Enables **V5 Zero-Sync Hybrid GTT Prefill** (`mul_mm` direct cold-bank read, eliminating 246 prefill splits & 7 GiB staging copies). |
| `EMBER_MTP_DRAFT_VOCAB` | `98304` (`0` = full 248K) | **V5 Zero-copy MTP draft vocab slice** (`0 MiB` extra VRAM, 2.3× faster `blk.40` draft; target always verifies all 248,320 tokens). Set `0` for CJK-heavy workloads. |
| `EMBER_FAST_DRAFT_SAMPLE` | `1` | **V5 Fast AVX2 top-10 / argmax draft sampler** in `common/speculative.cpp` (eliminates 3 MiB CPU alloc/sort per draft step). |
| `EMBER_VK_FUSE_MMID_SWIGLU` | `0` (`1` in v5 launchers) | Fuses `MUL_MAT_ID(gate) + MUL_MAT_ID(up) + SwiGLU` across **all 40/40 trunk layers** (`IQ3_S`, `IQ2_S`, `IQ3_XXS`, `IQ2_XXS`, `IQ2_XS`, `IQ1_M`). |
| `EMBER_VK_GTT_EXPERTS_MIB` | `0` | Budget (MiB) for native `Vulkan_Host` GTT slabs (`VM_ALWAYS_VALID`): `7040` (32K), `7360` (64K 40/40), `7000` (128K), `5632` (192K), `5120` (256K). |
| `EMBER_MOE_HYBRID_MIN_CRF_ABS` | `1.5` | 2-hit CRF admission threshold for promoting cold GTT experts into VRAM. |
| `EMBER_MOE_HYBRID_MIN_CRF_RATIO` | `1.05` | Minimum CRF advantage required to swap a cold expert over the coldest hot VRAM slot. |
| `EMBER_MOE_HYBRID_MAX_SWAPS_PER_LAYER` | `4` | Per-layer cap on async VRAM↔GTT swaps per decode step. |
| `EMBER_MOE_HYBRID_HALF_LIFE` | `64` | CRF exponential decay half-life (in decode steps). |
| `EMBER_VK_ASYNC_STAGING` | `1` | Enables the async Vulkan staging ring (`64 MiB`) for non-hybrid fallback layers (128K–256K). |
| `EMBER_VK_HALFWAVE_K2` | `1` | Enables quarter-wave (`k=256`) and half-wave (`k=512`) clustered reductions for `Q4_K`/`Q6_K`. |
| `GGML_VK_ASYNC_USE_TRANSFER_QUEUE` | `0` (`1` in launchers) | Overlaps SDMA transfers with compute on Vulkan transfer queue. |
| `EMBER_MOE_SKIP_MTP` | `1` | Skips allocating target MoE cache slots for draft-only MTP layers (`il >= n_layer`), reclaiming `~162 MiB` VRAM. |

---

## Credits & Upstream
Built on top of [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) (`0a59041a`) with inspiration from Ember/Tiel Vulkan optimizations. Licensed under MIT.
