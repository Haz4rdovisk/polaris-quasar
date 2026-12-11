# Polaris Quasar v8

**77.17 t/s (`32K`) / 73.61 t/s (`128K`) / 67.13 t/s (`192K`!) / 47.41 t/s (`81K` filled!) generation & 316.67 t/s (`1.8K`) / 279.62 t/s (`27K`!) / 252.96 t/s (`81K`!) prefill on Qwen4-35B-A3B MoE (`Ora-2.6bpw`) — running on a 2018 AMD Radeon RX 590 (8 GB) + i7-7700 + 16 GB DDR4 (Vulkan / Mesa RADV).**

Supports **32K, 64K, 128K (`40/40` zero-sync, zero spill up to 100% full context!), 192K (`40/40` zero-sync + GPU MTP!), and 256K** context lengths within the RX 590's `7.75 GiB` VRAM ceiling, with strict `llama-perplexity` quality gating (**`0.0000%` Δ PPL across all gates** + verified 8K long-context PPL), fixed `8 MiB` Direct Compact Sparse Attention (`top_k_mask_i32`), `2.0–2.8×` faster FP32 Lightning Indexer, Adaptive MTP + GPU-offloaded `--presence-penalty`, and hardened GPU `--backend-sampling` with clean CPU grammar fallback for long OpenCode / Qwen4 tool-calling sessions.

> Full Portuguese engineering report: [`docs/QWEN4-TURBO-REPORT.md`](docs/QWEN4-TURBO-REPORT.md)

---

## Highlights & Measured Benchmarks (v8 vs v7, v6, v5, v4 & Baseline)

Tested on **AMD Radeon RX 590 8 GB** (Polaris10 / gfx803, SCLK 1545 MHz, MCLK pinned to 2000 MHz, Mesa RADV ACO), **Intel Core i7-7700** (4c/8t, 4.2 GHz), **16 GB DDR4**, **CachyOS Linux**, running **Qwen4-35B-A3B `Ora-2.6bpw`** (`oracomputing/Qwen4-35B-A3B-Ora-GGUF`, `9,000 MiB` MoE trunk + `Q4_0` PLE). All v8 runs include production `--backend-sampling --presence-penalty 0.35 --repeat-last-n 256` on GPU.

| Profile | Model | Context | Zero-Sync | KV (Placement) | MTP (`p_min`) | `1836t` PP | `1836t` TG | Long PP / TG | Peak VRAM / GTT |
|---|---|---:|---|---|---|---|---:|---:|---:|
| Initial baseline (before project) | ISTA | 8K | 0/40 | Q8/Q8 (VRAM) | 2 (`0`) | 170.88 t/s | 24.71 t/s | — | ~7.4 GiB |
| Quasar v4 — 32K | `OPT_V1` | 32K | 40/40 | Q4/Q4 (VRAM) | 5 (`0.5`) | 277.91 t/s | 51.89 t/s | `6.2K`: 224.09 / 28.91 | 7.39 GiB |
| Quasar v5 — 32K (`MTP5`) | `Ora-2.6bpw` | 32K | 40/40 | Q4/Q4 (VRAM) | 5 (`0.5`) | 316.35 t/s | 61.41 t/s | `6.2K`: 280.20 / 32.58 | 7.48 GiB |
| Quasar v6 — 32K (`MTP5`) | `Ora-2.6bpw` | 32K | 40/40 | Q4/Q4 (VRAM) | 5 (`0.5`) | 315.10 t/s | 77.26 t/s | `6.2K`: 281.55 / 36.67 | 7.49 GiB |
| Quasar v6 — 128K (`MTP5`) | `Ora-2.6bpw` | 128K | 40/40 | Q4/Q4 (VRAM) | 5 (`0.5`) | 315.13 t/s | 60.11 t/s | `27K`: 185.25 PP | 7.37 GiB |
| Quasar v7 — 32K (`MTP5`) | `Ora-2.6bpw` | 32K | 40/40 | Q4/Q4 (VRAM) | 5 (`0.5`) | 315.23 t/s | 77.76 t/s | `6.2K`: 266.30 / 35.18 | 7.36 GiB |
| Quasar v7 — 64K (`MTP5`) | `Ora-2.6bpw` | 64K | 40/40 | Q4/Q4 (VRAM) | 5 (`0.5`) | 316.88 t/s | 71.99 t/s | `27K`: 263.15 / 34.33 | 7.32 GiB |
| Quasar v7 — 128K (Hero) | `Ora-2.6bpw` | 128K | 40/40 | Q4/Q4 (`KV_GTT=-1`) | 5 (`0.5`) | 303.55 t/s | 74.32 t/s | `27K`: 257.53 / 34.55 (`81K`: spill 10.19 TG) | 7.39 GiB |
| Quasar v7 — 192K | `Ora-2.6bpw` | 192K | 40/40 | Q4/Q4 (`KV_GTT=-1`) | 5 (`0.5`) | 302.76 t/s | 64.65 t/s | — | 7.12 GiB |
| Quasar v7 — 256K | `Ora-2.6bpw` | 256K | 29/40 | Q4/Q4 (`KV_GTT=8`) | 5 (`0.5`) | 234.01 t/s | 49.61 t/s | — | 6.84 GiB |
| **Quasar v8 — 32K (Adaptive MTP6)** | **`Ora-2.6bpw`** | **32K** | **40/40** | **Q4/Q4 (VRAM)** | **Adaptive `2..6`** | **315.43 t/s** | **77.17 t/s** | **`6.2K`: 290.69 / 37.32** | **7.36 / 4.99 GiB** |
| **Quasar v8 — 64K (Adaptive MTP6)** | **`Ora-2.6bpw`** | **64K** | **40/40** | **Q4/Q4 (VRAM)** | **Adaptive `2..6`** | **315.19 t/s** | **70.53 t/s** | **`27K`: 279.62 / 37.84** | **7.16 / 5.59 GiB** |
| **Quasar v8 — 128K (Hero OpenCode)** | **`Ora-2.6bpw`** | **128K** | **40/40** | **Q4/Q4 (`KV_GTT=-1`)** | **Adaptive `2..6`** | **316.67 t/s** | **73.61 t/s** | **`27K`: 272.94 / 41.35**<br>**`81K`: 252.96 / 47.41** | **7.48 / 6.18 GiB** |
| **Quasar v8 — 192K (40/40 + GPU MTP!)** | **`Ora-2.6bpw`** | **192K** | **40/40** | **Q4/Q4 (`KV_GTT=-1`)** | **Adaptive `2..6`** | **314.07 t/s** | **67.13 t/s** | **`6.2K`: 288.92 / 33.61** | **7.02 / 7.13 GiB** |
| **Quasar v8 — 256K (Max Context)** | **`Ora-2.6bpw`** | **256K** | **29/40** | **Q4/Q4 (`KV_GTT=8`)** | **Adaptive `2..6`** | **289.13 t/s** | **53.64 t/s** | **`6.2K`: 261.45 / 29.49** | **6.96 / 6.36 GiB** |

**Key v8 gains over v7 (true 81K–128K full-depth zero-spill + real-world agentic workloads):**
- **81,159t Ultra-Long Context (`128K` Hero, `EMBER_QSA_DIRECT_SPARSE=1`):** Eliminated the `256–512 MiB` dense F16 QSA `sel` mask & VRAM spill crash -> **`252.96 t/s` PP** & **`47.41 t/s` TG** (**`4.65×` faster** than v7's `10.19 t/s` spill!), continuous 0.5s true peak **`7.482 GiB / 7.750 GiB` VRAM** (`+274 MiB` free headroom -> zero spill up to 100% full `131,072t`) and **`6.178 GiB / 7.780 GiB` GTT** (`0.0 MiB` disk reads!).
- **128K `27,053t` Long Context:** **`272.94 t/s` PP (`+6.0%` vs v7, `+47.3%` vs v6!)** & **`41.35 t/s` TG (`+19.7%` vs v7 `34.55`!)**.
- **64K `27,053t` Long Context:** **`279.62 t/s` PP (`+6.3%`)** & **`37.84 t/s` TG (`+10.2%`)**.
- **32K `6,238t` Context:** **`290.69 t/s` PP (`+9.2%`)** & **`37.32 t/s` TG (`+6.1%`)**.
- **192K & 256K Profiles:** `192K` jumps to **`314.07 PP (+3.7%) / 67.13 TG (+3.8%)`** (`40/40` zero-sync + GPU MTP); `256K` surges to **`289.13 PP (+23.6%!) / 53.64 TG (+8.1%!)`**.
- **GPU `--presence-penalty 0.35` with MTP (`EMBER_GPU_PENALTIES_MTP=1`):** Fixed upstream `llama-sampler.cpp` disabling `--backend-sampling` whenever `n_outputs_max_per_seq > 1` (`+16.8%` decode recovery: `53.22 -> 62.17 t/s`), unlocking zero-overhead anti-`<think>`-loop protection in production.
- **Short-Prefill `BK=256` (`EMBER_VK_BK256_MAX_N=32`):** `-7.8%` latency at `17t` (`463 -> 427 ms`) and `-4.0%` at `30t` (`474 -> 455 ms`) for tiny agentic follow-up prompts.
- **Grammar Detach Fix (`llama_sampler_backend_detach`):** Fixed a silent fallback bug when GPU `--backend-sampling` detaches to CPU for strict JSON schemas or triggered XML tool grammars (`chain->is_init` / `entry.is_backend` reset cleanly on detach).

### Quality Validation (`llama-perplexity`)

| Configuration | Context / Chunks | PPL | Δ vs Baseline |
|---|---|---:|---:|
| **Quasar v8 (`Ora-2.6bpw`) + PLE Q4_0 + KV Q8/Q4** (`KV_QUALITY=1`) | `-c 512`, 8 chunks | **`4.8816 ± 0.239`** | **`0.0000%`** |
| **Quasar v8 (`Ora-2.6bpw`) + PLE Q4_0 + KV Q4/Q4** (default) | `-c 512`, 8 chunks | **`4.8716 ± 0.239`** | **`0.0000%`** |
| **Quasar v8 (`Ora-2.6bpw`) Long-Context (`DIRECT_SPARSE=1`, `LI_OPT=1`)** | `-c 8192`, 2 chunks (`-ub 1024`) | **`3.7535`** (`<= 3.7574`) | **`-0.10%` (PASS)** |

---

## Core Engineering Optimizations

### 1. Direct Compact Sparse Indices (`EMBER_QSA_DIRECT_SPARSE=1` + `EMBER_VK_FA_DEQUANT_MAX_MIB=16`) — **New in v8 (`4.65×` faster at 81K, zero spill to 128K)**
- Replaced the `O(n_kv · n_tokens)` dense F16 QSA `sel` mask (`256 MiB` at `128K`, `512 MiB` at `256K`) + `flash_attn_sparse_compact` pass with a new single-pass deterministic bitonic-sort shader **`top_k_mask_i32.comp`** (`GGML_OP_TOP_K_MASK` I32 output `[n_sel=2051, n_tokens]` = **fixed `8 MiB` even at `256K`!**) consumed directly by `flash_attn.comp` (`QSA_DIRECT_SPARSE_IDX`).
- Gated at `n_kv >= 2 * n_sel` (`> 4102`) to keep fast dense FA up to `4K` and fixed `8 MiB` sparse from `5K..256K` (`max_diff = 4e-6` vs dense FA across `4.19M` elements), paired with `EMBER_VK_FA_DEQUANT_MAX_MIB=16` to prevent `prealloc_x` (`use_dequant_kv`) from permanently inflating to `128 MiB` at `64K+`.

### 2. 2.0×–2.8× Faster FP32 `LIGHTNING_INDEXER` (`EMBER_VK_LI_OPT=1`) — **New in v8**
- Added specialized prefill & decode shaders:
  - **`lightning_indexer_fp32_pf.comp`** (`n_tokens >= 16`): `BK=32, BT=64, D_CHUNK=32`, 2×4 register tiling, `vec4` loads, **`13,312 B` LDS** (vs `37,376 B`), **`3 subgroups/SIMD`**, 8× fewer global K reads (**`2.05×–2.12×` faster** at 2K–6K!).
  - **`lightning_indexer_fp32_dc.comp`** (`n_tokens < 16`): zero `k_tile` in LDS, 4 threads/key coalesced `vec4` loads, `subgroupShuffleXor` reduction, single barrier, **`16,896 B` LDS**, **`3 subgroups/SIMD`** (**`2.4×–2.8×` faster** at 27K: `173.2 -> 62.4 us`!).

### 3. Adaptive MTP (`EMBER_ADAPTIVE_MTP=1`) + GPU Penalties with MTP (`EMBER_GPU_PENALTIES_MTP=1`) — **New in v8 (`+16.8%` decode recovery, `+9.8%` code TG)**
- **`common/speculative.cpp`:** Per-sequence EWMA acceptance tracker (`alpha=0.25`, init `0.75`) dynamically scaling draft length `2 -> 3 -> 5 -> 6` (capped by `--spec-draft-n-max 6`), boosting high-acceptance code/repetitive spans (`mean len 6.30`) while cutting wasted verify work on high-entropy turns.
- **`src/llama-sampler.cpp`:** Removed the `n_outputs_max_per_seq > 1` gate blocking GPU `--backend-sampling` when `--presence-penalty` is enabled; reuses `inp_token_ids`/`inp_counts` per graph context and calls `ggml_dup(ctx, logits)` before in-place `ggml_set_rows` so inactive MTP rows aliasing row 0 never double-penalize row 0.

### 4. Short-Prefill `BK=256` (`EMBER_VK_BK256_MAX_N=32`), `--cache-ram 4096` & Grammar Detach Fix — **New in v8**
- Chunked `BK=256` dense dispatch for `n = 9..32` (`-7.8%` at `17t`, `-4.0%` at `30t`).
- Upgraded `--cache-ram` to `4096 MiB` (`64K/128K`), `3072 MiB` (`32K`), `2048 MiB` (`192K/256K`) so `81K` prompt states fit cleanly in RAM prefix cache.
- Added `llama_sampler_backend_detach()` in `src/llama-sampler.{h,cpp}` and `src/llama-context.cpp` so transitioning a slot from GPU `--backend-sampling` to CPU grammar sampling cleanly resets `chain->is_init` and `entry.is_backend` (validated on strict JSON schema, XML `tool_calls`, and `top_k=1` contradictory-prompt stress).

### 5. Inherited Core Stack (v3–v7)
- **v7:** Constant-time `O(N·2048)` Sparse Flash Attention Prefill (`EMBER_VK_FA_SPARSE_PREFILL=1`), GPU-Direct `Vulkan0_GTT` KV Cache (`EMBER_VK_KV_GTT`), 4-Wave Hybrid `EXPDEC` grouped MoE (`n=9..512`, `+10.6%..+25.7%` tool-result prefills), and empty-pool grammar crash guard.
- **v6:** 4-Wave `BK=256` LDS-B dense super-kernels (`VGPR=40–64`, `4–6 W/SIMD`), 4-Wave `IQ2_S` + `40/40` mixed-quant fused SwiGLU, `EMBER_LAZY_GRAMMAR_BACKEND_SAMPLING=1`, `EMBER_DECODE_RESERVE_N=8`, `EMBER_KV_PAD_LONG=1024`, `EMBER_MTP_DRAFT_VOCAB=65536`.
- **v3–v5:** Zero-Sync Disjoint VRAM + GTT Hybrid MoE Decode & Prefill (`10.40 GB/s` direct GTT read, `0 MiB` dup, `madvise` pageout), 2-hit CRF promotion, Quarter/Half-Wave reductions, FP32 Lightning Indexer, and `tools/gguf-surgical-quant`.

---

## Repository Structure

```text
polaris-quasar/
├── apply-and-build.sh              # Clones llama.cpp @ 0a59041, applies patch, builds binaries + tool
├── patches/
│   └── polaris-quasar.patch        # Complete v8 unified diff against ggml-org/llama.cpp@0a59041
├── shaders/                        # Modified & added Vulkan GLSL compute shaders (v3–v8, incl. top_k_mask_i32 & LI pf/dc)
├── tools/
│   ├── gguf-surgical-quant.cpp     # Streaming C++/OpenMP selective GGUF tensor requantizer
│   └── build-surgical-quant.sh     # Standalone build script for gguf-surgical-quant
├── launchers/
│   ├── run-qwen4-turbo-32k.sh      # 32K peak server (77.17 TG / 315.43 PP; 6.2K: 290.69 PP / 37.32 TG)
│   ├── run-qwen4-turbo-64k.sh      # 64K 40/40 zero-sync (70.53 TG / 315.19 PP; 27K: 279.62 PP / 37.84 TG)
│   ├── run-qwen4-turbo-128k.sh     # 128K hero OpenCode 40/40 zero-sync + KV_GTT=-1 (73.61 TG / 316.67 PP; 81K: 252.96 PP / 47.41 TG!)
│   ├── run-qwen4-turbo-192k.sh     # 192K 40/40 zero-sync + GPU MTP + KV_GTT=-1 (67.13 TG / 314.07 PP)
│   └── run-qwen4-turbo-256k.sh     # 256K max context + KV_GTT=8 (53.64 TG / 289.13 PP)
├── benchmarks/
│   ├── bench-32k-suite.py          # v3 benchmark suite
│   └── bench-v4.py                 # v4–v8 automated throughput, I/O, VRAM/GTT, long80k & output-hash suite
└── docs/
    ├── QWEN4-TURBO-REPORT.md       # Detailed Portuguese engineering report (v3 + v4 + v5 + v6 + v7 + v8)
    ├── HANDOFF-V4.md               # v4 design & architecture handoff
    ├── HANDOFF-V5.md               # v5 roofline audit & engineering blueprint
    ├── HANDOFF-V6.md               # v6 investigation & optimization handoff
    ├── HANDOFF-V7.md               # v7 investigation & optimization handoff
    └── HANDOFF-V8.md               # v8 investigation & optimization handoff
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
# 128K hero agentic OpenCode profile — 40/40 zero-sync + zero spill to 128K (81K: 252.96 PP / 47.41 TG!)
./launchers/run-qwen4-turbo-128k.sh

# 32K peak Adaptive MTP6 (77.17 t/s TG / 315.43 t/s PP; 6.2K: 290.69 PP / 37.32 TG)
./launchers/run-qwen4-turbo-32k.sh

# 64K 40/40 zero-sync (70.53 t/s TG; 27K: 279.62 PP / 37.84 TG!)
./launchers/run-qwen4-turbo-64k.sh

# 192K 40/40 zero-sync + GPU MTP (67.13 t/s TG / 314.07 t/s PP)
./launchers/run-qwen4-turbo-192k.sh

# 256K max context (53.64 t/s TG / 289.13 t/s PP)
./launchers/run-qwen4-turbo-256k.sh
```

---

## Key Environment Variables (v8)

| Variable | Default (GCN) | Description |
|---|---|---|
| `EMBER_QSA_DIRECT_SPARSE` | `1` | **V8** Direct compact I32 QSA sparse indices (`top_k_mask_i32.comp`, fixed `8 MiB` up to `256K`, eliminates `256–512 MiB` F16 `sel` mask & VRAM spill). |
| `EMBER_VK_FA_DEQUANT_MAX_MIB` | `16` (launchers) | **V8** Caps `prealloc_x` (`use_dequant_kv`) growth so `64K–128K` prefills stay strictly within RX 590 VRAM. |
| `EMBER_VK_LI_OPT` | `1` | **V8** Specialized prefill (`13 KiB` LDS, `2.1×`) & decode (`16 KiB` LDS, `2.4–2.8×`) FP32 Lightning Indexer kernels. |
| `EMBER_ADAPTIVE_MTP` | `1` | **V8** Per-sequence EWMA adaptive MTP draft length (`2..6`, capped by `--spec-draft-n-max`). |
| `EMBER_GPU_PENALTIES_MTP` | `1` | **V8** Enables GPU `--backend-sampling` with `--presence-penalty` under MTP (`+16.8%` decode recovery). |
| `EMBER_VK_BK256_MAX_N` | `32` (launchers) | **V8** Chunked `BK=256` dense dispatch for short prefills (`n=9..32`, `-7.8%` at `17t`). |
| `EMBER_VK_FA_SPARSE_PREFILL` | `1` | **V7** Constant-time `O(N·2048)` GQA-grouped sparse Flash Attention during long prefill. |
| `EMBER_VK_KV_GTT` | per-launcher (`-1` 128K/192K, `8` 256K, `0` 32K/64K) | **V7** Offloads non-indexer QSA K/V layers to GPU-direct `Vulkan0_GTT` (`+0.26 ms` FA cost, frees `1.4–2.2 GiB` VRAM for MoE). |
| `EMBER_VK_EXPDEC_MIN_N` / `_MAX_N` | `9` / `512` | **V7** 4-Wave Hybrid `EXPDEC` grouped MoE kernels for short/medium tool-result prefills. |
| `EMBER_LAZY_GRAMMAR_BACKEND_SAMPLING` | `1` | **V6–V8** Hardened GPU `--backend-sampling` with tool grammars, empty-pool guard & clean CPU detach. |
| `EMBER_MOE_HYBRID_GTT` / `_PREFILL` | `1` (launchers) | Zero-Sync Disjoint VRAM + GTT Hybrid MoE decode & prefill (`10.40 GB/s` direct read). |
| `EMBER_VK_FUSE_MMID_SWIGLU` | `1` (launchers) | Fused `gate + up + SwiGLU` across **40/40** layers. |

---

## Credits & Upstream
Built on top of [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) (`0a59041a`) with inspiration from Ember/Tiel and Strata Vulkan optimizations. Licensed under MIT.
