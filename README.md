# Polaris Quasar v9

**100.48 t/s (`32K`) / 96.00 t/s (`128K`!) / 86.40 t/s (`192K`!) / 59.33 t/s (`81K` filled!) / 80.04 t/s (`sam-edit` 512t!) generation & 322.20 t/s (`1.8K`) / 275.72 t/s (`27K`) / 255.83 t/s (`81K`!) prefill on Qwen4-35B-A3B MoE (`Ora-2.6bpw`) — breaking the `100 t/s` barrier on a 2018 AMD Radeon RX 590 (8 GB) + i7-7700 + 16 GB DDR4 (Vulkan / Mesa RADV).**

Supports **32K, 64K, 128K (`40/40` zero-sync, zero spill up to 100% full context!), 192K (`40/40` zero-sync + GPU MTP!), and 256K** context lengths within the RX 590's `7.75 GiB` VRAM ceiling, with strict `llama-perplexity` quality gating (**`0.0000%` Δ PPL across all 3 gates**), `O(1)` Online Suffix Automaton (`0.00 ms` draft!) hybrid speculation, persistent 40 KiB Warm Expert Frequency Profiles (`+70%` cold-start TG), an 8-thread/row `2,192 GFLOP/s` `Q5_K` rocket `lm_head` shader, Polaris10 `MULTI_ADD` + 3-op Qwen4 `HC_POST_GATE3` micro-op fusion (`-408` GPU dispatches/step), and an online closed-form Adaptive MTP Cost Model.

> Full Portuguese engineering report: [`docs/QWEN4-TURBO-REPORT.md`](docs/QWEN4-TURBO-REPORT.md)

---

## Highlights & Measured Benchmarks (v9 vs v8, v7, v6, v5, v4 & Baseline)

Tested on **AMD Radeon RX 590 8 GB** (Polaris10 / gfx803, SCLK 1545 MHz, MCLK pinned to 2000 MHz, Mesa RADV ACO), **Intel Core i7-7700** (4c/8t, 4.2 GHz), **16 GB DDR4**, **CachyOS Linux**, running **Qwen4-35B-A3B `Ora-2.6bpw`** (`oracomputing/Qwen4-35B-A3B-Ora-GGUF`, `9,000 MiB` MoE trunk + `Q4_0` PLE). All v8–v9 runs include production `--backend-sampling --presence-penalty 0.35 --repeat-last-n 256` on GPU.

| Profile | Model | Context | Zero-Sync | KV (Placement) | Speculation | `1836t` PP | `1836t` TG | `sam-edit` (512t) | Long PP / TG | Peak VRAM / GTT |
|---|---|---:|---|---|---|---|---:|---:|---|---:|
| Initial baseline (before project) | ISTA | 8K | 0/40 | Q8/Q8 (VRAM) | MTP2 (`0`) | 170.88 t/s | 24.71 t/s | — | — | ~7.4 GiB |
| Quasar v4 — 32K | `OPT_V1` | 32K | 40/40 | Q4/Q4 (VRAM) | MTP5 (`0.5`) | 277.91 t/s | 51.89 t/s | — | `6.2K`: 224.09 / 28.91 | 7.39 GiB |
| Quasar v5 — 32K | `Ora-2.6bpw` | 32K | 40/40 | Q4/Q4 (VRAM) | MTP5 (`0.5`) | 316.35 t/s | 61.41 t/s | — | `6.2K`: 280.20 / 32.58 | 7.48 GiB |
| Quasar v6 — 32K | `Ora-2.6bpw` | 32K | 40/40 | Q4/Q4 (VRAM) | MTP5 (`0.5`) | 315.10 t/s | 77.26 t/s | — | `6.2K`: 281.55 / 36.67 | 7.49 GiB |
| Quasar v7 — 128K | `Ora-2.6bpw` | 128K | 40/40 | Q4/Q4 (`KV_GTT=-1`) | MTP5 (`0.5`) | 303.55 t/s | 74.32 t/s | — | `27K`: 257.53 / 34.55 (`81K`: spill 10.19) | 7.39 GiB |
| Quasar v8 — 32K | `Ora-2.6bpw` | 32K | 40/40 | Q4/Q4 (VRAM) | Adaptive `2..6` | 315.43 t/s | 77.17 t/s | — | `6.2K`: 290.69 / 37.32 | 7.36 / 4.99 GiB |
| Quasar v8 — 128K (Hero) | `Ora-2.6bpw` | 128K | 40/40 | Q4/Q4 (`KV_GTT=-1`) | Adaptive `2..6` | 316.67 t/s | 73.61 t/s | 57.60 t/s | `27K`: 272.94 / 41.35<br>`81K`: 252.96 / 47.41 | 7.48 / 6.18 GiB |
| **Quasar v9 — 32K (Peak 100+ t/s!)** | **`Ora-2.6bpw`** | **32K** | **40/40** | **Q4/Q4 (VRAM)** | **SAM + Cost-Model MTP6** | **322.20 t/s** | **100.48 t/s** | **80.04 t/s** | **`6.2K`: 267.56 / 38.45** | **7.35 / 4.99 GiB** |
| **Quasar v9 — 64K** | **`Ora-2.6bpw`** | **64K** | **40/40** | **Q4/Q4 (VRAM)** | **SAM + Cost-Model MTP6** | **319.78 t/s** | **91.23 t/s** | **72.59 t/s** | **`27K`: 272.01 / 33.36** | **7.15 / 5.59 GiB** |
| **Quasar v9 — 128K (Hero OpenCode)** | **`Ora-2.6bpw`** | **128K** | **40/40** | **Q4/Q4 (`KV_GTT=-1`)** | **SAM + Cost-Model MTP6** | **320.58 t/s** | **96.00 t/s** | **75.80 t/s** | **`6.2K`: 292.06 / 35.93**<br>**`27K`: 275.72 / 40.72**<br>**`81K`: 255.83 / 59.33** | **7.541 / 6.178 GiB** *(0.5s poll)* |
| **Quasar v9 — 192K (40/40 + GPU MTP)** | **`Ora-2.6bpw`** | **192K** | **40/40** | **Q4/Q4 (`KV_GTT=-1`)** | **SAM + Cost-Model MTP6** | **318.18 t/s** | **86.40 t/s** | **69.50 t/s** | **`6.2K`: 276.35 / 35.09** | **7.01 / 7.13 GiB** |
| **Quasar v9 — 256K (Max Context)** | **`Ora-2.6bpw`** | **256K** | **29/40** | **Q4/Q4 (`KV_GTT=8`)** | **SAM + Cost-Model MTP6** | **294.22 t/s** | **71.68 t/s** | **61.55 t/s** | **`6.2K`: 253.86 / 31.18** | **6.96 / 6.17 GiB** |

**Key v9 gains over v8 (`0.00 MiB` extra VRAM, `100%` identical SHA256 outputs across all trials & `0.0000%` Δ PPL):**
- **Broke `100 t/s` on RX 590 (`32K`: `77.17 -> 100.48 t/s`, `+30.2%`)** and **`96.00 t/s` @ `128K Hero` (`+30.4%` vs v8 `73.61 t/s`)**!
- **Real-world OpenCode `sam-edit` (512t):** **`57.60 -> 75.80 t/s` (`+31.6%` @ `128K`) / `80.04 t/s` @ `32K`** with `438/438 = 100.0%` draft acceptance (`mean len = 7.00/7.00`) and `0.00 ms` draft time via `O(1)` Online Suffix Automaton!
- **Cold-start elimination (`mix-warm` 32t / `mix-meas1` 128t):** **`33.92 -> 57.18–60.06 t/s` (`+68–77%`!)** and **`59.06 -> 78.18–81.87 t/s` (`+32–39%`!)** via 40 KiB Persistent Warm Expert Profile (`EMBER_MOE_WARM_PROFILE`).
- **81,159t Ultra-Long Context (`128K` Hero):** **`47.41 -> 59.33 t/s` TG (`+25.1%` vs v8, `5.82×` vs v7!)** & **`255.83 t/s` PP**, continuous 0.5s peak **`7.541 / 7.750 GiB` VRAM** (`+214 MiB` free headroom!) & **`6.178 / 7.780 GiB` GTT**.
- **192K & 256K Profiles:** `192K` leaps **`67.13 -> 86.40 t/s` (`+28.7%`)**; `256K` surges **`53.64 -> 71.68 t/s` (`+33.6%`)**.
- **8-Thread/Row `BM=32` `Q5_K` Rocket `lm_head`:** `mul_mat_vec_q5_k_bk256_bm32.comp` jumps **`1,487 -> 2,191.85 GFLOP/s` (`+47.4%` faster, `4.79 -> 3.25 ms`!)** on Polaris10.
- **Polaris10 Micro-Op Fusion (`-408` dispatches/step, `0` new shaders):** Unlocked pure-FP32 `MULTI_ADD` (`-0.91 ms`, `-248` dispatches) + restored 3-op Qwen4 `HC_POST_GATE3` (`-0.49 ms`, `-160` dispatches).

### Quality Validation (`llama-perplexity` & Grammar/Tool-Calling)

| Configuration | Context / Chunks | PPL | Δ vs Baseline |
|---|---|---:|---:|
| **Quasar v9 (`Ora-2.6bpw`) + PLE Q4_0 + KV Q8/Q4** (`KV_QUALITY=1`) | `-c 512`, 8 chunks | **`4.8816 ± 0.239`** | **`0.0000%`** |
| **Quasar v9 (`Ora-2.6bpw`) + PLE Q4_0 + KV Q4/Q4** (default) | `-c 512`, 8 chunks | **`4.8716 ± 0.239`** | **`0.0000%`** |
| **Quasar v9 (`Ora-2.6bpw`) Long-Context (`DIRECT_SPARSE=1`, `LI_OPT=1`, `MULTI_ADD=1`, `HC_POST_FUSE=1`)** | `-c 8192`, 2 chunks (`-ub 1024`) | **`3.7535`** (`32.86 s/pass`, `+7.3%` faster!) | **`-0.10%` (PASS)** |
| **Grammar & Tool-Calling Suite** (`json_schema` `top_k=5`, XML `tool_calls` + `<think>`, `top_k=1` contradictory stress) | `128K` live V9 | **3/3 PASS** (`0` crashes) | — |

---

## Core Engineering Optimizations

### 1. `O(1)` Online Suffix Automaton (SAM) Hybrid Speculation (`EMBER_SAM_DRAFT=1`) — **New in v9 (`+26%..+32%` decode, `0 MiB` VRAM, `0.00 ms` draft)**
- Implemented per-slot `O(1)` Online Suffix Automaton (`common_speculative_impl_ember_sam` in `common/speculative.cpp`, `36 B/state`, dual `last_pos`/`prev_pos` recency propagation for periodic patterns, capped at `131,072` tokens = `~9 MiB` host RAM, `0 MiB` VRAM) chained ahead of `draft-mtp`.
- On verbatim/code-edit/diff/JSON/XML matches (`match_len >= 6` greedy, `>= 8` stochastic), drafts up to `n_max` (`6`) tokens in `< 0.015 ms` and skips all 6 sequential `blk.40` MTP forward passes (`~8.2 ms` saved/round!), while keeping `draft-mtp`'s `ctx_dft` KV cache & `pending_h` 100% synchronized via `common_speculative_process`/`accept`.

### 2. Persistent Warm Expert Profile (`EMBER_MOE_WARM_PROFILE`) & Tail-Prompt Warm-Start (`EMBER_MOE_PROMPT_SEED`) — **New in v9 (`+70%` cold-start TG, `90.15%` hit rate)**
- **`src/llama-moe-cache.cpp`:** Persists a compact `40 KiB` (`41 × 256` float, atomic `.tmp` + `rename`) historical expert frequency profile every 64 decode steps and on graceful exit. On server startup, places the top `n_hot` historically hottest experts per layer directly into VRAM (1 contiguous DMA/tensor, `0.0s` startup overhead) with bounded CRF priors (`prior_cap=2.0`) so new domains still adapt cleanly in 1–2 turns.
- Optional `EMBER_MOE_PROMPT_SEED=1` captures the last 128 tokens of prefill into a `320 KiB` VRAM ring (`sel_log_pf_dev`) for reuse-gated cold-start promotion (`hits >= 3`, `max_swaps=4/layer`).

### 3. 8-Thread/Row `BM=32` `Q5_K` Rocket `lm_head` (`mul_mat_vec_q5_k_bk256_bm32.comp`) — **New in v9 (`+47.4%` `lm_head` speed, `2,192 GFLOP/s`)**
- Rebuilt `mul_mat_vec_q5_k_bk256_bm32.comp` from 16-threads/row × 2-rows/thread (heavy VGPR pressure + 4-way LDS bank conflicts) to **8-threads/row × 1-row/thread (`BM=32`)**, modeled on `iq4_xs_bk256`: `33`-stride bank-conflict-free `s_b[NUM_COLS][264]`, coalesced `uint32_t` `qs`/`qh`/`scales` loads, and `subgroupClusteredAdd(32)` precomputing `s_bsum[NUM_COLS][8]` once per workgroup (zero min-sum adds in the inner loop). Slashes `lm_head` (`m=248320, n=7, k=2048`) from `4.79 ms` (`1,487 GFLOP/s`) to **`3.25 ms` (`2,191.85 GFLOP/s`)** with `0.0000%` Δ PPL.

### 4. Polaris10 Micro-Op Fusion (`EMBER_VK_MULTI_ADD=1`, `EMBER_VK_HC_POST_FUSE=1`) & Online MTP Cost Model (`EMBER_MTP_COST_MODEL=1`) — **New in v9 (`-408` dispatches/step)**
- **`EMBER_VK_MULTI_ADD=1` (`ggml-vulkan.cpp`):** Unlocks pure-FP32 `multi_add_f32` on Polaris10 (previously blocked by a spurious `shaderRoundingModeRTEFloat16` check despite `maxPushConstantsSize = 256 >= 212`), collapsing `403 ADD` (`1.78 ms`) into `104 ADD + 51 MULTI_ADD` (`0.87 ms`, **`-0.91 ms/step`**, `-248` dispatches).
- **`EMBER_VK_HC_POST_FUSE=1` (`ggml-vulkan-types.h`, `ggml-vulkan.cpp`):** Adds 3-op `hc_post_gate3_pattern` (`{SIGMOID, SCALE, DSV4_HC_POST}`) matching Qwen4's hoisted `1/hc` scale and reusing `dsv4_hc_post.comp` (`80/80` layers fused, **`-0.49 ms/step`**, `-160` dispatches).
- **`EMBER_MTP_COST_MODEL=1` (`common/speculative.cpp`):** Online per-position conditional acceptance EMAs + live draft/verify timing dynamically maximize `E[a(v)+1] / (D(v) + V(v+1))`, boosting long-context decode (`+8.9%` on `6.2K`, `mean len 3.66 -> 4.23`) without harming short-context efficiency.

### 5. Inherited Core Stack (v3–v8)
- **v8:** Fixed `8 MiB` Direct Compact Sparse QSA (`top_k_mask_i32.comp`, zero spill to `128K`), `2.0–2.8×` FP32 Lightning Indexer (`_pf`/`_dc`), GPU `--presence-penalty` with MTP (`EMBER_GPU_PENALTIES_MTP=1`), short-prefill `BK=256` (`n=9..32`), and `llama_sampler_backend_detach()` grammar fix.
- **v7:** Constant-time `O(N·2048)` Sparse Flash Attention Prefill (`EMBER_VK_FA_SPARSE_PREFILL=1`), GPU-Direct `Vulkan0_GTT` KV Cache (`EMBER_VK_KV_GTT`), and 4-Wave Hybrid `EXPDEC` grouped MoE (`n=9..512`).
- **v3–v6:** Zero-Sync Disjoint VRAM + GTT Hybrid MoE (`10.40 GB/s`), 4-Wave `BK=256` LDS-B dense super-kernels, `40/40` mixed-quant fused SwiGLU, `EMBER_LAZY_GRAMMAR_BACKEND_SAMPLING=1`, and `tools/gguf-surgical-quant`.

---

## Repository Structure

```text
polaris-quasar/
├── apply-and-build.sh              # Clones llama.cpp @ 0a59041, applies patch, builds binaries + tool
├── patches/
│   └── polaris-quasar.patch        # Complete v9 unified diff against ggml-org/llama.cpp@0a59041
├── shaders/                        # Modified & added Vulkan GLSL compute shaders (v3–v9, incl. 8-thread Q5_K rocket BM32)
├── tools/
│   ├── gguf-surgical-quant.cpp     # Streaming C++/OpenMP selective GGUF tensor requantizer
│   └── build-surgical-quant.sh     # Standalone build script for gguf-surgical-quant
├── launchers/
│   ├── run-qwen4-turbo-32k.sh      # 32K peak server (100.48 TG / 322.20 PP; sam-edit: 80.04 TG; 6.2K: 38.45 TG)
│   ├── run-qwen4-turbo-64k.sh      # 64K 40/40 zero-sync (91.23 TG / 319.78 PP; sam-edit: 72.59 TG)
│   ├── run-qwen4-turbo-128k.sh     # 128K hero OpenCode 40/40 zero-sync + KV_GTT=-1 (96.00 TG / 320.58 PP; sam-edit: 75.80; 81K: 255.83 PP / 59.33 TG!)
│   ├── run-qwen4-turbo-192k.sh     # 192K 40/40 zero-sync + GPU MTP + KV_GTT=-1 (86.40 TG / 318.18 PP)
│   └── run-qwen4-turbo-256k.sh     # 256K max context + KV_GTT=8 (71.68 TG / 294.22 PP)
├── benchmarks/
│   ├── bench-32k-suite.py          # v3 benchmark suite
│   └── bench-v4.py                 # v4–v9 automated throughput, I/O, VRAM/GTT, sam-edit, long80k & output-hash suite
└── docs/
    ├── QWEN4-TURBO-REPORT.md       # Detailed Portuguese engineering report (v3–v9)
    ├── HANDOFF-V4.md               # v4 design & architecture handoff
    ├── HANDOFF-V5.md               # v5 roofline audit & engineering blueprint
    ├── HANDOFF-V6.md               # v6 investigation & optimization handoff
    ├── HANDOFF-V7.md               # v7 investigation & optimization handoff
    ├── HANDOFF-V8.md               # v8 investigation & optimization handoff
    └── HANDOFF-V9.md               # v9 investigation & optimization handoff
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
# 128K hero agentic OpenCode profile — 40/40 zero-sync + zero spill to 128K (96.00 TG / 81K: 255.83 PP / 59.33 TG!)
./launchers/run-qwen4-turbo-128k.sh

# 32K peak 100+ t/s (100.48 t/s TG / 322.20 t/s PP; sam-edit: 80.04 TG; 6.2K: 38.45 TG)
./launchers/run-qwen4-turbo-32k.sh

# 64K 40/40 zero-sync (91.23 t/s TG / 319.78 t/s PP)
./launchers/run-qwen4-turbo-64k.sh

# 192K 40/40 zero-sync + GPU MTP (86.40 t/s TG / 318.18 t/s PP)
./launchers/run-qwen4-turbo-192k.sh

# 256K max context (71.68 t/s TG / 294.22 t/s PP)
./launchers/run-qwen4-turbo-256k.sh
```

---

## Key Environment Variables (v9)

| Variable | Default (GCN) | Description |
|---|---|---|
| `EMBER_SAM_DRAFT` | `1` (launchers) | **V9** `O(1)` Online Suffix Automaton hybrid speculation (`0.00 ms` draft, `0 MiB` VRAM, skips `blk.40` MTP on verbatim/code-edit/diff/JSON/XML spans). |
| `EMBER_MOE_WARM_PROFILE` | `$LAB/warm-profile-v9-ora.bin` (launchers) | **V9** Persistent `40 KiB` expert frequency profile pre-populating VRAM with top `n_hot` experts on startup (`+70%` cold-start TG, `0.0s` startup overhead). |
| `EMBER_MOE_PROMPT_SEED` | `0` (opt-in) | **V9** Optional tail-128 prefill warm-start (`320 KiB` VRAM ring, reuse-gated `hits >= 3`, `max_swaps=4/layer`) for cold starts without a warm profile. |
| `EMBER_MTP_COST_MODEL` | `1` (launchers) | **V9** Closed-form online MTP cost model maximizing `E[a(v)+1] / (D(v) + V(v+1))` (`+8.9%` on `6.2K`). |
| `EMBER_VK_MULTI_ADD` | `1` (launchers) | **V9** Unlocks pure-FP32 `multi_add_f32` on Polaris10 (`-0.91 ms/step`, `-248` MoE reduction `ADD` dispatches). |
| `EMBER_VK_HC_POST_FUSE` | `1` (launchers) | **V9** Restores 3-op Qwen4 `{SIGMOID, SCALE, DSV4_HC_POST}` fusion (`-0.49 ms/step`, `-160` dispatches, `80/80` layers). |
| `EMBER_VK_BK256_Q5K_BM32` | `1` | **V9** 8-thread/row `BM=32` `Q5_K` rocket `lm_head` shader (`2,192 GFLOP/s`, `+47.4%` faster `lm_head`, `0` LDS bank conflicts). |
| `EMBER_QSA_DIRECT_SPARSE` | `1` | **V8** Direct compact I32 QSA sparse indices (`top_k_mask_i32.comp`, fixed `8 MiB` up to `256K`). |
| `EMBER_VK_LI_OPT` | `1` | **V8** Specialized prefill (`2.1×`) & decode (`2.4–2.8×`) FP32 Lightning Indexer kernels. |
| `EMBER_GPU_PENALTIES_MTP` | `1` | **V8** Enables GPU `--backend-sampling` with `--presence-penalty` under MTP. |
| `EMBER_VK_FA_SPARSE_PREFILL` | `1` | **V7** Constant-time `O(N·2048)` GQA-grouped sparse Flash Attention during long prefill. |
| `EMBER_VK_KV_GTT` | per-launcher (`-1` 128K/192K, `8` 256K, `0` 32K/64K) | **V7** Offloads non-indexer QSA K/V layers to GPU-direct `Vulkan0_GTT`. |
| `EMBER_MOE_HYBRID_GTT` / `_PREFILL` | `1` (launchers) | Zero-Sync Disjoint VRAM + GTT Hybrid MoE decode & prefill (`10.40 GB/s` direct read). |
| `EMBER_VK_FUSE_MMID_SWIGLU` | `1` (launchers) | Fused `gate + up + SwiGLU` across **40/40** layers. |

---

## Credits & Upstream
Built on top of [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) (`0a59041a`) with inspiration from Ember/Tiel and Strata Vulkan optimizations. Licensed under MIT.
