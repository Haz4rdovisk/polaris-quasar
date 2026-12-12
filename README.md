# Polaris Quasar v11 — Quantum Singularity

**`50.09 t/s` (`T=0.0`, `75.7%` acc) & `47.49–48.04 t/s` (`T=0.6` real OpenCode, `71.4%` acc, `+7.0%..+8.2%` vs v10!) / `83.47 t/s` (`32K` sam) / `79.44 t/s` (`128K` sam) / `63.49 t/s` (`81K` filled!) / `-18.5%` lower 32K KL divergence via native Vulkan `NVFP4` KV cache — all with `-85 MiB` LESS VRAM (`7.017 GiB`) & `-632 MiB` LESS GTT (`5.546 GiB`) than v10 on a 2018 AMD Radeon RX 590 (8 GB) + i7-7700 + 16 GB DDR4 (Vulkan / Mesa RADV 26.2.1).**

Supports **32K, 64K, 128K Hero (`40/40` zero-sync, `6/6` true `80K` & `110K`-token Needle-in-a-Haystack at `7.447 GiB` max VRAM even with `4736 MiB` MoE cache!), 192K, and 256K** context lengths within the RX 590's `7.75 GiB` VRAM ceiling, passing **ALL 7 Quality & Integrity Gates** (`0.0000%` Δ PPL on Gates 1–3, `6/6` true `80K`/`110K` NIH zero spill, `4/4` Grammar/Tool-Calling + `--reasoning-budget`, `TVD = 0.0000` stochastic equivalence vs `--spec-type none`, and **`-18.5%` mean / `-21.2%` p95 lower 32K KL divergence** with native Vulkan `NVFP4-G16` KV cache at `576 B/cell` = `+0.000 GiB` VRAM!).

> Full Portuguese engineering report: [`docs/QWEN4-TURBO-REPORT.md`](docs/QWEN4-TURBO-REPORT.md)

---

## Highlights & Measured Benchmarks (v11 vs v10 & Earlier)

Tested on **AMD Radeon RX 590 8 GB** (Polaris10 / gfx803, SCLK 1545 MHz, MCLK pinned to 2000 MHz, Mesa 26.2.1 RADV ACO — **0 register spills / 0 scratch**), **Intel Core i7-7700** (4c/8t, 4.2 GHz), **16 GB DDR4**, **CachyOS Linux**, running **Qwen4-35B-A3B `Ora-2.6bpw`** (`oracomputing/Qwen4-35B-A3B-Ora-GGUF`, `9,000 MiB` MoE trunk + `Q4_0` PLE) + **`Sagittarius-A` DFlash2 MXFP4** (`Betelgeuse-AI/sagittarius-a`, `210.3 MiB` 5-block parallel drafter).

### Controlled 128K Agentic A-B-A Suite (`seed=42`, `--presence-penalty 0.35 --repeat-last-n 256 --jinja --backend-sampling`, 100% Lossless)

| Config (`128K` Context) | `T=0.0` Weighted TG (`acc%`) | `T=0.6` Weighted TG (`acc%`) | `code_novel` (`T=0.0 / 0.6`) | `pt_think` (`T=0.0 / 0.6`) | `sam_loop` (`T=0.0 / 0.6`) | `sam_edit` (`T=0.0 / 0.6`) | `tool_call` (`T=0.0 / 0.6`) | Peak VRAM / GTT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Quasar v10 Control** (`blk.40` MTP, `Q4_0`, `4096 MiB`) | `46.16` (`68.4%`) | `44.39` (`67.8%`) | `38.62 / 34.76` | `42.06 / 39.92` | `45.43 / 40.90` | `59.02 / 65.30` | `42.77 / 43.32` | `7.102 / 6.178 GiB` |
| **Quasar v11 (`DFlash2=4, SAM=7`, `NVFP4`, `4544 MiB`)** | `48.91` (`73.7%`) | **`48.04` (`71.0%`, `+8.2%`!)** | `38.44 / 39.16` | `44.39 / 42.30` | **`51.20 / 43.75`** | `66.75 / 73.02` | `38.34 / 39.94` | `7.041 / 5.546 GiB` |
| **Quasar v11 Hero (`DFlash2=3, SAM=7`, `NVFP4`, `4544 MiB`)** | **`50.09` (`75.7%`, `+8.5%`!)** | **`47.49` (`71.4%`, `+7.0%`!)** | **`40.18 / 39.48` (`+13.6%`)** | **`46.77 / 41.84`** | **`48.85 / 41.98`** | **`68.28 / 71.05`** | **`41.03 / 42.81`** | **`7.017 / 5.546 GiB`** (`-85M / -632M`!) |

### Full 5-Profile V11 Matrix (`NVFP4/NVFP4`, `Sagittarius-A DFlash2=3`, `SAM=7`, `0.5s` VRAM/GTT Polling)

| Profile | Zero-Sync | KV (Placement) | MoE VRAM Cache | `code` (256t) | `sam` (512t) | `pt_think` (`T=0.6`) | `sam_loop` (`T=0.6`) | Long PP / TG | Peak VRAM / GTT *(0.5s poll)* |
|---|---|---|---:|---:|---:|---:|---:|---|---:|
| **Quasar v11 — 32K** | 40/40 | `NVFP4` (VRAM) | `4864 MiB` | **`52.91 t/s`** | **`83.47 t/s`** | `36.38 t/s` | **`45.85 t/s`** | — | `7.407 / 4.479 GiB` |
| **Quasar v11 — 64K** | 40/40 | `NVFP4` (VRAM) | `4352 MiB` | **`52.86 t/s`** | **`77.64 t/s`** | `36.57 t/s` | — | **`27K`: `246.79` / `35.58 t/s`** | `7.190 / 4.996 GiB` |
| **Quasar v11 — 128K (Hero)** | 40/40 | `NVFP4` (`KV_GTT=-1`) | `4544 MiB` | **`53.83 t/s`** | **`79.44 t/s`** | **`43.11 t/s`** | **`46.29 t/s`** | **`27K`: `264.16` / `34.72 t/s`**<br>**`81K`: `249.58` / `63.49 t/s`** | **`7.263 / 5.552 GiB`** *(81K)* |
| **Quasar v11 — 192K** | 40/40 | `NVFP4` (`KV_GTT=-1`) | `4096 MiB` | **`49.54 t/s`** | **`74.32 t/s`** | `34.60 t/s` | — | — | `6.875 / 6.367 GiB` |
| **Quasar v11 — 256K** | 32/40 | `NVFP4` (`KV_GTT=8`) | `3840 MiB` | **`47.85 t/s`** | **`69.22 t/s`** | `33.06 t/s` | — | — | `7.112 / 5.829 GiB` |

### Quality Validation (7-Gate Integrity Suite — 7/7 PASS)

| Gate | Test Configuration | Result | Target / Δ vs Baseline |
|---|---|---:|---:|
| **Gate 1** | `Ora-2.6bpw` + PLE `Q4_0` + KV `Q4_0/Q4_0` (`-c 512`, 8 chunks) | **`4.8716 ± 0.23875`** | **`0.0000%` (BIT-EXACT PASS)** |
| **Gate 2** | `Ora-2.6bpw` + PLE `Q4_0` + KV `Q8_0/Q4_0` (`-c 512`, 8 chunks) | **`4.8816 ± 0.23897`** | **`0.0000%` (BIT-EXACT PASS)** |
| **Gate 3** | `Ora-2.6bpw` Long-Context (`-c 8192`, 2 chunks, `-ub 1024`) | **`Q4_0: 3.7535` / `NVFP4: 3.7571`** | **`<= 3.7574` (PASS)** |
| **Gate 4** | True Needle-in-a-Haystack @ **`80K` (`80,077t`)** & **`110K` (`110,028t`)**, 85%/50%/15% (`CACHE_MIB=4736`, `NVFP4`) | **`6/6 PASS`** (`110K` max VRAM **`7.447 GiB`**, `92.80%` hit rate!) | **`6/6` Exact + Zero Spill (`<= 7.60 GiB`)** |
| **Gate 5** | Grammar & Tool-Calling (`json_schema top_k=5`, XML `tool_calls` + `<think>`, `top_k=1` contradictory) + `--reasoning-budget 256` | **`4/4 PASS`** | **`0` crashes, valid JSON/tools** |
| **Gate 6** | Stochastic Distribution Equivalence (`N=60` seeds @ `T=0.6` vs `--spec-type none`) | **Hero: `TVD = 0.0000` (`chi2 = 0.000`)**<br>**Probabilistic: `TVD = 0.0667` (`chi2 = 0.708`)** | **100% Lossless Distribution PASS** |
| **Gate 7** | **True 32,768-Token Teacher-Forced KL Divergence** (`64` probes vs `Q8_0/Q8_0`, identical `576 B/cell`) | **`NVFP4`: `mean=0.002225` (`p95=0.011098`)**<br>`Q4_0`: `mean=0.002730` (`p95=0.014077`) | **`-18.5%` mean / `-21.2%` p95 LOWER KL (`100%` top-1 agree — PASS!)** |

---

## Core Engineering Optimizations

### 1. Native Vulkan `NVFP4-G16` QSA KV Cache (`-ctk nvfp4 -ctv nvfp4`) — **New in v11 (`+0.000 GiB` VRAM, `-18.5%` 32K KL)**
- Qwen4-35B-A3B was QAT-trained with `NVFP4` (`E2M1` + `UE4M3` per 16 elements) KV cache. V11 implements full native Vulkan GPU `NVFP4` KV cache (`copy_to_quant.comp`, vectorized branchless `uvec4` `FA_DEQUANT4_NVFP4` in `flash_attn_dequant.glsl`, `fa_types.glsl`, `ggml-vulkan.cpp`, `llama-kv-cache.cpp` keeping the QSA indexer at `Q4_0`).
- Occupies the exact same **`576 bytes/cell`** as `Q4_0/Q4_0` (`+0.000 GiB` VRAM), has `~0%` decode latency overhead, and cuts **32,768-token KL divergence vs `Q8_0/Q8_0` by `-18.5%` mean and `-21.2%` at p95**!

### 2. `Sagittarius-A` DFlash2 MXFP4 + `attn_mix.cur` Feature Tap + Decoupled `DFlash2=3 / SAM=7` — **New in v11 (`+483 MiB` VRAM windfall!)**
- Replacing `Ora-2.6bpw`'s 1-layer `blk.40` MTP (`474.74 MiB` VRAM) with `Sagittarius-A` (`Qwen4-35B-A3B-DFlash2-MXFP4.gguf`, `210.3 MiB` + `10 MiB` SWA-2048 KV) and `--spec-draft-n-ubatch 64` frees **`+483 MiB` of VRAM**, reinvested directly into **`+448–512 MiB` more MoE experts in VRAM** (`4096 -> 4544 MiB` on `128K`, `92%+` VRAM hit rate) while STILL peaking `-85 to -206 MiB` LOWER than v10!
- **Critical Qwen4 DFlash2 Tap Fix (`llama_set_embeddings_layer_inp_attn`, `EMBER_DFLASH2_ATTN_TAP=1`):** Upstream `qwen4exp.cpp` tapped `hc_stream_mean(res_hc)` instead of `attn_mix.cur` (`11–20%` acc); tapping `attn_mix.cur` lifted acceptance 2–3× to **`75.7%` (`T=0.0`) / `71.4%` (`T=0.6`)**!
- **Parallel-Block Coherence + Decoupled Width (`EMBER_DFLASH2_N_MAX=3`, `SAM=7`):** Keeps DFlash2's 3-token parallel block coherent along the greedy mode (avoiding inter-token divergence under independent parallel stochastic draws), while `SAM` retains full `7`-token verbatim hits (`79.44–83.47 t/s`), plus target penalty sync (`EMBER_DFLASH2_PENALTY_SYNC=1`), active grammar masking (`EMBER_DFLASH2_GRAMMAR_MASK=1`), and RX 590 expert-union adaptive cost pruning (`EMBER_DFLASH2_COST_MODEL=1`).

### 3. Compaction-Proof `Session-SAM` (`EMBER_SESSION_SAM=1`) & Cross-File `Repo-SAM` (`EMBER_REPO_SAM_DIR`) — **New in v11 (`0 MiB` VRAM)**
- **`EMBER_SESSION_SAM=1`:** Persistent `131K`-token host-RAM Suffix Automaton surviving OpenCode context compactions and turn resets automatically across any project (`0 MiB` VRAM).
- **`EMBER_REPO_SAM_DIR` (optional):** Indexes any project directory (up to `512K` tokens in host RAM, `-1` file sentinels, `0 MiB` VRAM) for `0.00 ms` cross-file symbol/signature drafting; `EMBER_SAM_GRAMMAR_MASK=1` guarantees SAM never emits grammar-illegal tokens during JSON/XML tool calls.
- **`EMBER_SPEC_LOSSY_TAU` (opt-in research flag, default `0.0` = 100% OFF/Lossless):** Allows mapping relaxed typical acceptance (`tau=0.75`) without ever bypassing active grammar.

### 4. Inherited Core Stack (v3–v10)
- **v10:** Zero-VRAM Indexed Rocket `Q5_K` Draft Vocab (`auto:65536`), RX 590 MoE Expert-Union MTP Cost Model v2/v3, Adaptive SAM Circuit Breaker (`EMBER_SAM_ADAPTIVE=1`), Multi-Graph Decode Cache (`EMBER_MULTI_GRAPH_CACHE=1`), and Marginal-Gain Water-Filling MoE VRAM (`EMBER_MOE_WATERFILL=1`).
- **v3–v9:** `O(1)` Online SAM, 40 KiB Persistent Warm Expert Profiles, `BM=32` `Q5_K` Rocket `lm_head`, Polaris10 `MULTI_ADD` + `HC_POST_GATE3` fusion (`-408` dispatches/step), Direct Compact Sparse QSA (`8 MiB`), `2.0–2.8×` FP32 Lightning Indexer, Constant-time Sparse FA Prefill, GPU-Direct `Vulkan0_GTT` KV Cache, and Zero-Sync Disjoint VRAM + GTT Hybrid MoE (`10.40 GB/s`, `40/40` fused SwiGLU).

---

## Repository Structure

```text
polaris-quasar/
├── apply-and-build.sh              # Clones llama.cpp @ 0a59041, applies patch, builds binaries + tool
├── patches/
│   └── polaris-quasar.patch        # Complete v10 unified diff against ggml-org/llama.cpp@0a59041
├── shaders/                        # Modified & added Vulkan GLSL compute shaders (v3–v10, incl. indexed Q5_K rocket BM32)
├── tools/
│   ├── gguf-surgical-quant.cpp     # Streaming C++/OpenMP selective GGUF tensor requantizer
│   └── build-surgical-quant.sh     # Standalone build script for gguf-surgical-quant
├── launchers/
│   ├── run-qwen4-turbo-32k.sh      # 32K peak server (100.93 TG / 320.92 PP; sam-edit: 78.47 TG; 6.2K: 38.40 TG)
│   ├── run-qwen4-turbo-64k.sh      # 64K 40/40 zero-sync (92.29 TG / 318.74 PP; 27K: 281.93 PP / 34.90 TG)
│   ├── run-qwen4-turbo-128k.sh     # 128K hero OpenCode 40/40 zero-sync + KV_GTT=-1 (97.97 TG / 318.25 PP; 27K: 41.63 TG; 81K: 58.89 TG; 110K NIH: 3/3!)
│   ├── run-qwen4-turbo-192k.sh     # 192K 40/40 zero-sync + GPU MTP + KV_GTT=-1 (86.72 TG / 318.07 PP)
│   └── run-qwen4-turbo-256k.sh     # 256K max context + KV_GTT=8 (72.39 TG / 292.88 PP)
├── benchmarks/
│   ├── bench-32k-suite.py          # v3 benchmark suite
│   └── bench-v4.py                 # v4–v10 automated throughput, 0.5s peak VRAM/GTT, I/O, PT-BR/agentic & output-hash suite
└── docs/
    ├── QWEN4-TURBO-REPORT.md       # Detailed Portuguese engineering report (v3–v10)
    ├── HANDOFF-V4.md               # v4 design & architecture handoff
    ├── HANDOFF-V5.md               # v5 roofline audit & engineering blueprint
    ├── HANDOFF-V6.md               # v6 investigation & optimization handoff
    ├── HANDOFF-V7.md               # v7 investigation & optimization handoff
    ├── HANDOFF-V8.md               # v8 investigation & optimization handoff
    ├── HANDOFF-V9.md               # v9 investigation & optimization handoff
    └── HANDOFF-V10.md              # v10 investigation & optimization handoff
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
# 128K hero agentic OpenCode profile — 40/40 zero-sync + zero spill to 128K (97.97 TG / 81K: 58.89 TG / 110K NIH 3/3!)
./launchers/run-qwen4-turbo-128k.sh

# Optional soft <think> guardrail (e.g. cap thinking at 2400 tokens before forcing </think>):
REASONING_BUDGET=2400 ./launchers/run-qwen4-turbo-128k.sh

# 32K peak 100+ t/s (100.93 t/s TG / 320.92 t/s PP; 6.2K: 38.40 TG)
./launchers/run-qwen4-turbo-32k.sh

# 64K 40/40 zero-sync (92.29 t/s TG / 318.74 t/s PP; 27K: 281.93 PP / 34.90 TG)
./launchers/run-qwen4-turbo-64k.sh

# 192K 40/40 zero-sync + GPU MTP (86.72 t/s TG / 318.07 t/s PP)
./launchers/run-qwen4-turbo-192k.sh

# 256K max context (72.39 t/s TG / 292.88 t/s PP)
./launchers/run-qwen4-turbo-256k.sh
```

---

## Key Environment Variables (v11)

| Variable | Default (GCN) | Description |
|---|---|---|
| `SPEC_MODE` / `DRAFT_MODEL` | `dflash2` / `Sagittarius-A MXFP4` | **V11** 5-block MXFP4 DFlash2 drafter (`210.3 MiB`, frees `+483 MiB` vs `blk.40`, reinvested into MoE VRAM cache); fallback `SPEC_MODE=mtp`. |
| `KV_MODE` | `nvfp4` (`-ctk nvfp4 -ctv nvfp4`) | **V11** Native Vulkan `NVFP4-G16` QSA KV cache (`576 B/cell`, `-18.5%` mean / `-21.2%` p95 lower 32K KL vs `Q4_0`); override `KV_MODE=q4_0` or `KV_QUALITY=1`. |
| `EMBER_DFLASH2_ATTN_TAP` | `1` | **V11** Taps `attn_mix.cur` in `qwen4exp.cpp` (instead of `hc_stream_mean`), lifting DFlash2 acceptance 2–3×. |
| `EMBER_DFLASH2_N_MAX` / `SAM_N_MAX` | `3` / `7` (launchers) | **V11** Decouples DFlash2 block width (`3`, optimal RX 590 MoE expert union) from SAM (`7`, up to `83.47 t/s` on verbatim edits). |
| `EMBER_DFLASH2_COST_MODEL` / `_PENALTY_SYNC` / `_GRAMMAR_MASK` | `1` / `1` / `1` | **V11** RX 590 expert-union adaptive DFlash2 pruning, target presence/repeat penalty sync, and active grammar candidate masking. |
| `EMBER_SESSION_SAM` / `EMBER_REPO_SAM_DIR` | `1` / unset (opt-in) | **V11** Compaction-proof `131K`-token host-RAM Session-SAM (auto-enabled) + optional cross-file Repo-SAM (`0 MiB` VRAM). |
| `EMBER_SPEC_LOSSY_TAU` | `0` (100% lossless) | **V11** Opt-in experimental typical acceptance threshold (never enabled by default; never bypasses active grammar). |
| `EMBER_MTP_DRAFT_VOCAB_MAP` | `auto:65536` (launchers) | **V10** Zero-VRAM indexed rocket `Q5_K` draft vocab (`256 KiB` index tensor) for `SPEC_MODE=mtp`. |
| `EMBER_MTP_COST_MODEL` | `3` (launchers) | **V10/V11** Exact RX 590 MoE expert-union verify curve + probabilistic-aware gating (`v*=0` escape valve). |
| `EMBER_SAM_ADAPTIVE` / `EMBER_SAM_GRAMMAR_MASK` | `1` / `1` (launchers) | **V10/V11** Adaptive SAM circuit breaker + grammar-safe SAM token filtering. |
| `EMBER_MULTI_GRAPH_CACHE` / `EMBER_MOE_WATERFILL` | `1` / `1` | **V10/V11** Multi-slot decode graph cache + marginal-gain water-filling MoE VRAM allocation (`warm-profile-v11-ora.bin`). |
| `REASONING_BUDGET` | `-1` (unlimited) | **V10/V11** Optional `--reasoning-budget N` soft `<think>` guardrail. |
| `EMBER_VK_MULTI_ADD` / `EMBER_VK_HC_POST_FUSE` | `1` | **V9–V11** Polaris10 pure-FP32 `multi_add_f32` + 3-op Qwen4 `HC_POST_GATE3` fusion (`-408` dispatches/step). |
| `EMBER_QSA_DIRECT_SPARSE` / `EMBER_VK_LI_OPT` | `1` | **V8–V11** Direct compact I32 QSA sparse indices (`8 MiB`) + `2.0–2.8×` FP32 Lightning Indexer kernels. |
| `EMBER_MOE_HYBRID_GTT` / `_PREFILL` / `FUSE_MMID_SWIGLU` | `1` | **V3–V11** Zero-Sync Disjoint VRAM + GTT Hybrid MoE (`10.40 GB/s`) + `40/40` fused SwiGLU. |

---

## Credits & Upstream
Built on top of [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) (`0a59041a`) with inspiration from Ember/Tiel and Strata Vulkan optimizations. Licensed under MIT.
