# Polaris Quasar v10

**100.93 t/s (`32K`) / 97.97 t/s (`128K`!) / 86.72 t/s (`192K`!) / 72.39 t/s (`256K`!) / 58.89 t/s (`81K` filled!) & `+5.5%..+8.1%` real-world agentic PT-BR + Three.js throughput (`0` SAM death loops!) on Qwen4-35B-A3B MoE (`Ora-2.6bpw`) — hitting the hardware roofline on a 2018 AMD Radeon RX 590 (8 GB) + i7-7700 + 16 GB DDR4 (Vulkan / Mesa RADV 26.2.1).**

Supports **32K, 64K, 128K (`40/40` zero-sync, `6/6` Needle-in-a-Haystack @ `80K` & `110K`, zero spill up to 100% full context!), 192K (`40/40` zero-sync + GPU MTP!), and 256K** context lengths within the RX 590's `7.75 GiB` VRAM ceiling, with strict 5-Gate quality validation (**`0.0000%` Δ PPL across Gates 1–3, `6/6` NIH `80K`/`110K`, `3/3` Grammar/Tool-Calling**), zero-VRAM Indexed Rocket `Q5_K` Draft Vocab (`auto:65536` fixing the `94.1%` PT-BR & `<think>`/`<tool_call>` blind spot), exact RX 590 MoE Expert-Union MTP Cost Model v2 (`+ v*=0` escape valve), Adaptive SAM Circuit Breaker (`EMBER_SAM_ADAPTIVE=1`), 8-Slot Multi-Graph Decode Cache (`EMBER_MULTI_GRAPH_CACHE=1`), and Globally Optimal Marginal-Gain Water-Filling MoE VRAM Allocation (`EMBER_MOE_WATERFILL=1`).

> Full Portuguese engineering report: [`docs/QWEN4-TURBO-REPORT.md`](docs/QWEN4-TURBO-REPORT.md)

---

## Highlights & Measured Benchmarks (v10 vs v9, v8, v7, v6, v5, v4 & Baseline)

Tested on **AMD Radeon RX 590 8 GB** (Polaris10 / gfx803, SCLK 1545 MHz, MCLK pinned to 2000 MHz, Mesa 26.2.1 RADV ACO — **0 register spills / 0 scratch across all 423 pipelines**), **Intel Core i7-7700** (4c/8t, 4.2 GHz), **16 GB DDR4**, **CachyOS Linux**, running **Qwen4-35B-A3B `Ora-2.6bpw`** (`oracomputing/Qwen4-35B-A3B-Ora-GGUF`, `9,000 MiB` MoE trunk + `Q4_0` PLE).

| Profile | Model | Context | Zero-Sync | KV (Placement) | Speculation | `1836t` PP | `1836t` TG | `sam-edit` (512t) | Long PP / TG | Peak VRAM / GTT *(0.5s poll)* |
|---|---|---:|---|---|---|---|---:|---:|---|---:|
| Initial baseline (before project) | ISTA | 8K | 0/40 | Q8/Q8 (VRAM) | MTP2 (`0`) | 170.88 t/s | 24.71 t/s | — | — | ~7.4 GiB |
| Quasar v4 — 32K | `OPT_V1` | 32K | 40/40 | Q4/Q4 (VRAM) | MTP5 (`0.5`) | 277.91 t/s | 51.89 t/s | — | `6.2K`: 224.09 / 28.91 | 7.39 GiB |
| Quasar v5 — 32K | `Ora-2.6bpw` | 32K | 40/40 | Q4/Q4 (VRAM) | MTP5 (`0.5`) | 316.35 t/s | 61.41 t/s | — | `6.2K`: 280.20 / 32.58 | 7.48 GiB |
| Quasar v6 — 32K | `Ora-2.6bpw` | 32K | 40/40 | Q4/Q4 (VRAM) | MTP5 (`0.5`) | 315.10 t/s | 77.26 t/s | — | `6.2K`: 281.55 / 36.67 | 7.49 GiB |
| Quasar v7 — 128K | `Ora-2.6bpw` | 128K | 40/40 | Q4/Q4 (`KV_GTT=-1`) | MTP5 (`0.5`) | 303.55 t/s | 74.32 t/s | — | `27K`: 257.53 / 34.55 (`81K`: spill 10.19) | 7.39 GiB |
| Quasar v8 — 128K (Hero) | `Ora-2.6bpw` | 128K | 40/40 | Q4/Q4 (`KV_GTT=-1`) | Adaptive `2..6` | 316.67 t/s | 73.61 t/s | 57.60 t/s | `27K`: 272.94 / 41.35<br>`81K`: 252.96 / 47.41 | 7.48 / 6.18 GiB |
| Quasar v9 — 32K | `Ora-2.6bpw` | 32K | 40/40 | Q4/Q4 (VRAM) | SAM + Cost-Model v1 | 322.20 t/s | 100.48 t/s | 80.04 t/s | `6.2K`: 267.56 / 38.45 | 7.35 / 4.99 GiB |
| Quasar v9 — 128K (Hero) | `Ora-2.6bpw` | 128K | 40/40 | Q4/Q4 (`KV_GTT=-1`) | SAM + Cost-Model v1 | 320.58 t/s | 96.00 t/s | 75.80 t/s | `27K`: 275.72 / 40.72<br>`81K`: 255.83 / 59.33 | 7.541 / 6.178 GiB |
| **Quasar v10 — 32K (Peak)** | **`Ora-2.6bpw`** | **32K** | **40/40** | **Q4/Q4 (VRAM)** | **Adaptive SAM + CMv2 + `auto:65536`** | **320.92 t/s** | **100.93 t/s** | **78.47 t/s** | **`6.2K`: 292.90 / 38.40** (`65.0%` acc) | **7.351 / 4.994 GiB** |
| **Quasar v10 — 64K** | **`Ora-2.6bpw`** | **64K** | **40/40** | **Q4/Q4 (VRAM)** | **Adaptive SAM + CMv2 + `auto:65536`** | **318.74 t/s** | **92.29 t/s** | **72.81 t/s** | **`27K`: 281.93 / 34.90** (`+4.6%`, `67.1%` acc) | **7.148 / 5.587 GiB** |
| **Quasar v10 — 128K (Hero OpenCode)** | **`Ora-2.6bpw`** | **128K** | **40/40** | **Q4/Q4 (`KV_GTT=-1`)** | **Adaptive SAM + CMv2 + `auto:65536`** | **318.25 t/s** | **97.97 t/s** | **74.93 t/s** | **`6.2K`: 290.94 / 36.27** (`65.0%` acc)<br>**`27K`: 274.96 / 41.63** (`67.1%` acc)<br>**`81K`: 255.24 / 58.89** (`100%` acc)<br>**`110K` NIH: 244.98 / 41.95** (`3/3`!) | **7.469 / 6.178 GiB** *(81K)*<br>**7.573 / 6.178 GiB** *(110K)* |
| **Quasar v10 — 192K (40/40 + GPU MTP)** | **`Ora-2.6bpw`** | **192K** | **40/40** | **Q4/Q4 (`KV_GTT=-1`)** | **Adaptive SAM + CMv2 + `auto:65536`** | **318.07 t/s** | **86.72 t/s** | **69.95 t/s** | **`6.2K`: 291.10 / 33.19** | **7.006 / 7.128 GiB** |
| **Quasar v10 — 256K (Max Context)** | **`Ora-2.6bpw`** | **256K** | **29/40** | **Q4/Q4 (`KV_GTT=8`)** | **Adaptive SAM + CMv2 + `auto:65536`** | **292.88 t/s** | **72.39 t/s** | **62.19 t/s** | **`6.2K`: 263.55 / 29.80** | **6.958 / 6.172 GiB** |

**Key v10 gains over v9 (`0.000 GiB` extra VRAM, `0.0000%` Δ PPL, `6/6` NIH `80K`/`110K`, `3/3` Grammar/Tool-Calling):**
- **Real-world Agentic PT-BR + Three.js Throughput (interleaved A-B-A with live `--presence-penalty 0.35 --repeat-last-n 256`):**
  - `pt-think-256` (PT-BR `<think>` + technical explanation): **`+8.1%`** (`36.6 -> 39.58 t/s`, draft acc **`42.8% -> 55.4%`**)
  - `sam-loop-256` (Aetherblade Three.js TypeScript refactor): **`+7.2%`** (`38.3 -> 41.01 t/s`, draft acc **`52.5% -> 63.3%`**)
  - `pt-think-T06` (stochastic `T=0.6` PT-BR): **`+6.2%`** (`38.0 -> 40.39 t/s`, draft acc **`44.4% -> 57.3%`**)
  - `pt-pure-256` (pure Portuguese): **`+5.5%`** (`32.8 -> 34.58 t/s`, draft acc **`39.3% -> 49.1%`**)
  - Eliminated the `0.2%–4.1%` acceptance / `11.8–13.9 t/s` SAM death loops diagnosed in real 131K-token OpenCode sessions (`EMBER_SAM_ADAPTIVE=1` circuit breaker + `v*=0` MTP escape valve).
- **Zero-VRAM Indexed Rocket `Q5_K` Draft Vocab (`EMBER_MTP_DRAFT_VOCAB_MAP=auto:65536`):** Eliminates the `>= 65536` ID blind spot (`94.1%` of accented Portuguese tokens + `100%` of `<think>`/`</think>`/`<tool_call>`/`<|im_end|>` + high-ID code tokens) via a `256 KiB` row-index tensor in `mul_mat_vec_q5_k_bk256_bm32_idx` (`0 MiB` extra weight VRAM).
- **8-Slot Multi-Graph Decode Cache (`EMBER_MULTI_GRAPH_CACHE=1`):** Caches compiled decode `ggml_cgraph` instances for `n_tokens = 1..8`, adding **`+0.9%..+2.3%`** across code, PT-BR, and `long4k` (`0 MiB` VRAM).
- **Globally Optimal Marginal-Gain Water-Filling MoE Cache (`EMBER_MOE_WATERFILL=1`):** Replaces heuristic per-layer `n_hot` with greedy marginal-gain allocation from `warm-profile-v10-ora.bin`, lifting VRAM hit rate (`+0.42%`, `-1,415` GTT cold misses, `-850` decode swaps) and speeding up `mix`, `code`, `sam-loop`, and `long4k` (`+1.1%..+2.5%`, `0 MiB` VRAM).
- **5-Profile Gains & Long-Context:** `32K` hits **`100.93 t/s`**, `64K` `27K` jumps **`+4.6%`** (`33.36 -> 34.90 t/s`, `67.1%` acc), `128K` hits **`97.97 t/s`** (`+2.1%`) & `27K` **`41.63 t/s`** (`+2.2%`, `67.1%` acc), `192K` **`86.72 t/s`**, `256K` **`72.39 t/s`**!

### Quality Validation (5-Gate Integrity Suite)

| Gate | Test Configuration | Result | Target / Δ vs Baseline |
|---|---|---:|---:|
| **Gate 1** | `Ora-2.6bpw` + PLE `Q4_0` + KV `Q4_0/Q4_0` (`-c 512`, 8 chunks) | **`4.8716 ± 0.23875`** | **`0.0000%` (BIT-EXACT PASS)** |
| **Gate 2** | `Ora-2.6bpw` + PLE `Q4_0` + KV `Q8_0/Q4_0` (`-c 512`, 8 chunks) | **`4.8816 ± 0.23897`** | **`0.0000%` (BIT-EXACT PASS)** |
| **Gate 3** | `Ora-2.6bpw` Long-Context (`-c 8192`, 2 chunks, `-ub 1024`) | **`3.7535 ± 0.09015`** | **`<= 3.7574` (`-0.10%` PASS)** |
| **Gate 4** | Needle-in-a-Haystack @ **`80K` (`79,602t`)** & **`110K` (`109,401t`)**, 15%/50%/85% | **`6/6 PASS`** (`110K`: `244.98 PP / 41.95 TG / 7.573G VRAM`) | **`6/6` Exact + Zero Spill** |
| **Gate 5** | Grammar & Tool-Calling (`json_schema` `top_k=5`, XML `tool_calls` + `<think>`, `top_k=1` contradictory) + `--reasoning-budget 256` | **`3/3 PASS` + Budget PASS** | **`0` crashes, valid JSON/tools** |

---

## Core Engineering Optimizations

### 1. Indexed Zero-VRAM Rocket Draft Vocab (`EMBER_MTP_DRAFT_VOCAB_MAP=auto:65536`) — **New in v10 (`0 MiB` extra VRAM)**
- Auditing Qwen4's 248,320-token vocabulary revealed that truncating the draft `lm_head` to raw IDs `0..65535` made the MTP head completely blind to **`94.1%` of accented Portuguese tokens (`6,351 / 6,752`)**, **`100%` of control tokens (`<think>=248068`, `</think>=248069`, `<tool_call>=248058`, `</tool_call>=248059`, `<|im_end|>=248046`)**, and high-ID code/markdown tokens (` ``` =71093`).
- Added an indexed variant of the 8-thread/row `BM=32` `Q5_K` rocket shader (`mul_mat_vec_q5_k_bk256_bm32_idx`) that reads an `int32` row-index tensor (`src[2]`, `256 KiB`) directly against the existing full `lm_head` weights (`0 MiB` extra weight VRAM!), sorted ascending for GDDR5 coalescing.

### 2. Exact RX 590 MoE Expert-Union MTP Cost Model v2 (`EMBER_MTP_COST_MODEL=2`) & Adaptive SAM Circuit Breaker (`EMBER_SAM_ADAPTIVE=1`) — **New in v10 (`+5.5%..+8.1%` real-world agentic TG)**
- **`EMBER_MTP_COST_MODEL=2` (`common/speculative.cpp`):** Replaces linear verify-cost approximation with the measured RX 590 MoE expert-union latency curve `T(W) = 25 + 200 * (1 - (1 - 8/256)^W)` calibrated online via EWMA `v2_scale`, plus a `v*=0` escape valve (`obs[0] >= 4 && sigma[0] < 0.18f` skips `blk.40` for 8 rounds before running a 1-draft recovery probe).
- **`EMBER_SAM_ADAPTIVE=1` (`common/speculative.cpp`):** Eliminates the `0.2%–4.1%` acceptance / `11.8–13.9 t/s` SAM death loops observed under `--presence-penalty 0.35` by tracking SAM acceptance in `accept()`, triggering an exponential backoff cooldown (`2 -> 8 -> 24 -> 64` rounds) on consecutive zero-acceptance misses while restoring instantly (`cooldown = 0`) on `n_accepted >= 2` (preserving `100%` acceptance on verbatim code edits!).

### 3. 8-Slot Multi-Graph Decode Cache (`EMBER_MULTI_GRAPH_CACHE=1`) & Marginal-Gain Water-Filling MoE VRAM (`EMBER_MOE_WATERFILL=1`) — **New in v10 (`+2.0%..+4.5%` combined, `0 MiB` VRAM)**
- **`EMBER_MULTI_GRAPH_CACHE=1` (`src/llama-context.{h,cpp}`):** Caches up to 8 decode `ggml_cgraph` objects indexed by `n_tokens = 1..8` (`n_outputs == n_tokens`), avoiding per-step Vulkan graph rebuilds as adaptive MTP varies batch width `W` between `1` and `7` (`+0.9%..+2.3%`).
- **`EMBER_MOE_WATERFILL=1` (`src/llama-moe-cache.cpp`):** Allocates per-layer `n_hot` slots via greedy marginal-gain water-filling over the 40-layer historical probability mass from `warm-profile-v10-ora.bin` (`n_hot` dynamically spans `[88..152]` across layers), raising VRAM hit rate (`+0.42%`, `-1,415` cold-GTT misses, `-850` swaps) for `+1.1%..+2.5%` additional throughput.

### 4. Inherited Core Stack (v3–v9)
- **v9:** `O(1)` Online Suffix Automaton (`0.00 ms` draft), 40 KiB Persistent Warm Expert Profiles (`+70%` cold-start TG), 8-thread/row `BM=32` `Q5_K` Rocket `lm_head` (`2,192 GFLOP/s`), Polaris10 `MULTI_ADD` + 3-op Qwen4 `HC_POST_GATE3` fusion (`-408` dispatches/step).
- **v8:** Fixed `8 MiB` Direct Compact Sparse QSA (`top_k_mask_i32.comp`, zero spill to `128K`), `2.0–2.8×` FP32 Lightning Indexer (`_pf`/`_dc`), GPU `--presence-penalty` with MTP (`EMBER_GPU_PENALTIES_MTP=1`), short-prefill `BK=256` (`n=9..32`), and `llama_sampler_backend_detach()` grammar fix.
- **v7:** Constant-time `O(N·2048)` Sparse Flash Attention Prefill (`EMBER_VK_FA_SPARSE_PREFILL=1`), GPU-Direct `Vulkan0_GTT` KV Cache (`EMBER_VK_KV_GTT`), and 4-Wave Hybrid `EXPDEC` grouped MoE (`n=9..512`).
- **v3–v6:** Zero-Sync Disjoint VRAM + GTT Hybrid MoE (`10.40 GB/s`, `96.6%` of PCIe 3.0 x16 physical ceiling), 4-Wave `BK=256` LDS-B dense super-kernels, `40/40` mixed-quant fused SwiGLU, `EMBER_LAZY_GRAMMAR_BACKEND_SAMPLING=1`, and `tools/gguf-surgical-quant`.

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

## Key Environment Variables (v10)

| Variable | Default (GCN) | Description |
|---|---|---|
| `EMBER_MTP_DRAFT_VOCAB_MAP` | `auto:65536` (launchers) | **V10** Zero-VRAM indexed rocket `Q5_K` draft vocab (`256 KiB` index tensor) covering `100%` of special/control tokens (`<think>`, `</think>`, `<tool_call>`, `<|im_end|>`) + all `6,351` accented PT-BR tokens `>= 65536` + high-ID code tokens. |
| `EMBER_MTP_COST_MODEL` | `2` (launchers) | **V10** Exact RX 590 MoE expert-union verify curve `25 + 200*(1-(1-8/256)^W)` with EWMA calibration + `v*=0` escape valve (`sigma[0] < 0.18`). |
| `EMBER_SAM_ADAPTIVE` | `1` (launchers) | **V10** Adaptive SAM circuit breaker with exponential cooldown (`2 -> 8 -> 24 -> 64`) and instant recovery (`n_accepted >= 2`), eliminating `11.8–13.9 t/s` SAM death loops under `--presence-penalty`. |
| `EMBER_MULTI_GRAPH_CACHE` | `1` (launchers) | **V10** 8-slot decode graph cache (`n_tokens = 1..8`, `0 MiB` VRAM), adding `+0.9%..+2.3%` across variable-width MTP steps. |
| `EMBER_MOE_WATERFILL` | `1` (launchers) | **V10** Globally optimal greedy marginal-gain per-layer `n_hot` VRAM allocation driven by `warm-profile-v10-ora.bin` (`+0.42%` hit rate, `-1,415` GTT misses, `0 MiB` VRAM). |
| `REASONING_BUDGET` | `-1` (unlimited; launcher opt-in) | **V10** Optional `--reasoning-budget N` soft `<think>` guardrail (e.g. `REASONING_BUDGET=2400`). Verified compatible with XML `tool_calls`. |
| `EMBER_SAM_DRAFT` | `1` (launchers) | **V9** `O(1)` Online Suffix Automaton hybrid speculation (`0.00 ms` draft, `0 MiB` VRAM). |
| `EMBER_MOE_WARM_PROFILE` | `$LAB/warm-profile-v10-ora.bin` (launchers) | **V9/V10** Persistent `40 KiB` expert frequency profile pre-populating VRAM on startup (`+70%` cold-start TG). |
| `EMBER_VK_MULTI_ADD` / `EMBER_VK_HC_POST_FUSE` | `1` (launchers) | **V9** Polaris10 pure-FP32 `multi_add_f32` + 3-op Qwen4 `{SIGMOID, SCALE, DSV4_HC_POST}` fusion (`-408` dispatches/step). |
| `EMBER_VK_BK256_Q5K_BM32` | `1` | **V9/V10** 8-thread/row `BM=32` `Q5_K` rocket `lm_head` shader (`2,192 GFLOP/s`, `+47.4%` faster `lm_head`). |
| `EMBER_QSA_DIRECT_SPARSE` / `EMBER_VK_LI_OPT` | `1` | **V8** Direct compact I32 QSA sparse indices (`8 MiB` fixed) + `2.0–2.8×` FP32 Lightning Indexer kernels. |
| `EMBER_GPU_PENALTIES_MTP` | `1` | **V8** GPU `--backend-sampling` with `--presence-penalty` under MTP. |
| `EMBER_VK_FA_SPARSE_PREFILL` / `EMBER_VK_KV_GTT` | `1` / per-launcher | **V7** Constant-time `O(N·2048)` sparse Flash Attention prefill + GPU-direct `Vulkan0_GTT` KV Cache. |
| `EMBER_MOE_HYBRID_GTT` / `_PREFILL` / `FUSE_MMID_SWIGLU` | `1` (launchers) | **V3–V6** Zero-Sync Disjoint VRAM + GTT Hybrid MoE (`10.40 GB/s`) + `40/40` fused SwiGLU. |

---

## Credits & Upstream
Built on top of [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) (`0a59041a`) with inspiration from Ember/Tiel and Strata Vulkan optimizations. Licensed under MIT.
