# Polaris Quasar v12

> **High-throughput, long-context (`32K–256K`) Vulkan inference stack for Qwen4-35B-A3B MoE on legacy 8 GB AMD Polaris GPUs (`RX 590 / gfx803`) — hitting `43.26 t/s` weighted TG & `74.71%` acceptance across real 100K-context OpenCode sessions (`60.46 t/s` @ 97.3K ctx, `247–286 t/s` PP, `0 kB` swap!) with `Ora-2.6bpw` + `OceanZ DFlash2 MXFP4` (`+5.20 p.p.` pure acceptance vs Sagittarius-A) + `Q8_0` CPU Vision (`0 MiB` VRAM, `--image-min-tokens 1024`), native Vulkan `NVFP4` KV cache (`-18.5%` 32K KL), and opt-in zero-VRAM `Tree-GDN`, with `0` register spills and `7/7` Quality Gates passed.**

[![Engine](https://img.shields.io/badge/Engine-llama.cpp%20%40%200a59041-blue)](https://github.com/ggml-org/llama.cpp)
[![Backend](https://img.shields.io/badge/Backend-Vulkan%20%2F%20Mesa%20RADV%20ACO-red)](https://docs.mesa3d.org/drivers/radv.html)
[![Target GPU](https://img.shields.io/badge/Target%20GPU-AMD%20RX%20590%208GB%20(Polaris10%20%2F%20gfx803)-orange)](#target-hardware)
[![Quality Gates](https://img.shields.io/badge/Quality%20Gates-7%2F7%20PASS%20(100%25%20Lossless%20Default)-brightgreen)](#quality--integrity-validation-77-gates-passed)
[![License](https://img.shields.io/badge/License-MIT-lightgrey)](LICENSE)

> **Relatório técnico completo em português (v3–v12):** [`docs/QWEN4-TURBO-REPORT.md`](docs/QWEN4-TURBO-REPORT.md)

---

## What Is Polaris Quasar?

**Polaris Quasar** is a systems-engineering patchset, custom Vulkan GLSL shader suite, and launcher collection built on top of [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) (`commit 0a59041a`) to run **Qwen4-35B-A3B** — a 35-billion-parameter (3B active) hybrid Gated DeltaNet + Sparse Attention MoE model with Per-Layer Embeddings (PLE) — at **production agentic coding speeds** on a **2018 AMD Radeon RX 590 (8 GB VRAM)** and **16 GB DDR4 RAM**.

Out of the box, a 35B MoE model with `128K–256K` context exceeds 8 GB VRAM, stalls on CPU↔GPU synchronization, and suffers from low speculative acceptance and compounding KV quantization drift at long context. Polaris Quasar solves every layer of that stack — from **GCN wavefront shaders and zero-sync PCIe 3.0 GTT direct reads (`10.40 GB/s`, 96.6% of hardware roofline)** to **native Vulkan `NVFP4-G16` KV cache** and **hybrid `Sagittarius-A` DFlash2 + Suffix Automaton speculative decoding** — without sacrificing a single bit of output distribution fidelity.

---

## Models & Artifacts Used

Polaris Quasar v12 combines four open-weight artifacts designed to fit cleanly inside **8 GB VRAM + 16 GB Host RAM**:

| Component | Artifact | Size | Placement | Purpose |
|---|---|---:|---|---|
| **Official Target Model (Ora 2.6bpw)** | [`oracomputing/Qwen4-35B-A3B-Ora-GGUF`](https://huggingface.co/oracomputing/Qwen4-35B-A3B-Ora-GGUF) (`Ora-2.6bpw`) | `11.87 GB` | Disjoint **VRAM + GTT** (`40/40` zero-sync) | Main 35B-A3B MoE model (`4736 MiB` MoE VRAM cache at `128K`, `96.42%` VRAM hit rate, `39.95 t/s` lossless / `43.26 t/s` live 100K weighted @ `tau=0.85`, `247–286 t/s` PP, **`0 kB` swap**) |
| **Multimodal Vision Encoder (`0 MiB` VRAM)** | [`mmproj-Qwen4-35B-A3B-Q8_0.gguf`](https://huggingface.co/QUASAR-QAT/Qwen4-35B-A3B-GGUF) (`qwen3vl_merger`, `224 F32` bit-exact + `27 F16` `ffn_down` + `83 Q8_0`) | `614 MB` (`586 MiB`) | **Host CPU (`--no-mmproj-offload`)** | Full multimodal OCR/spatial vision with **`+0.000 GiB` VRAM overhead** (`--image-min-tokens 1024`, `--cache-ram 2048` zero-swap guard) |
| **Per-Layer Embeddings (PLE)** | `Qwen4-35B-A3B-ngram-Q4_0.gguf` (bit-exact equivalent across Base, Ora & Swift) | `10.73 GiB` | Host RAM (mmap / CPU lookup) | Qwen4 n-gram PLE table with `0 MiB` VRAM footprint (`Δ PPL = +0.12%` vs BF16) |
| **Parallel Speculative Drafter** | [`OceanZ/Qwen4-35B-A3B-DFlash2`](https://huggingface.co/OceanZ/Qwen4-35B-A3B-DFlash2) (`oceanz-DFlash2-MXFP4.gguf`, 524K long-context WiSE-FT merge) | `211.0 MiB` (+ `10 MiB` SWA-2048 KV) | **100% GPU VRAM** | 5-block parallel DFlash2 MXFP4 drafter (`+5.20 p.p.` pure lossless acceptance & `+7.6%` TG over Sagittarius-A; `82.28%` acc / `47.83 t/s` at 40K); replaces `blk.40` (`474.7 MiB`) and frees **`+483 MiB` VRAM** |

> **Experimental Archive & Overrides:** Experimental `Swift-Ora-2.6bpw` remains archived in `Swift-Ora-2.6bpw-exp/` (see [`docs/OPERATION-SWIFT-ORA.md`](docs/OPERATION-SWIFT-ORA.md)). Alternative `211 MiB` MXFP4 drafters (`sagittarius-a`, `dari-ai-agent`, `shunmoridev-onpolicy`, `dblaze-ft`) can be selected via `DRAFT_MODEL=...`. Override `SPEC_LOSSY_TAU=0` for strict lossless (`TVD=0`), `VISION=0` for text-only (`cache_ram=4096`), `IMAGE_MIN_TOKENS=0` for faster smaller-image CPU encoding, or `SPEC_MODE=mtp` to fall back to `blk.40` MTP.

---

## How It Works (System Architecture)

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│                          HOST CPU + 16 GB DDR4 RAM                           │
│  • Q4_0 PLE N-Gram Table (10.73 GiB) + token_embd (CPU)                      │
│  • Hybrid Speculative Front-End (0 MiB VRAM, < 0.05 ms CPU):                 │
│      1. Slot-SAM (O(1) online suffix automaton, up to 7-tok verbatim drafts) │
│      2. Session-SAM (131K compaction-proof ring surviving OpenCode compacts) │
│      3. Repo-SAM (optional 512K cross-file repository index, -1 sentinels)   │
│      4. Active Grammar Masking (JSON / XML <tool_call> safety)               │
│  • Cold MoE Expert Slabs in GTT (GPU-direct PCIe 3.0 @ 10.40 GB/s, 0-sync)   │
└───────────────────────────────────────┬──────────────────────────────────────┘
                                        │ PCIe 3.0 x16 (GPU-Direct GTT + Async Swaps)
┌───────────────────────────────────────▼──────────────────────────────────────┐
│              AMD RADEON RX 590 8 GB (Polaris10 / gfx803 · RADV ACO)          │
│                                                                              │
│  ┌──────────────────────────────┐     ┌───────────────────────────────────┐  │
│  │  Sagittarius-A DFlash2 MXFP4 │     │  Target Qwen4-35B-A3B (Ora-2.6)   │  │
│  │  (210 MiB + 10 MiB SWA KV)   │     │  • 40/40 Zero-Sync Disjoint MoE   │  │
│  │  • Taps attn_mix.cur (fixed) │────▶│    VRAM (4736 MiB) + GTT (4600M)  │  │
│  │  • Decoupled n_max=3 block   │     │    Water-Filling + 40KiB WarmProf │  │
│  │  • RX 590 expert-union cost  │     │  • Fused Gate+Up+SwiGLU (40/40)   │  │
│  │  • Target penalty + grammar  │     │  • Direct Compact Sparse QSA (8M) │  │
│  └──────────────────────────────┘     │  • Native Vulkan NVFP4-G16 KV     │  │
│                                       │    (576 B/cell, -18.5% 32K KL!)   │  │
│  Exact Lossless Verification ────────▶│  • GPU Backend Sampling + Lazy    │  │
│  (TVD = 0.0000 vs --spec-type none)   │    Grammar + Multi-Graph Cache    │  │
│                                       └───────────────────────────────────┘  │
└──────────────────────────────────────────────────────────────────────────────┘
```

### End-to-End Token Step Lifecycle
1. **Zero-Cost Exact-Match Drafting (`Slot-SAM -> Session-SAM -> Repo-SAM`):** Before touching the GPU drafter, the `O(1)` Suffix Automaton hierarchy checks the current prompt, the compaction-proof `131K` session ring, and (if configured) the project repository. On verbatim code edits, symbols, or repeated structures, it emits up to **7 tokens in `0.00 ms`**, filtered through the active JSON/XML grammar (`EMBER_SAM_GRAMMAR_MASK=1`).
2. **Parallel Neural Drafting (`Sagittarius-A DFlash2`):** When SAM misses, the 5-block MXFP4 DFlash2 drafter runs a single parallel pass conditioned on the target model's **`attn_mix.cur`** hidden states (`EMBER_DFLASH2_ATTN_TAP=1`), synchronized with target `--presence-penalty` / `--repeat-last-n`, masked by active grammar, and pruned by the exact RX 590 MoE expert-union latency curve (`EMBER_DFLASH2_N_MAX=3`).
3. **Zero-Sync Disjoint VRAM + GTT Verification:** The target model verifies all candidate tokens in one Vulkan command submission across all 40 layers without CPU round-trips. Hot experts (`92–95.5%` hit rate, pre-populated via marginal-gain water-filling from `warm-profile-v12-ora.bin`) execute from GDDR5 VRAM; cold experts stream directly from host GTT at **`10.40 GB/s`** through fused `Gate+Up+SwiGLU` Polaris10 GCN shaders (`0` register spills across all pipelines).
4. **Native Vulkan `NVFP4-G16` QSA Attention & Lossless Acceptance:** Attention layers read/write native `E2M1 + UE4M3/16` (`NVFP4`) KV blocks (`576 bytes/cell`, bit-exact to Qwen4's QAT KV format) via branchless vectorized `uvec4` shaders (`flash_attn_dequant.glsl`), keeping the QSA Lightning Indexer in `Q4_0` with a fixed `8 MiB` compact sparse index buffer. Verified tokens are accepted losslessly (`TVD = 0.0000` vs `--spec-type none`).

---

## Core Technology Stack

### 1. Native Vulkan `NVFP4-G16` KV Cache (`-ctk nvfp4 -ctv nvfp4`) — *v11+*
- Qwen4-35B-A3B was QAT-trained with **NVFP4 (`E2M1` + `UE4M3` per 16 elements)** KV cache. Standard `Q4_0` introduces asymmetric quantization drift that compounds at long context.
- Implements full native Vulkan GPU `NVFP4` KV quantization and FlashAttention dequantization ([`copy_to_quant.comp`](shaders/copy_to_quant.comp), [`fa_types.glsl`](shaders/fa_types.glsl), [`flash_attn_dequant.glsl`](shaders/flash_attn_dequant.glsl), `ggml-vulkan.cpp`, `llama-kv-cache.cpp`).
- **Exact same memory footprint as `Q4_0` (`576 B/cell` = `+0.000 GiB` VRAM)**, `~0%` decode latency overhead, and empirically cuts **32,768-token KL divergence vs `Q8_0/Q8_0` by `-18.5%` mean and `-21.2%` at p95**.

### 2. `Sagittarius-A` DFlash2 + `attn_mix.cur` Tap + Decoupled `DFlash2=3 / SAM=7` — *v11+*
- **VRAM Windfall (`+483 MiB`):** Skipping `blk.40` (`474.74 MiB`) and running `Sagittarius-A` (`210.3 MiB`) with `--spec-draft-n-ubatch 64` frees `+483 MiB` of VRAM, allowing `128K` MoE VRAM cache to jump from `4096 -> 4736 MiB` (`92–95.5%` hit rate) while keeping comfortable VRAM headroom even at `110K` context (`7.447 GiB` peak).
- **`attn_mix.cur` Tap (`llama_set_embeddings_layer_inp_attn`):** Fixes upstream `qwen4exp.cpp` (which tapped `hc_stream_mean`, yielding only `11–20%` acceptance) by tapping `attn_mix.cur`, lifting acceptance 2–3× to **`75.7%` (`T=0.0`) / `71.4%` (`T=0.6`)**.
- **Parallel-Block Coherence & Decoupled Width:** Keeps DFlash2's 3-token parallel block coherent along the greedy mode (`EMBER_DFLASH2_N_MAX=3`, minimizing RX 590 PCIe expert union) while `SAM` retains full 7-token verbatim bursts (`79.44–83.47 t/s`), with target penalty sync, `v*=0` low-acceptance escape valve, and active grammar masking.

### 3. Compaction-Proof `Session-SAM` & Cross-File `Repo-SAM` — *v11+*
- **`EMBER_SESSION_SAM=1` (on by default, `0 MiB` VRAM):** Persistent `131K`-token host-RAM Suffix Automaton that survives OpenCode context compactions and automatically accelerates any project you open.
- **`EMBER_REPO_SAM_DIR` (optional, `0 MiB` VRAM):** Recursively indexes up to `512K` tokens across a codebase (skipping `.git`, `node_modules`, `build`, `dist`, binaries; `-1` file sentinels) for `0.00 ms` cross-file symbol drafting.
- **`EMBER_SPEC_LOSSY_TAU` (opt-in research flag, default `0.0` = 100% lossless):** Experimental typical acceptance knob (never enabled by default; never bypasses grammar).

### 4. Zero-VRAM `Tree-GDN` + Unified `CaDDTree` (Opt-In Research Engine) — *New in v12*
- **Zero-VRAM Register Checkpoint (`0` LDS, `+0.000 GiB` VRAM):** Implements single-pass 2-branch tree verification directly inside [`gated_delta_net.comp`](shaders/gated_delta_net.comp) (`s_root[ROWS_PER_LANE]` register checkpoint with 8-bit `0xFF` bit-packing), [`ssm_conv.comp`](shaders/ssm_conv.comp) (fork-lag redirect), pure-DAG `ggml_concat` PLE lag redirect, `pos_relabel_no_shift` (zero double-RoPE / M-RoPE safe), `llama_kv_cache_iswa::tree_commit_branch` (covering `ctx_dft`), and separate MGC decode slots (`8..15`).
- **Unified Cost-Model `CaDDTree` (`W=3/4` Budget-Neutral Swap):** Evaluates linear `W=1..4` vs tree `1+1 @ W=3` and `2+1 @ W=4` jointly on the live RX 590 verify curve without expanding to `W=5`.
- **Honest A-B-A Policy (`TREE_GDN=0` by default):** Achieved **`33–38.5%`** Branch B hit rate and beat linear on hard coding/editing (`code_novel +2.4%`, `sam_edit +3.3%`), while linear `W=4` remained faster on repetitive loops (`sam_loop`) and overall weighted average (`41.73` vs `41.41 t/s` lossless; `45.12` vs `44.67 t/s` at `tau=0.85`). Following strict A-B-A discipline, `Tree-GDN` ships cleanly **opt-in (`TREE_GDN=0`)**.

### 5. Polaris10 GCN / RADV ACO Foundation (v3–v10)
- **Zero-Sync Disjoint VRAM + GTT Hybrid MoE (`EMBER_MOE_HYBRID_GTT=1`):** Wave-uniform VRAM/GTT expert routing (`0 MiB` duplication, `10.40 GB/s` GPU-direct PCIe 3.0), `40/40` fused `Gate+Up+SwiGLU` kernels, async CRF promotions, and real page-cache eviction (`MADV_PAGEOUT` + `MADV_DONTNEED`).
- **Marginal-Gain Water-Filling & 40 KiB Warm Profiles (`EMBER_MOE_WATERFILL=1`):** Allocates per-layer `n_hot` slots globally by marginal probability mass (`+70%` cold-start TG).
- **Polaris10 Compute Super-Kernels:** 4-wave `BK=256` LDS-B dense kernels, `BM=32` `Q5_K` rocket `lm_head` (`2,192 GFLOP/s`) + zero-VRAM indexed `auto:65536` variant for MTP fallback, pure-FP32 `MULTI_ADD` + 3-op Qwen4 `HC_POST_GATE3` fusion (`-408` dispatches/step), and 8-slot Multi-Graph Decode Cache.
- **Zero-Spill Long-Context QSA (`32K–256K`):** Fixed `8 MiB` Direct Compact Sparse QSA (`top_k_mask_i32.comp`), `2.0–2.8×` FP32 Lightning Indexer (`_pf`/`_dc`), `O(N·2048)` Sparse Flash Attention prefill, and GPU-direct `Vulkan0_GTT` KV placement (`EMBER_VK_KV_GTT`).

---

## Benchmarks & Performance Progression

### 1. Controlled 128K Agentic A-B-A Suite (`seed=42`, `--presence-penalty 0.35 --repeat-last-n 256 --jinja --backend-sampling`, 100% Lossless)

| Config (`128K` Context) | `T=0.0` Weighted (`acc%`) | `T=0.6` Weighted (`acc%`) | `code_novel` (`0.0 / 0.6`) | `pt_think` (`0.0 / 0.6`) | `sam_loop` (`0.0 / 0.6`) | `sam_edit` (`0.0 / 0.6`) | `tool_call` (`0.0 / 0.6`) | Peak VRAM / GTT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Quasar v10 Control** (`blk.40` MTP, `Q4_0`, `4096 MiB`) | `46.16` (`68.4%`) | `44.39` (`67.8%`) | `38.62 / 34.76` | `42.06 / 39.92` | `45.43 / 40.90` | `59.02 / 65.30` | `42.77 / 43.32` | `7.102 / 6.178 GiB` |
| **Quasar v11 (`DFlash2=4, SAM=7`, `NVFP4`, `4544 MiB`)** | `48.91` (`73.7%`) | **`48.04` (`71.0%`, `+8.2%`)** | `38.44 / 39.16` | `44.39 / 42.30` | **`51.20 / 43.75`** | `66.75 / 73.02` | `38.34 / 39.94` | `7.041 / 5.546 GiB` |
| **Quasar v11 Hero (`DFlash2=3, SAM=7`, `NVFP4`, `4544 MiB`)** | **`50.09` (`75.7%`, `+8.5%`)** | **`47.49` (`71.4%`, `+7.0%`)** | **`40.18 / 39.48`** | **`46.77 / 41.84`** | **`48.85 / 41.98`** | **`68.28 / 71.05`** | **`41.03 / 42.81`** | **`7.017 / 5.546 GiB`** |

### 2. Full 5-Profile V11–V12 Matrix (`NVFP4/NVFP4`, `Sagittarius-A DFlash2=3`, `SAM=7`, `0.5s` VRAM/GTT Polling)

| Profile | Zero-Sync | KV Placement | MoE VRAM Cache | `code` (256t) | `sam` (512t) | `pt_think` (`T=0.6`) | `sam_loop` (`T=0.6`) | Long-Context (`PP / TG`) | Peak VRAM / GTT |
|---|---|---|---:|---:|---:|---:|---:|---|---:|
| **`32K`** | `40/40` | `NVFP4` (VRAM) | `4864 MiB` | **`52.91 t/s`** | **`83.47 t/s`** | `36.38 t/s` | **`45.85 t/s`** | — | `7.407 / 4.479 GiB` |
| **`64K`** | `40/40` | `NVFP4` (VRAM) | `4352 MiB` | **`52.86 t/s`** | **`77.64 t/s`** | `36.57 t/s` | — | **`27K`: `246.79` / `35.58 t/s`** | `7.190 / 4.996 GiB` |
| **`128K Hero` (v11.1 / v12)** | `40/40` | `NVFP4` (`KV_GTT=-1`) | `4736 MiB` | **`55.52 t/s`** | **`82.12 t/s`** | **`43.11 t/s`** | **`46.29 t/s`** | **`27K`: `260.17` / `33.73 t/s`**<br>**`81K`: `248.99` / `65.16 t/s`** | **`7.450 / 5.364 GiB`** *(81K)*<br>**`7.447 GiB`** *(110K NIH)* |
| **`192K`** | `40/40` | `NVFP4` (`KV_GTT=-1`) | `4096 MiB` | **`49.54 t/s`** | **`74.32 t/s`** | `34.60 t/s` | — | — | `6.875 / 6.367 GiB` |
| **`256K`** | `32/40` | `NVFP4` (`KV_GTT=8`) | `3840 MiB` | **`47.85 t/s`** | **`69.22 t/s`** | `33.06 t/s` | — | — | `7.112 / 5.829 GiB` |

### 3. Historical Evolution on the Exact Same 2018 RX 590 (8 GB)

| Milestone | Context | Highlights | Measured Throughput |
|---|---:|---|---|
| Initial Baseline (pre-Quasar) | `8K` | Stock `llama.cpp`, `0/40` zero-sync, `Q8/Q8` | `24.71 t/s` TG / `170.88 t/s` PP |
| Quasar v4–v6 | `32K` | Zero-Sync Hybrid MoE (`10.40 GB/s`), fused SwiGLU, `BK=256` | `51.89 -> 77.26 t/s` TG / `316 t/s` PP |
| Quasar v7–v8 | `128K` | Sparse FA Prefill, `Vulkan0_GTT` KV, Direct Compact QSA (`8 MiB`), zero spill | `73.61 t/s` (`81K`: `47.41 t/s`) |
| Quasar v9–v10 | `32K–256K` | Online SAM, Warm Profiles, Indexed `auto:65536` `Q5_K` rocket, Water-Filling, Adaptive SAM | `100.93 t/s` (`32K`), `44.39 t/s` (`128K` `T=0.6` agentic) |
| **Quasar v11.1** | `32K–256K` | `Sagittarius-A` DFlash2 (`attn_mix.cur`, `df3/sam7`, `v*=0` escape), Native Vulkan `NVFP4` KV (`-18.5%` 32K KL), `4736 MiB` MoE VRAM (`128K`), `Session/Repo-SAM` | `55.52 t/s` (`128K` code) / `82.12 t/s` (`128K` sam) / `65.16 t/s` (`81K` filled!) / `39.69 t/s` real OpenCode (`95.49%` VRAM hits) |
| **Quasar v12 (Current)** | **`32K–256K`** | **Zero-VRAM `Tree-GDN` + Unified `CaDDTree` (opt-in `TREE_GDN=0`), clean A-B-A validation (`0.00%` drift), `SPEC_LOSSY_TAU=0.85` Hero path validated `> 41 t/s` across ALL 5 scenarios** | **`45.12 t/s` weighted (`41.35–49.99 t/s` across ALL 5 scenarios @ `tau=0.85`, grammar 100% lossless) \| `41.73 t/s` strict lossless default** |

### 4. Real-World OpenCode Production Session Telemetry (`128K`, Up to `105K` Context)

| Production Metric (Live OpenCode Agentic Coding) | Quasar v9 (`417 turns`, `555K` tok) | Quasar v11.0 (`92 turns`, `157K` tok) | **Quasar v11.1 (`82 turns`, `103K` tok)** | Jump (v11.1 vs v9) |
|---|---:|---:|---:|---:|
| **Weighted TG (sustained)** | `34.47 t/s` | `37.85 t/s` | **`39.69 t/s`** (peak **`70.57 t/s`**!) | **`+15.1%` (`+5.22 t/s`)** |
| **Real Draft Acceptance** | `45.9%` | `63.9%` | **`68.6%`** (`62,614 / 91,217`) | **`+22.7 p.p.` (`+49.5%` rel.)** |
| **Turns `>= 45 t/s`** | `18.9%` (`79/417`) | `8.7%` (`8/92`) | **`26.8%` (`22/82`)** | **`+7.9 p.p.`** |
| **Slow Turns `< 20 t/s` (Death Loops)** | `17` (`min 11.84`) | `5` (`min 15.31`) | **`0 (ZERO!)`** (`min 22.56 t/s`) | **100% Eliminated** |
| **MoE VRAM Hit Rate (`40,014` steps)** | `~89%` | `~91.3%` | **`95.49%`** (`40.3M / 42.2M` hits!) | **`+6.5 p.p.`** |
| **VRAM @ `105K` Context** | `~7.54 GiB` | `7.268 GiB` | **`7.427 GiB`** (`+323 MiB` free!) | **Zero Spill** |

### 5. V12 Interleaved A-B-A Validation (`128K`, `T=0.6`, `seed=42`, `CACHE=4736`, `NVFP4/NVFP4`, `0.00%` Warmup Drift)

*All shipped Git/launcher defaults remain **100% lossless** (`TREE_GDN=0`, `SPEC_LOSSY_TAU=0`). `SPEC_LOSSY_TAU` is strictly bypassed whenever active grammar (`json_schema` / XML `<tool_call>`) or `EOG` is active:*

| V12 Configuration (`128K`, `T=0.6`, `seed=42`) | Weighted TG | Accept % | `pt_think` | `code_novel` | `sam_loop` | `sam_edit` | `tool_call` *(100% lossless)* | Peak VRAM | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **V12 Linear Default (`TREE_GDN=0, tau=0.0`)** | **`41.73 t/s`** | `62.7%` | `37.89` | `39.24` | **`46.17`** | `41.97` | **`44.79`** | `7.209 GiB` | **Default (Lossless)** |
| `Tree-GDN W=5` add-on (`tau=0.0`) | `40.11 t/s` | `65.0%` | `37.09` | `38.63` | `43.23` | `40.42` | `41.83` | `7.209 GiB` | Rejected (`+7%` MoE evals) |
| `Unified CaDDTree` `W=3/4` Swap (`tau=0.0`) | `41.41 t/s` | `64.7%` | `37.93` | **`40.19` (`+2.4%`)** | `43.06` | **`43.34` (`+3.3%`)** | `44.14` | `7.209 GiB` | **Opt-In (`TREE_GDN=1`)** |
| **V12 Linear + `SPEC_LOSSY_TAU=0.85`** | **`45.12 t/s` (`+8.1%`)** | **`68.3%`** | **`41.35`** | **`42.07`** | **`49.99`** | **`47.97`** | **`44.58`** | **`7.196 GiB`** | **All 5 Scenarios `> 41 t/s`!** |
| `Unified CaDDTree` + `SPEC_LOSSY_TAU=0.85` | `44.67 t/s` | `69.1%` | **`41.66`** | **`42.23`** | `46.84` | **`48.05`** | `44.45` | `7.196 GiB` | Opt-In (`TREE_GDN=1`) |

*(V11.1 single-pass Pareto check on `SPEC_LOSSY_TAU` also passed `5/5` math/code/json/tool smoke tests at `tau = 0.85 / 0.75 / 0.65`.)*

---

## Quality & Integrity Validation (`7/7` Gates Passed)

Every default in Polaris Quasar v12 is **100% mathematically lossless** and verified across all seven integrity gates (`0.0000%` Δ vs v11.1 on Gates 1–3; `Tree-GDN` exact `T=0.0` bonus `da = 0.000000` & SHA256 verified):

| Gate | Test Configuration | Measured Result | Verdict |
|---|---|---:|---|
| **Gate 1** | `Ora-2.6bpw` + PLE `Q4_0` + KV `Q4_0/Q4_0` (`-c 512`, 8 chunks, `EXPDEC_MAX_N=256`) | **`4.8716 ± 0.23875`** (`0.0000%` Δ) | **BIT-EXACT PASS** |
| **Gate 2** | `Ora-2.6bpw` + PLE `Q4_0` + KV `Q8_0/Q4_0` (`-c 512`, 8 chunks, `EXPDEC_MAX_N=256`) | **`4.8816 ± 0.23897`** (`0.0000%` Δ) | **BIT-EXACT PASS** |
| **Gate 3** | Long-Context PPL (`-c 8192`, 2 chunks, `-ub 1024`) | `Q4_0: 3.7535` \| `NVFP4: 3.7571` (`<= 3.7574`) | **PASS** |
| **Gate 4** | True Needle-in-a-Haystack @ **`80,077t`** & **`110,028t`** (85%/50%/15%, `CACHE_MIB=4736`, `NVFP4`) | **`6/6 PASS`** (`110K` peak **`7.447 GiB` VRAM**, `92.80%` hit rate) | **ZERO-SPILL PASS** |
| **Gate 5** | Grammar & Tool-Calling (`json_schema top_k=5`, XML `tool_calls + <think>`, `top_k=1` contradictory) + `--reasoning-budget 256` | **`4/4 PASS`** (`0` crashes, valid JSON/tools) | **PASS** |
| **Gate 6** | Stochastic Distribution Equivalence (`N=60` seeds @ `T=0.6` vs `--spec-type none`) | **Hero: `TVD = 0.0000` (`chi2 = 0.000`)**<br>Probabilistic: `TVD = 0.0667` (`chi2 = 0.708`) | **100% LOSSLESS PASS** |
| **Gate 7** | **True 32,768-Token Teacher-Forced KL Divergence** (`64` probes vs `Q8_0/Q8_0`, identical `576 B/cell`) | **`NVFP4`: `mean=0.002225` (`p95=0.011098`)**<br>`Q4_0`: `mean=0.002730` (`p95=0.014077`) | **`-18.5%` / `-21.2%` LOWER KL PASS** |

---

## Target Hardware

Benchmarked and tuned on:
- **GPU:** AMD Radeon RX 590 8 GB (`Polaris10 / gfx803`, `7.75 GiB` VRAM, `7.78 GiB` GTT, SCLK `1545 MHz`, MCLK `2000 MHz`)
- **Driver:** Linux Mesa `26.2.1` RADV ACO (**0 register spills / 0 scratch**)
- **CPU / RAM:** Intel Core i7-7700 (4c/8t, `4.2 GHz`) + `16 GB` DDR4
- **OS:** CachyOS Linux (kernel `7.2+`)

*(Also compatible with other 8 GB AMD Polaris/Vega/RDNA Vulkan GPUs — adjust `CACHE_MIB` / `GTT_MIB` as needed.)*

---

## Quick Start

### 1. Clone & Build
```bash
git clone https://github.com/Haz4rdovisk/polaris-quasar.git
cd polaris-quasar
./apply-and-build.sh
```
This checks out `ggml-org/llama.cpp@0a59041a`, applies [`patches/polaris-quasar.patch`](patches/polaris-quasar.patch), compiles Vulkan-accelerated `llama-server`, `llama-perplexity`, `llama-quantize`, and builds `tools/gguf-surgical-quant`.

### 2. Download Models
Download the three GGUF artifacts and set paths (or place them at the launcher defaults):
- **Target model:** `Qwen4-35B-A3B-Ora-2.6bpw-00001-of-00002.gguf` (+ shard `00002`)
- **PLE table:** `Qwen4-35B-A3B-ngram-Q4_0.gguf`
- **DFlash2 drafter:** `Qwen4-35B-A3B-DFlash2-MXFP4.gguf` from [`Betelgeuse-AI/sagittarius-a`](https://huggingface.co/Betelgeuse-AI/sagittarius-a)

### 3. Launch OpenAI-Compatible Server
```bash
# 128K Hero (recommended for OpenCode / agentic coding — DFlash2=3 + v*=0 escape, SAM=7, NVFP4 KV, 4736 MiB MoE cache)
./launchers/run-qwen4-turbo-128k.sh

# 32K Peak Speed (83.47 t/s sam, 4864 MiB MoE cache, NVFP4 in VRAM)
./launchers/run-qwen4-turbo-32k.sh

# 64K Balanced (4352 MiB MoE cache, NVFP4 in VRAM)
./launchers/run-qwen4-turbo-64k.sh

# 192K Extended Context (40/40 zero-sync, 4096 MiB MoE cache)
./launchers/run-qwen4-turbo-192k.sh

# 256K Maximum Context (3840 MiB MoE cache, KV_GTT=8)
./launchers/run-qwen4-turbo-256k.sh
```

### 4. Useful Runtime Overrides
```bash
# Opt-in ultra-conservative relaxed acceptance (>41 t/s across ALL 5 scenarios, 45.12 t/s weighted; grammar/EOG remain 100% lossless):
SPEC_LOSSY_TAU=0.85 ./launchers/run-qwen4-turbo-128k.sh

# Opt-in zero-VRAM Tree-GDN + Unified CaDDTree (W=3/4 budget-neutral swap; boosts novel coding/edits):
TREE_GDN=1 ./launchers/run-qwen4-turbo-128k.sh

# Index an active project repository in host RAM (0 MiB VRAM) for cross-file SAM drafting:
REPO_SAM_DIR=/path/to/your/project ./launchers/run-qwen4-turbo-128k.sh

# Optional soft <think> guardrail (cap reasoning at 2400 tokens):
REASONING_BUDGET=2400 ./launchers/run-qwen4-turbo-128k.sh

# Use DFlash2 width=4 (higher T=0.6 peak: 48.04 t/s) or fall back to Q4_0 KV / blk.40 MTP:
DFLASH2_N_MAX=4 ./launchers/run-qwen4-turbo-128k.sh
KV_MODE=q4_0 ./launchers/run-qwen4-turbo-128k.sh
SPEC_MODE=mtp ./launchers/run-qwen4-turbo-128k.sh
```

---

## Key Environment Variables (v12)

| Variable | Default | Description |
|---|---|---|
| `SPEC_MODE` / `DRAFT_MODEL` | `dflash2` / `OceanZ DFlash2 MXFP4` | 5-block MXFP4 DFlash2 drafter (`211.0 MiB`, frees `+483 MiB` vs `blk.40`; `+5.20 p.p.` pure lossless acceptance & `+7.6%` TG over Sagittarius-A); fallback `SPEC_MODE=mtp`. |
| `VISION` / `MMPROJ_OFFLOAD` / `IMAGE_MIN_TOKENS` | `1` / `0` / `1024` | Multimodal `mmproj-Qwen4-35B-A3B-Q8_0.gguf` (`614 MB`) on host CPU (`+0.000 GiB` VRAM, Qwen-VL 1024-token grounding floor); set `VISION=0` for text-only. |
| `CACHE_RAM` | `2048` (`VISION=1`) / `4096` (`VISION=0`) | Host prompt-cache cap; auto-trimmed to `2048 MiB` (`1536 MiB` on 192K/256K) with CPU Vision to guarantee **`VmSwap = 0 kB`** up to `100K+` context on 16 GB RAM. |
| `TEMP` / `PRESENCE_PENALTY` / `REPEAT_LAST_N` | `0.6` / `0.35` / `256` | Server-side sampling defaults (prevents clients from inheriting Qwen4 GGUF's `T=1.0` default); synced directly into DFlash2 via `penalty_sync=1`. |
| `SPEC_LOSSY_TAU` (`EMBER_SPEC_LOSSY_TAU`) | `0.85` (`0` = lossless) | Conservative typical acceptance threshold (`43.26 t/s` live 100K weighted / `74.71%` acc; strictly bypassed under grammar/EOG); set `SPEC_LOSSY_TAU=0` for strict `TVD=0` lossless. |
| `KV_MODE` / `KV_QUALITY` | `nvfp4` / `0` | Native Vulkan `NVFP4-G16` KV cache (`576 B/cell`, `-18.5%` 32K KL); set `KV_MODE=q4_0` or `KV_QUALITY=1` (`Q8_0/Q4_0`). |
| `EMBER_DFLASH2_ATTN_TAP` | `1` | Taps `attn_mix.cur` in `qwen4exp.cpp` for Qwen4 DFlash2 (2–3× acceptance lift). |
| `EMBER_DFLASH2_N_MAX` / `SAM_N_MAX` | `3` / `7` | Decouples DFlash2 parallel width (`3`) from SAM verbatim burst length (`7`). |
| `EMBER_DFLASH2_COST_MODEL` / `_ESCAPE` / `_PENALTY_SYNC` / `_GRAMMAR_MASK` | `1` / `1` / `1` / `1` | RX 590 expert-union adaptive DFlash2 pruning, `v*=0` low-acceptance escape valve, target penalty sync, and active grammar masking. |
| `TREE_GDN` / `TREE_SWAP` / `TREE_THRESH` / `TREE_MIN_ALT_P` / `TREE_SWAP_RATIO` | `0` / `1` / `0.68` / `0.18` / `1.04` | Opt-in zero-VRAM `Tree-GDN` + Unified `CaDDTree` (`W=3/4` budget-neutral swap; `0` LDS, `+0.000 GiB` VRAM). |
| `EMBER_SESSION_SAM` / `EMBER_REPO_SAM_DIR` | `1` / unset | Compaction-proof `131K` host-RAM Session-SAM + optional `512K` cross-file Repo-SAM (`0 MiB` VRAM). |
| `EMBER_SAM_ADAPTIVE` / `EMBER_SAM_GRAMMAR_MASK` | `1` / `1` | Adaptive SAM circuit breaker (eliminates death loops) + grammar-safe SAM filtering. |
| `EMBER_MOE_HYBRID_GTT` / `EMBER_MOE_WATERFILL` | `1` / `1` | Zero-Sync Disjoint VRAM + GTT Hybrid MoE (`10.40 GB/s`) + marginal-gain water-filling (`warm-profile-v11-ora.bin`). |
| `EMBER_VK_FUSE_MMID_SWIGLU` / `EMBER_VK_MULTI_ADD` / `EMBER_VK_HC_POST_FUSE` | `1` / `1` / `1` | `40/40` fused MoE SwiGLU + Polaris10 `multi_add_f32` + 3-op Qwen4 `HC_POST_GATE3` fusion (`-408` dispatches/step). |
| `EMBER_QSA_DIRECT_SPARSE` / `EMBER_VK_FA_SPARSE_PREFILL` / `EMBER_VK_KV_GTT` | `1` / `1` / per-profile | Fixed `8 MiB` compact sparse QSA + constant-time sparse FA prefill + GPU-direct GTT KV placement. |

---

## DFlash2 Drafter Arena & 100K Zero-Swap Production Record (RX 590)

5-way drop-in `211.00 MiB MXFP4` DFlash2 shootout on `Ora-2.6bpw` (`128K`, `NVFP4`, identical prompts):

| # | Drafter (`211 MiB MXFP4`) | Pure DFlash2 Acc (`T=0`, `tau=0`, `SAM=0`) | Pure `wTG` (`tau=0`, `SAM=0`) | 40K Context Acc (`tau=0.85`) | 40K `wTG` (`tau=0.85`) |
|---|---|---:|---:|---:|---:|
| 🥇 | **`OceanZ/Qwen4-35B-A3B-DFlash2`** | **`72.98%`** (**`+5.20 p.p.`**) | **`45.18 t/s`** (**`+7.3%`**) | **`82.28%`** (`75.09%` DFlash2) | **`45.47 t/s`** (**`+7.6%`**) |
| 🥈 | `dari-ai/Qwen4-35B-A3B-DFlash2-Agent` | `70.52%` (`+2.74 p.p.`) | `43.09 t/s` | `82.32%` (`74.34%` DFlash2) | `44.67 t/s` |
| 🥉 | `shunmoridev/...-OnPolicy-Distill` | `69.75%` (`+1.97 p.p.`) | `44.89 t/s` | `78.94%` (`71.23%` DFlash2) | `44.33 t/s` |
| 4 | `nxtlvltech/DBlaze-FT-Qwen4-35B-A3B` | `68.88%` (`+1.10 p.p.`) | `44.58 t/s` | `76.59%` (`70.40%` DFlash2) | `44.66 t/s` |
| 5 | `Betelgeuse-AI/sagittarius-a` *(prev base)* | `67.78%` | `42.09 t/s` | `79.63%` (`70.62%` DFlash2) | `42.25 t/s` |

**Live Production OpenCode Validation (`Ora-2.6bpw` + `OceanZ` + `Q8_0` CPU Vision + `cache_ram=2048` + `temp=0.6` + `tau=0.85`):**
- **35 consecutive turns / `85,569` generated tokens up to `100,209` occupied context:** **`43.26 t/s`** weighted TG, **`74.71%`** aggregate acceptance (`60.46 t/s` / `92.2%` @ `97.3K` ctx; `54.84 t/s` over an `8,192`-token turn @ `68.8K` ctx), `0` acceptance collapses, `VRAM = 7.475 GiB`, **`VmSwap = 0 kB`**!

---

## Repository Structure

```text
polaris-quasar/
├── apply-and-build.sh              # Clones llama.cpp @ 0a59041a, applies patch, builds binaries + tools
├── patches/
│   └── polaris-quasar.patch        # Complete unified v12 diff against ggml-org/llama.cpp@0a59041a
├── shaders/                        # Modified & added Vulkan GLSL compute shaders (incl. NVFP4 KV, Tree-GDN & Polaris GCN)
├── launchers/
│   ├── run-qwen4-turbo-32k.sh      # 32K peak profile (4864 MiB MoE, NVFP4 VRAM, 83.47 t/s sam)
│   ├── run-qwen4-turbo-64k.sh      # 64K balanced profile (4352 MiB MoE, NVFP4 VRAM, 27K: 35.58 t/s)
│   ├── run-qwen4-turbo-128k.sh     # 128K Hero OpenCode profile (v12: 4736 MiB MoE, NVFP4 GTT, opt-in TREE_GDN / SPEC_LOSSY_TAU)
│   ├── run-qwen4-turbo-192k.sh     # 192K extended profile (40/40 zero-sync, 4096 MiB MoE)
│   └── run-qwen4-turbo-256k.sh     # 256K max-context profile (3840 MiB MoE, KV_GTT=8)
├── profiles/
│   └── warm-profile-v11-ora.bin    # 420K-step Ora-2.6bpw MoE routing warm profile (42 KiB; instant 96.4% VRAM hit rate)
├── configs/
│   ├── cachyos/
│   │   ├── tiel-agentic-perf       # CachyOS RX 590 MCLK=2000MHz + CPU governor/EPP=performance script
│   │   └── README.md               # Verified CachyOS / Mesa RADV 26.2.1 / sudoers setup guide
│   └── opencode/
│       ├── opencode.example.json   # Client OpenCode config (128K context, compaction, tool caps, variants, codebase-memory MCP)
│       └── polaris-quasar-efficiency.md # Context-efficiency protocol for local RX 590 prefill budgets
├── tools/
│   ├── gguf-surgical-quant.cpp     # Streaming C++/OpenMP GGUF tensor requantizer & donor transplanter (SHA-256 verify)
│   ├── build-surgical-quant.sh     # Standalone build script for gguf-surgical-quant
│   ├── build-dflash2-mxfp4.py      # Pure-stdlib HF DFlash2 BF16 -> 211 MiB MXFP4 GGUF converter (OceanZ / Dari-AI / etc.)
│   ├── fetch-swift-donor.py        # Pure-stdlib HTTP Range selective fetcher for the 100 Swift attention tensors
│   └── build-swift-ora.sh          # One-command Swift-Ora 2.6bpw surgical build & 911-tensor SHA-256 verifier
├── benchmarks/
│   ├── bench-32k-suite.py          # v3 benchmark suite
│   ├── bench-v4.py                 # Automated throughput, 0.5s peak VRAM/GTT, I/O, PT-BR/agentic & SHA256 suite
│   └── bench-swift-ora.py          # Head-to-head Ora vs Swift-Ora lossless validation & agentic/DFlash2 harness
└── docs/
    ├── OPERATION-SWIFT-ORA.md      # Swift-Ora 2.6bpw forensic audit, surgical build, warm profile & Q8_0 vision report
    ├── QWEN4-TURBO-REPORT.md       # Full Portuguese engineering report (v3–v12, including rejected dead ends)
    └── HANDOFF-V{4..11}.md         # Version-by-version forensic audits & engineering blueprints
```

---

## Credits & References

- **[`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp)** — Upstream inference engine & Vulkan backend (`base commit 0a59041a`).
- **[`Ora Computing`](https://huggingface.co/oracomputing/Qwen4-35B-A3B-Ora-GGUF)** — `Qwen4-35B-A3B-Ora-2.6bpw` target quantization.
- **[`OceanZ/Qwen4-35B-A3B-DFlash2`](https://huggingface.co/OceanZ/Qwen4-35B-A3B-DFlash2)** — 524K long-context WiSE-FT DFlash2 drafter (converted to `211 MiB MXFP4` via `gguf-surgical-quant`).
- **[`QUASAR-QAT/Qwen4-35B-A3B-GGUF`](https://huggingface.co/QUASAR-QAT/Qwen4-35B-A3B-GGUF)** — `mmproj-Qwen4-35B-A3B-Q8_0.gguf` multimodal vision encoder (`0 MiB` VRAM on host CPU).
- **[`Betelgeuse-AI/sagittarius-a`](https://huggingface.co/Betelgeuse-AI/sagittarius-a) & [`Betelgeuse`](https://github.com/Betelgeuse-AI/Betelgeuse)** — Baseline `Qwen4-35B-A3B-DFlash2-MXFP4.gguf` drafter & `attn_mix.cur` DFlash2 tap insights.
- **[`simplexai-labs/PolyStrata`](https://github.com/simplexai-labs/PolyStrata)** — `DraftCumTable::Dflash2` priors & `NVFP4` KV cache design references.
- **License:** [MIT](LICENSE)
