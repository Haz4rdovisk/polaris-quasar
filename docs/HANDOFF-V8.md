# Polaris Quasar V8 — Engineering Handoff & Blueprint

> **Base:** Polaris Quasar V7 (`commit 6660641` on `origin/main`, immutable remote checkpoint `~/qwen4-ember-lab/checkpoint-turbo-v7/`, built on `ggml-org/llama.cpp@0a59041a`).
> **Target Model:** `Ora-2.6bpw` (`/mnt/windows-d/qwen4-ember-models/Ora-2.6bpw/Qwen4-35B-A3B-Ora-2.6bpw-00001-of-00002.gguf`, `9,000 MiB` MoE trunk + `Q4_0` PLE `/mnt/windows-d/qwen4-ember-models/ISTA-IQ3_XXS/ngram/Qwen4-35B-A3B-ngram-Q4_0.gguf`).
> **Hardware:** AMD Radeon RX 590 8 GB (`Polaris10 / gfx803`, Mesa RADV ACO, `VRAM 7.75 GiB`, `GTT 7.78 GiB`, `SCLK 1545 MHz`, `MCLK 2000 MHz` via `sudo -n /usr/local/sbin/tiel-agentic-perf on`) + Intel i7-7700 (4c/8t) + 16 GB DDR4 + CachyOS Linux (`ssh lucas@100.98.105.22`, remote shell `fish` -> pipe bash via `ssh lucas@100.98.105.22 "tr -d '\r' | bash -s"`).

---

## 1. Strict Invariants (NEVER Violate)

1. **Production Tiel & Original ISTA Models Untouched:** Never modify `~/bin/tiel-agentic`, `~/llama.cpp`, `~/models/Tiel`, or `/mnt/windows-d/qwen4-ember-models/ISTA-IQ3_XXS/`.
2. **Zero VRAM/GTT Spill Across Full Context Depth (`0..128K` / `192K` / `256K`):** Every profile must stay strictly below `7.75 GiB` VRAM and `7.78 GiB` GTT **even at 100% filled context** (not just at `1.8K–27K`!), with zero silent RADV dense-weight eviction.
3. **Quality Gate (`0.0000%` Δ PPL):**
   - `Ora-2.6bpw` KV `Q4_0/Q4_0` (`-c 512 --chunks 8 -b 512 -ub 512`): **`4.8716`**
   - `Ora-2.6bpw` KV `Q8_0/Q4_0`: **`4.8816`**
   - Long-Context PPL (`-c 8192 --chunks 2 -b 1024 -ub 1024`): **`<= 3.7574`** (V7 achieved **`3.7533`**)
4. **Scientific A/B Discipline:** Gate every V8 optimization behind an `EMBER_*` env flag; revert immediately if it doesn't show a clear net win or regresses PPL/determinism.

---

## 2. V7 Baseline & Live 85K-Token OpenCode Audit

### V7 Validated Benchmarks (`Ora-2.6bpw`)
| Profile | Zero-Sync | KV | `1836t` PP / TG | Long PP / TG | Peak VRAM |
|---|---:|---|---:|---:|---:|
| **32K MTP5** | 40/40 | VRAM | `315.23 / 77.76 t/s` | `6.2K`: `266.30 / 35.18` | `7.36 GiB` |
| **64K MTP5** | 40/40 | VRAM | `316.88 / 71.99 t/s` | `27K`: **`263.15`** / `34.33` | `7.32 GiB` |
| **128K MTP5 (Hero)** | **40/40** | `KV_GTT=-1` | `303.55 / 74.32 t/s` | `27K`: **`257.53`** / `34.55` | `7.28–7.39 GiB` |
| **192K MTP5** | **40/40** | `KV_GTT=-1` + GPU MTP | `302.76 / 64.65 t/s` | — | `7.12 GiB` |
| **256K MTP5** | 29/40 | `KV_GTT=8` | `234.01 / 49.61 t/s` | — | `6.84 GiB` |
| **Short Tool-Result (`66..320t`)** | 40/40 | `EXPDEC 9..512` | `1114 / 1410 / 1770 / 2225 ms` | `+10.6%` to `+25.7%` vs V6 | `7.28 GiB` |

### What Actually Happened in the 78-Minute Live OpenCode Session (`~/qwen4-ember-lab/server-v7-128k.log`)
The user ran a real OpenCode coding session up to **`~85,000` tokens** (`129,443` prompt tokens in `586.1s = 87.1%` wall time, `~15,000+` generated tokens, **zero crashes**). Live telemetry exposed **5 exact, high-impact bottlenecks** that were invisible at `27K`:

1. **80K+ VRAM Cliff (`33.2 t/s -> 10.19 t/s` at `task 20584`) — SMOKING GUN #1:**
   - At `25K` ctx: `VRAM = 7.38 GiB`, `GTT = 6.56 GiB` -> **`47.5 t/s`**.
   - At `75K` ctx: `VRAM = 7.60 GiB`, `GTT = 6.56 GiB` -> **`33.2–36.5 t/s`**.
   - At **`~80K+` ctx (`task 20584`)**: `VRAM` hit **`7.70 / 7.75 GiB`**, `GTT` jumped **`+300 MiB` (`6.56 -> 6.86 GiB`)** -> RADV evicted dense weights (`output.weight`) to GTT, crashing decode from **`33.2 -> 10.19 t/s` (`-70%`)**!
   - **Root Cause Found in `src/models/qwen4exp.cpp:967–976`:** `ggml_top_k_mask` materializes a dense `F16` tensor **`sel[n_kv, n_tokens]`** in the compute buffer (`81,920 × 1,024 × 2B = 160 MiB` at `80K`, **`256 MiB` at `128K`**, **`512 MiB` at `256K`**!) — **ONLY** so `flash_attn_sparse_compact.comp` can immediately scan all `81,920` entries and compact them back into `indices[2048, n_tokens]` (`8 MiB`)!
2. **Repeated `<think>` Loops in Long Reasoning (User-Reported):**
   - At `temp=1.0, presence_penalty=0.0`, `Ora-2.6bpw` fell into 3–4 minute `<think>` repetition loops (e.g., trying to re-derive the OSRS XP formula 20 times in a row, and generating `4,665+` tokens stuck in `task 20584`).
   - Verified in `src/llama-sampler.cpp:2837`: `llama_sampler_penalties` (`--presence-penalty`) inherits from **`llama_sampler_backend`** -> runs **100% on GPU inside `--backend-sampling`** with zero CPU fallback!
3. **`--cache-ram 2048` Too Small for `81K` + `52K` Dual Checkpoints (`152.6s` Wasted):**
   - `task 429` (`81,057t`, `150.7s` PP) -> `task 431` (`51,938t`, overwrote slot 0) -> `task 498` (`81,488t`) had to **re-prefill `31,630` tokens (`152.6 seconds` wasted!)** because `52K + 81K` checkpoints (~`2.0+ GiB`) didn't both fit in `--cache-ram 2048` — while the host still had **`5.2–5.8 GiB` of free RAM**!
4. **High-Entropy / Reasoning MTP Waste (`task 120`: `25%` acc -> `18.0 t/s`; `task 19456`: `44%` acc -> `24.4 t/s`):**
   - Fixed `MTP=5` wastes `batch=6` verify cost when acceptance drops below `45%` during open-ended reasoning, while leaving speed on the table (`MTP6–7`) during repetitive code generation (`>85%` acc).
5. **Remaining Prefill Compute (`87.1%` of Wall Time):**
   - After V7 made `FLASH_ATTN_EXT` `O(N·2048)` constant time, remaining prefill cost at `27K–81K` is dominated by:
     - `MUL_MAT` dense (`34.1s` @ 27K — notably `q8_0` `hc_down/hc_up` `7.9s` at ~18% TFLOPS and `iq4_xs m=12288` `8.8s`),
     - `MUL_MAT_ID` unfused gate+up (`31.6s` @ 27K),
     - `LIGHTNING_INDEXER` + `TOP_K` + `TOP_K_MASK` + `sparse_compact` (grows linearly `4.5s @ 27K -> ~15–20s @ 81K`, plus `+15–25 ms/step` in `85K` decode!),
     - Dense `n = 9..32` short tool prefills still falling back to `mul_mm 64×64` instead of `BK=256` 4W LDS-B.

---

## 3. Polaris Quasar V8 Sprint Plan (Priority Order)

### Sprint 1 (HERO): Eliminate `sel[n_kv, n_tokens]` Dense Mask (`-256 MiB` VRAM @ 128K + Zero `TOP_K_MASK` & `sparse_compact` Overhead!)
- **Files:** `src/models/qwen4exp.cpp:955–988`, `ggml/src/ggml-vulkan/ggml-vulkan.cpp`, `ggml/src/ggml-vulkan/vulkan-shaders/flash_attn*.comp`.
- **Goal:** Instead of materializing the `256 MiB` F16 `sel[n_kv, n_tokens]` mask via `ggml_top_k_mask` and then scanning all `n_kv` positions again in `flash_attn_sparse_compact.comp`:
  - Option A (Cleanest — **Direct Sparse Indices**): Build a compact `int32_t` index tensor `sel_idx[n_sel (=2048), n_tokens]` (`8 MiB` at `n=1024`, **`32×` smaller than `256 MiB`!** — note `qwen4exp.cpp:979` already builds `sel_idx` on the non-fused path, just sort/pass it or wire directly into `FLASH_ATTN_EXT` `kv_rows` / `USE_SPARSE` without allocating `sel[n_kv, n_tokens]`!).
  - Check carefully: for `n_kv <= 2048` (`qsa_short_skip`), keep existing fast dense causal mask; for `n_kv > 2048` (`KV >= 4096`), emit `sel_idx[2048, n_tokens]` directly (`8 MiB` fixed size even at `256K`!!).
  - **Expected Impact:**
    - **Saves `~160 MiB` VRAM at `80K`, `~256 MiB` at `128K`, `~384 MiB` at `192K`, `~512 MiB` at `256K`** -> **COMPLETELY CURES the `33 -> 10.19 t/s` VRAM spill cliff at `80K–128K`**, AND allows higher MoE cache at `128K/192K/256K`!
    - Eliminates both `TOP_K_MASK` and `flash_attn_sparse_compact` dispatches (10 layers × every prefill & decode step -> huge win at `80K–128K`!).
    - **Must pass `0.0000%` Δ PPL** on both `-c 512` and `-c 8192` + synthetic **`80K–110K` stress benchmark** confirming `VRAM < 7.55 GiB` and `TG > 35 t/s`!

### Sprint 2: `LIGHTNING_INDEXER` Speedup at `50K–128K` (`lightning_indexer_fp32.comp`)
- **Files:** `ggml/src/ggml-vulkan/vulkan-shaders/lightning_indexer_fp32.comp`, `ggml/src/ggml-vulkan/ggml-vulkan.cpp`.
- **Goal:** Profile `lightning_indexer_fp32.comp` at `KV = 81,920` (both decode `n=6` and prefill `n=1024`) with `GGML_VK_PERF_LOGGER=1` + `GGML_VK_PIPELINE_STATS=lightning_indexer`.
- Attack register pressure / occupancy / K-pool reuse across `n=6` decode queries and `n=1024` prefill tiles (e.g., cooperative LDS staging of `Q` or `K_pool` so `K_pool` is read once across `BT` queries, checking `VGPR` & waves/SIMD on Polaris10).

### Sprint 3: Adaptive MTP Draft Depth (`EMBER_ADAPTIVE_MTP`) + Anti-Loop GPU Presence Penalty
- **Adaptive MTP (`common/speculative.cpp`):**
  - Track per-slot EWMA of draft acceptance rate (`alpha = 0.25`, initialized to `0.75`).
  - Dynamic `n_draft_cur`:
    - `ewma < 0.35` -> `n_draft = 2` (cuts wasted `batch=6` verifies on high-entropy reasoning like `task 120`!)
    - `0.35 <= ewma < 0.55` -> `n_draft = 3`
    - `0.55 <= ewma < 0.85` -> `n_draft = 5` (default)
    - `ewma >= 0.85` -> `n_draft = min(n_max_cap, 7)` (boosts boilerplate/code turns to `78+ t/s`!)
  - Verify `0.0000%` Δ PPL (speculative decoding is mathematically lossless!) and benchmark on BOTH `mix` (`high acc`) and `long4k` / high-entropy prompt (`low acc`).
- **Anti-Loop `<think>` Tuning (`launchers/` + `src/llama-sampler.cpp` check):**
  - Verify via `GGML_VK_PERF_LOGGER=1` / server logs that `--presence-penalty 0.35` (or `0.25–0.5`, `--repeat-last-n 256`) stays **100% on GPU `--backend-sampling`** with zero decode slowdown!
  - Run a live loop-stress test (e.g., asking the model to derive a tricky formula with `--reasoning on --temp 1.0`) comparing `presence-penalty=0.0` vs `0.3` vs `0.5`.

### Sprint 4: `--cache-ram 4096` + Long-Context Prefill & Short-Prefill Wins
- **RAM Cache (`launchers/` + `tools/server/server-context.cpp`):**
  - Bump `--cache-ram` to `4096 MiB` in `128K` (`3072–4096` in `32K/64K`, `2048` in `192K/256K`) and check why `task 429 (81K)` wasn't restored on `task 498` (verify `prompt_cache` checkpointing when a shorter branch like `task 431` evicts slot 0!).
- **Dense `BK=256` 4W LDS-B for `n = 9..32` (`ggml-vulkan.cpp` + `mul_mat_vec_*_bk256.comp`):**
  - Test extending `BK=256` (looping in chunks of `NUM_COLS=8` or `N_TILE=16`) to `n = 9..32` for `IQ4_XS / Q8_0 / Q5_K` to cut short tool-result prefill latency (`15–44t`: `379–550 ms -> ~250–350 ms`).
- **Prefill `MUL_MAT q8_0` (`hc_down/hc_up`, `7.9s` @ 27K):**
  - Check why `MUL_MAT q8_0 m=260 n=1024 k=8192` (`5.47s`) and `m=8192 n=1024 k=256` (`2.42s`) run at low TFLOPS on Polaris10 (e.g., `mul_mm` tile choice / `split_k` for `m=260, k=8192` where `m=260` only launches `5` M-tiles!).

### Sprint 5: 80K–110K Stress Test, Full V8 Validation Matrix, Checkpoint, Repo Sync & Restart `:8080`
- **NEW Mandatory V8 Benchmark:** Add a **`long80k` (`81,920t` context!) stress test** on `128K` verifying `VRAM < 7.55 GiB`, **zero RADV spill**, `PP > 220 t/s`, and `TG > 35–40 t/s`!
- Run full V8 matrix (`32K`, `64K + full27k`, `128K + full27k + long80k`, `192K`, `256K`) + all PPL gates (`0.0000%` Δ PPL) + grammar crash regression test.
- Create immutable `~/qwen4-ember-lab/checkpoint-turbo-v8/`, sync `C:\Users\Pc_Lu\.Dev-projects\Qwen4-35b-a3b`, commit & push, and launch `128K V8` live on `:8080`.

---

## 4. Quick Environment Reference
- **Remote repo:** `~/qwen4-ember-lab/llama.cpp` (build: `cmake --build build --target llama-server llama-perplexity -j 8`).
- **Benchmark harness:** `~/qwen4-ember-lab/bench-v4.py` (supports `--extra="..."`, `--env K=V`).
- **PPL corpus:** `~/qwen4-ember-lab/ember/benchmarks/corpus/ppl_qwen4.txt`.
- **Previous session log (78 min, 85K tokens):** `~/qwen4-ember-lab/server-v7-128k.log` (preserve as reference!).
- **Local git repo:** `C:\Users\Pc_Lu\.Dev-projects\Qwen4-35b-a3b` (`origin/main` at `6660641`).
- **PowerShell 5.1 note:** Never use `&&`/`||` or bash heredocs; pipe remote bash via `@' ... '@ | ssh lucas@100.98.105.22 "tr -d '\r' | bash -s"`.
