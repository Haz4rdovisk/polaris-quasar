# Polaris Quasar V9 — Engineering Handoff & Blueprint

> **Base:** Polaris Quasar V8 (`commit df40b82` on `origin/main`, immutable remote checkpoint `~/qwen4-ember-lab/checkpoint-turbo-v8/`, built on `ggml-org/llama.cpp@0a59041a`).
> **Target Model:** `Ora-2.6bpw` (`/mnt/windows-d/qwen4-ember-models/Ora-2.6bpw/Qwen4-35B-A3B-Ora-2.6bpw-00001-of-00002.gguf`, `9,000 MiB` MoE trunk + `Q4_0` PLE `/mnt/windows-d/qwen4-ember-models/ISTA-IQ3_XXS/ngram/Qwen4-35B-A3B-ngram-Q4_0.gguf`).
> **Hardware:** AMD Radeon RX 590 8 GB (`Polaris10 / gfx803`, Mesa RADV ACO, `VRAM 7.75 GiB`, `GTT 7.78 GiB`, `SCLK 1545 MHz`, `MCLK 2000 MHz` via `sudo -n /usr/local/sbin/tiel-agentic-perf on`) + Intel i7-7700 (4c/8t) + 16 GB DDR4 + CachyOS Linux (`ssh lucas@100.98.105.22`, remote shell `fish` -> pipe bash via `ssh lucas@100.98.105.22 "tr -d '\r' | bash -s"`).
> **Architectural Inspiration:** Dissection of [`dialectmaterial/extensa`](https://github.com/dialectmaterial/extensa) (C++20/CUDA Qwen4-35B-A3B 8 GB engine — algorithmic wins ported to Vulkan/Polaris10 without Tensor Cores or `dp4a`).

---

## 1. Strict Invariants (NEVER Violate)

1. **Production Tiel & Original ISTA Models Untouched:** Never modify `~/bin/tiel-agentic`, `~/llama.cpp`, `~/models/Tiel`, or `/mnt/windows-d/qwen4-ember-models/ISTA-IQ3_XXS/`. Also preserve `~/qwen4-ember-lab/checkpoint-turbo-v7/`, `checkpoint-turbo-v8/`, `server-v7-128k.log`, and `server-v8-128k.log`.
2. **Zero VRAM/GTT Spill Across Full Context Depth (`0..128K` / `192K` / `256K`):** Every profile must stay strictly below `7.75 GiB` VRAM and `7.78 GiB` GTT **even at 100% filled context** (verified with continuous 0.5s `mem_info_vram_used` + `mem_info_gtt_used` polling on `long80k`), with zero silent RADV dense-weight eviction.
3. **Quality Gate (`0.0000%` Δ PPL):**
   - **Gate 1:** `Ora-2.6bpw` KV `Q4_0/Q4_0` (`-c 512 --chunks 8 -b 512 -ub 512`, `mul_mm_id` path): **`4.8716`**
   - **Gate 2:** `Ora-2.6bpw` KV `Q8_0/Q4_0` (`-c 512 --chunks 8 -b 512 -ub 512`): **`4.8816`**
   - **Gate 3:** Long-Context PPL (`-c 8192 --chunks 2 -b 1024 -ub 1024`): **`<= 3.7574`** (V8 achieved **`3.7535`**)
   - *(Note from V8 discovery: `EXPDEC` accumulates in FP32 and is actually slightly more accurate than `mul_mm_id` FP16 on F16 KV (`4.5736` vs `4.5764`), so test `EXPDEC` accuracy with F16 KV and run Gates 1–2 with `EXPDEC_MAX_N=0` or `256` to match the `4.8716 / 4.8816` baseline.)*
4. **Predict -> Confirm -> Kill Discipline:** Gate every V9 lever behind an `EMBER_*` env flag, declare predicted gain & kill line up front, validate via paired A/B + PPL + grammar regression test (`json_schema` + `tool_calls` XML + `top_k=1` stress), and revert immediately if it misses its kill line or degrades quality/determinism.
5. **Remote Disk Headroom:** Root Btrfs (`sdb3`) has only `~3.4 GiB` free — never clone large repos or dump big temp files on `~` (use local scratch or `/tmp` and clean up after tests).

---

## 2. V8 Validated Baseline & Key Insights from `extensa`

### V8 Validated Benchmarks (`Ora-2.6bpw`, with `--backend-sampling --presence-penalty 0.35 --repeat-last-n 256` on GPU)

| Profile | Zero-Sync | KV (Placement) | `1836t` PP / TG | Long Context (PP / TG) | Peak VRAM / GTT |
|---|---:|---|---:|---|---:|
| **32K** (`c=4416, gtt=5000`) | **40/40** | VRAM | `315.43 / 77.17 t/s` | `6.2K`: `290.69 / 37.32 t/s` | `7.36 / 4.99 GiB` |
| **64K** (`c=3840, gtt=5400`) | **40/40** | VRAM | `315.19 / 70.53 t/s` | `27K`: `279.62 / 37.84 t/s` | `7.16 / 5.59 GiB` |
| **128K Hero** (`c=4096, gtt=5200`) | **40/40** | `KV_GTT=-1` | **`316.67 / 73.61 t/s`** | `27K`: **`272.94 / 41.35 t/s`**<br>`81K`: **`252.96 / 47.41 t/s`** | **`7.482 / 6.178 GiB`** *(0.5s poll)* |
| **192K** (`c=3584, gtt=5500`) | **40/40 + GPU MTP** | `KV_GTT=-1` | `314.07 / 67.13 t/s` | `6.2K`: `288.92 / 33.61 t/s` | `7.02 / 7.13 GiB` |
| **256K** (`c=3328, gtt=4200`) | **29/40** | `KV_GTT=8` | `289.13 / 53.64 t/s` | `6.2K`: `261.45 / 29.49 t/s` | `6.96 / 6.36 GiB` |

**Hardware-Normalized Comparison:** On a faster **GTX 1080 8 GB (`320 GB/s`, `dp4a`) + i7-6700K + 32 GB DDR4**, `extensa` (`DFlash2`) hits `74.95 t/s` short and `45.67 t/s` @ `16K`. Quasar V8 on **RX 590 (`256 GB/s`, no `dp4a`, 16 GB RAM)** already beats it (`77.17 t/s` @ `32K`, `73.61 t/s` @ `128K`, `47.41 t/s` @ `81K`). Porting `extensa`'s pure algorithmic breakthroughs to Vulkan/Polaris10 is the path to **`85–110+ t/s`** on RX 590!

### Verified Dead Ends (DO NOT Re-Attempt)
- **Predictive H2D expert prefetch during decode:** `-25%` to `-45%` regression (DDR4/DDR5 contention, confirmed by both Quasar V4 and `extensa/docs/DEAD_ENDS.md`).
- **Monolithic 1-pass GDN Chunkwise WY kernel:** `0.73×–0.87×` regression (VGPR/LDS explosion — always keep 2-pass).
- **Parallel CPU MoE miss arm on i7-7700:** Our zero-sync GPU-direct GTT (`10.40 GB/s`) beats 4-core DDR4 CPU-miss (`cpu_bubble`) at long context without sync overhead.
- **`split_k` on `q8_0 hc_down` (`EMBER_VK_GCN_SPLITK_OPT`):** Violates PPL gate (`4.8716 -> 4.8985`) — permanently rejected in V5, V6, and V8.

---

## 3. Polaris Quasar V9 Sprint Plan (Priority Order)

### Sprint 1 (HERO — `0 MiB` VRAM, `0.00 ms` Draft): `O(1)` Online Suffix Automaton (SAM) Hybrid Speculation (`EMBER_SAM_DRAFT=1`)
- **Inspiration:** `extensa/src/models/qwen4_moe/engine_decode.cpp:1722–1768` & `1861–1875`.
- **Files:** `common/speculative.cpp`, `common/speculative.h`, `tools/server/server-context.cpp`.
- **Design:**
  - Maintain a lightweight per-slot `O(1)` Online Suffix Automaton (or rolling suffix index over up to `128K` context tokens, `~8–16 MiB` host RAM, `0 MiB` VRAM) updated incrementally on prompt ingest & accepted tokens.
  - Before invoking the `blk.40` MTP drafter (`~12–15 ms` for 6 sequential forward passes!), query the longest suffix match ending at the last accepted token:
    - If `match_len >= 8` (strong verbatim match — file edits, diffs, repeated identifiers, boilerplate, JSON/XML): draft up to **`7–11` tokens in `0.00 ms`**, **completely skipping `blk.40` MTP**! *(Snap verify window to `N <= 8` (`7` drafts) by default so `BK=256` 4W dense kernels stay on the fast `N <= 8` tile stair — A/B test `V=8` vs `V=12/16`!)*
    - If `6 <= match_len < 8`: draft up to `5–7` tokens in `0.00 ms` (skipping `blk.40`).
    - Otherwise fall back to Adaptive MTP seamlessly.
  - **Optional Sprint 1B:** When `temperature == 0` or greedy/grammar-constrained JSON/tool output is active and grammar has deterministic forced tokens, append forced tokens at `0.00 ms` draft cost.
- **Predicted Gain:** **`+25%` to `+100%`** on code-edit / diff / JSON / tool-heavy OpenCode turns (`0.0000%` Δ PPL — lossless verification!).
- **Kill Line:** `< +10%` on `code-edit` benchmark, or any regression on `mix` / `long4k`, or any determinism/sampling bug.

### Sprint 2 (Cold-Start & Hit-Rate Hero): Persistent Warm Expert Profile + Prompt-Seeded Warm-Start (`EMBER_MOE_WARM_PROFILE`, `EMBER_MOE_PROMPT_SEED=1`)
- **Inspiration:** `extensa/src/models/qwen4_moe/engine_cache.cpp:272–376` (`load_warm_profile` + prompt-seeded warm-start).
- **Files:** `src/llama-moe-cache.cpp`, `src/llama-moe-cache.h`, `src/llama-context.cpp`, `launchers/run-qwen4-turbo-*.sh`.
- **Problem in V8:** Look at V8 logs: `mix-warm` = `33.64 t/s` -> `mix-meas1` = `58.31 t/s` -> `mix-meas2` = `73.61 t/s`! Every fresh server start or topic switch burns ~150–200 decode tokens warming VRAM from ~65% to ~88% hit rate.
- **Design:**
  - **2A — Persistent Warm Expert Profile (`EMBER_MOE_WARM_PROFILE=<path>`):** Periodically save (on graceful exit / every N steps) and load on startup a tiny `40 × 256` float CRF frequency profile (`40 KiB` file!). On startup, place the historically hottest `n_hot` experts per layer directly into VRAM (and seed CRF priors capped so new domain experts can still promote cleanly in 1–2 turns).
  - **2B — Prompt-Seeded Warm-Start (`EMBER_MOE_PROMPT_SEED=1`):** Remember V4 rejected naive `PREFILL_WARM=1` over the *entire* prompt (which polluted decode cache with early prompt tokens). Instead, track expert hits **only on the last `128–256` tokens of prefill** (closest to generation!) and run one bounded batch swap (`max_swaps_layer` capped, off the decode path) before token 0, with reuse-gated admission (`hits >= 2`).
- **Predicted Gain:** `mix-warm` (`33.6 -> 55–65+ t/s`), `mix-meas1` (`58.3 -> 70–74 t/s`), and **`+5%` to `+12%`** on `long4k` / `full27k` / `long80k` cold-start decode.
- **Kill Line:** Drops steady-state `mix-meas2` hit rate (`87.5–89.7%`) by `> 0.5%` or fails to improve cold-start `mix-meas1` / `long4k` by `> 5%`.

### Sprint 3 (Decode Bandwidth Floor): Profiling Audit + Screened / Fused `lm_head` (`Q5_K BK=256`) (`EMBER_VK_LMHEAD_FUSED=1` / `EMBER_VK_LMHEAD_SCREEN=1`)
- **Inspiration:** `extensa/src/ops/gemv_q6.cu:1496+` (bit-exact `hi4 + scales` screening + fused `argmax/top-k`).
- **Files:** `ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_q5_k_bk256_bm32.comp`, `ggml/src/ggml-vulkan/ggml-vulkan.cpp`.
- **Step 0 (Mandatory Profile First!):** Run `GGML_VK_PERF_LOGGER=1` on V8 `128K` decode (`mix` + `long4k`, `n=6..7`) to get the **exact 2026 V8 per-op GPU ms breakdown** (`MUL_MAT output.weight`, `MUL_MAT_ID`, `FLASH_ATTN_EXT`, `LIGHTNING_INDEXER`, `ARGSORT/TOP_K`, `HC/GDN` micro-ops, `blk.40` MTP)!
- **Design (if `output.weight` + sampler logits write/read > 10% of decode step):**
  - **3A — Fused `lm_head` Top-K / Argmax (or Reduced Logits Traffic):** Avoid writing & re-reading `6 × 248,320 × 4 B = 6 MiB` of full FP32 logits per verify step when `--backend-sampling` is active (keep top-K per workgroup in LDS -> tiny `~128 KB` survivor buffer!).
  - **3B — Bit-Exact `Q5_K` Screened `lm_head`:** First pass reads `qs` (4-bit low) + `scales` (skipping `qh` high-bit plane, `-18%` bytes) — or packs a compact 4-bit/2-bit screening index — proving an exact error bound `[c - m, c + m]` and rescoring only survivors with exact `Q5_K` (`100%` bit-exact!).
- **Predicted Gain:** **`+3%` to `+8%`** overall decode (`0.0000%` Δ PPL, 100% bit-exact!).
- **Kill Line:** `< +2%` end-to-end decode gain or any top-K/argmax mismatch vs full `Q5_K`.

### Sprint 4 (Micro-Op Launch Floor + Closed-Form Cost Model): Qwen4 Micro-Kernel Fusion (`HC` / `QSA Prep`) + Online Spec Cost Model
- **4A — Closed-Form Adaptive MTP Cost Model (`EMBER_MTP_COST_MODEL=1`, `common/speculative.cpp`):**
  - Inspiration: `extensa` Phase 10A (`engine_decode.cpp:1850`).
  - Track live per-position conditional acceptance EMAs `sigma[0..5]` + live measured draft step time `D` and verify step times `V(v+1)`, picking `v* = argmax_v E[a(v) + 1] / (D(v) + V(v+1))` capped at `n_max=6` (or `7`).
  - Target: **`+3%` to `+7%`** on mixed-entropy / `T=0.7–1.0` chat (`0.0000%` Δ PPL).
- **4B — Qwen4 Micro-Op Fusion (`ggml-vulkan.cpp` + new GLSL shaders, guided by Sprint 3's `PERF_LOGGER` breakdown):**
  - Attack the top 2 micro-dispatch hotspots revealed by `GGML_VK_PERF_LOGGER=1` (candidates from `extensa`: fused 4-stream `HC RMSNorm + gr_pre_gated_mix`, fused `QSA Q/K RMSNorm + partial RoPE`, and/or `GDN` FP16 persistent state with FP32 compute — halving GDN state RAM/bandwidth and doubling `--cache-ram` capacity!).
  - Target: **`+5%` to `+12%`** decode speedup on RX 590 (`0.0000%` Δ PPL).

### Sprint 5 (Optional Bonus / Feasibility): Persistent Disk Prefix Cache & `DFlash2` Study
- **5A — Persistent Disk Prefix Cache:** Evaluate wiring `llama-server`'s slot save/restore or lightweight disk persistence for `>= 8K` prefix checkpoints so `27K–81K` OpenCode prefixes survive server restarts (`< 250 ms` restore instead of `100–320s` cold prefill!).
- **5B — `DFlash2` Feasibility Spike:** Measure VRAM footprint and GGUF conversion path of `RadixArk/Qwen4-35B-A3B-Dflash2` (5-layer parallel drafter generating 7 tokens in 1 forward pass vs 6 sequential passes of `blk.40` MTP). Only implement if it fits cleanly within `128K` VRAM budget without spilling (`< 7.50 GiB` @ `81K`).

### Sprint 6: Full V9 Validation Matrix, Immutable Checkpoint, Repo Sync & Live `:8080` Launch
- Add a **`code-edit` (`sam`)** trial to `~/qwen4-ember-lab/bench-v4.py` to quantify real-world OpenCode edit speedups alongside `mix`, `long4k`, `full27k`, and `long80k`.
- Pass all 3 PPL gates (`4.8716`, `4.8816`, `<= 3.7574` @ `-c 8192`) + 3/3 Grammar & Tool-Calling regression tests (`json_schema` `top_k=5`, `tool_calls` XML + `<think>`, `top_k=1` contradictory stress).
- Run full 5-profile V9 benchmark matrix (`32K`, `64K + 27K`, `128K + 27K + 81K` w/ 0.5s continuous VRAM/GTT monitor, `192K`, `256K`).
- Create immutable `~/qwen4-ember-lab/checkpoint-turbo-v9/` (`SHA256SUMS` + `git apply --check` against `0a59041a`), sync `C:\Users\Pc_Lu\.Dev-projects\Qwen4-35b-a3b`, update `README.md` & `docs/QWEN4-TURBO-REPORT.md`, commit & push to `origin/main`, and launch `128K V9` live on `:8080`.

---

## 4. Quick Environment Reference
- **Remote repo:** `~/qwen4-ember-lab/llama.cpp` (build: `cmake --build build --target llama-server llama-perplexity -j 8`).
- **Benchmark harness:** `~/qwen4-ember-lab/bench-v4.py` (supports `mix`, `long4k`, `full27k`, `long80k`, `gtt_gib`, `--extra="..."`, `--env K=V`).
- **PPL corpus:** `~/qwen4-ember-lab/ember/benchmarks/corpus/ppl_qwen4.txt`.
- **Mount note (if remote rebooted):** `sudo mount -t ntfs3 -o uid=1000,gid=1000 /dev/sdb1 /mnt/windows-d` (verify `mountpoint -q /mnt/windows-d` first).
- **Local git repo:** `C:\Users\Pc_Lu\.Dev-projects\Qwen4-35b-a3b` (`origin/main` at `df40b82`).
- **Reference `extensa` repo:** `https://github.com/dialectmaterial/extensa` (clone locally in scratch if needed, NOT on remote `sdb3`).
- **PowerShell 5.1 note:** Never use `&&`/`||` or bash heredocs; pipe remote bash via `@' ... '@ | ssh lucas@100.98.105.22 "tr -d '\r' | bash -s"`.
