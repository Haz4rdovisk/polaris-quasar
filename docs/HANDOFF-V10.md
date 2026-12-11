# Polaris Quasar V10 — Engineering Handoff & Blueprint

> **Base:** Polaris Quasar V9 (`commit d6216b1` on `origin/main`, immutable remote checkpoint `~/qwen4-ember-lab/checkpoint-turbo-v9/`, built on `ggml-org/llama.cpp@0a59041a`).
> **Target Model:** `Ora-2.6bpw` (`/mnt/windows-d/qwen4-ember-models/Ora-2.6bpw/Qwen4-35B-A3B-Ora-2.6bpw-00001-of-00002.gguf`, `9,000 MiB` MoE trunk + `Q4_0` PLE `/mnt/windows-d/qwen4-ember-models/ISTA-IQ3_XXS/ngram/Qwen4-35B-A3B-ngram-Q4_0.gguf`).
> **Hardware:** AMD Radeon RX 590 8 GB (`Polaris10 / gfx803`, Mesa RADV ACO, `VRAM 7.75 GiB`, `GTT 7.78 GiB`, `SCLK 1545 MHz`, `MCLK 2000 MHz` via `sudo -n /usr/local/sbin/tiel-agentic-perf on`, measured PCIe GTT direct read `10.40 GB/s`) + Intel i7-7700 (4c/8t) + 16 GB DDR4 + CachyOS Linux (`ssh lucas@100.98.105.22`, remote shell `fish` -> pipe bash via `ssh lucas@100.98.105.22 "tr -d '\r' | bash -s"`).
> **Evidence Base:**
> 1. Full 5-profile V9 matrix (`100.48 t/s` @ `32K`, `96.00 t/s` @ `128K`, `59.33 t/s` @ `81K`).
> 2. **1.6-hour live production OpenCode session autopsy** (`~/qwen4-ember-lab/server-v9-128k.log`: **162 turns**, `386,903` PP tokens, `156,792` TG tokens, peak **`118,008` tokens**, `0` crashes, `0` truncations, `0` grammar errors).
> 3. Dissection of [`sybil-solutions/inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill) (physical ceiling modeling, frequency-pruned draft LM head, RADV ACO ISA audit, interleaved A-B-A controls, and 85%-depth needle-in-a-haystack qualification).

---

## 1. Strict Invariants (NEVER Violate)

1. **Production Tiel & Previous Checkpoints Untouched:** Never modify `~/bin/tiel-agentic`, `~/llama.cpp`, `~/models/Tiel`, `/mnt/windows-d/qwen4-ember-models/ISTA-IQ3_XXS/`, `checkpoint-turbo-v7/`, `checkpoint-turbo-v8/`, `checkpoint-turbo-v9/`, `server-v7-128k.log`, `server-v8-128k.log`, or `server-v9-128k.log`.
2. **Zero VRAM/GTT Spill Across Full Context Depth (`0..128K` / `192K` / `256K`):** Live 118K OpenCode production reached **`7.596 / 7.750 GiB` VRAM** (`+158 MiB` remaining headroom!) and **`6.485 / 7.780 GiB` GTT**. V10 must add **`0 MiB`** VRAM overhead (or *reclaim* `>= 100 MiB`!). Never force-kill (`SIGKILL`) mid-prefill — drain/terminate cleanly to prevent `amdgpu`/RADV page faults.
3. **Quality & Integrity Gates (`0.0000%` Δ PPL + Needle Retrieval):**
   - **Gate 1:** `Ora-2.6bpw` KV `Q4_0/Q4_0` (`-c 512 --chunks 8 -b 512 -ub 512`, `EXPDEC_MAX_N=256`): **`4.8716`**
   - **Gate 2:** `Ora-2.6bpw` KV `Q8_0/Q4_0` (`-c 512 --chunks 8 -b 512 -ub 512`, `EXPDEC_MAX_N=256`): **`4.8816`**
   - **Gate 3:** Long-Context PPL (`-c 8192 --chunks 2 -b 1024 -ub 1024`): **`<= 3.7574`** (V9 achieved **`3.7535`** @ `32.86 s/pass`)
   - **Gate 4 (NEW in V10 — Needle-in-a-Haystack Retrieval):** Exact retrieval of 3 random alphanumeric codes embedded at ~15%, ~50%, and ~85% depth in both `64K` and `110K` documents (proves end-to-end QSA + GTT KV + GDN + SAM integrity under near-full context!).
   - **Gate 5 (Grammar & Tool-Calling):** 3/3 pass (`json_schema` `top_k=5`, XML `tool_calls` + `<think>`, `top_k=1` contradictory stress).
4. **Scientific Discipline (Interleaved A-B-A Controls):**
   - Gate every V10 lever behind an `EMBER_*` env flag.
   - Use **interleaved A-B-A controls** (`control -> candidate -> control`) for any gain `< 5%` to rule out thermal/clock drift (`±2–5%`).
   - Accept only if candidate beats both neighboring controls on target metric, passes all quality/SHA gates, and meets its declared kill line.
5. **Remote Disk Headroom:** Root Btrfs (`sdb3`) has `~3.4 GiB` free — never dump large repos or temp artifacts on `~`; use `/tmp` and clean up immediately.

---

## 2. V9 Production Autopsy & Hybrid Physical Ceiling Model

### 2.1 Live 1.6-Hour OpenCode Session Autopsy (`server-v9-128k.log`, 128K Hero)

| Metric | Measured Production Result |
|---|---:|
| Completed agentic turns | **`162` turns** (`0` crashes, `0` truncations, `0` grammar errors) |
| Total Prefill / Generation | `386,903` PP (`235.45 t/s` wt) / `156,792` TG (`37.35 t/s` wt) |
| Context Depth Scaling (flat `0..118K`!) | `0–32K`: `38.84` \| `32–64K`: `37.45` \| `64–96K`: `37.66` \| **`96–128K`: `39.38 t/s`** (peak `118,008t`) |
| Turn TG Range | Median **`37.87 t/s`** \| Fastest **`63.18 t/s`** (`acc=0.85–1.00`) \| Slowest **`12.67 t/s`** (`acc=0.02`) |
| Prompt Cache Reuse (`--cache-ram 4096`) | **`median f_keep = 1.000`** (`162` events, `3` natural evictions) |
| Graph Reuse vs Reallocs | `21,085` reused / **`2,657` `realloc_same`** (`11.19%` realloc rate!) / `0` `realloc_changed` |
| Steady VRAM / GTT after 118K | **`7.596 / 7.750 GiB`** VRAM (`+158 MiB` free) \| **`6.485 / 7.780 GiB`** GTT |

**Where real-world TG time actually went (`4,198.2 s` total):**
- **`acc < 45%`:** `17` turns, `509.3 s` (**`12.1%`** of TG time, `28.50 t/s` wt, `ml = 2.40`) — includes **2 catastrophic `acc = 0.02` blackouts** (`task 9975`: `12.67 t/s`, `task 20743`: `13.39 t/s`)!
- **`acc 45–60%`:** `74` turns, `2,366.6 s` (**`56.4%`** of TG time!! `34.89 t/s` wt, `ml = 3.17`) — `<think>` reasoning & novel code generation!
- **`acc 60–80%`:** `57` turns, `1,148.4 s` (`27.4%`, `43.92 t/s` wt, `ml = 4.80`) — code edits + structured tool calls.
- **`acc 80–100%`:** `14` turns, `173.9 s` (`4.1%`, `53.25 t/s` wt, `ml = 5.81`) — verbatim SAM edits (`63.04 t/s` @ `98K`!).
- **Key Takeaway:** **`68.5%` of all real-world decode wall-clock time is spent at `acc < 60%`!** V9 crushed verbatim/SAM (`100.48 t/s` @ `32K`, `96.00 t/s` @ `128K`). **V10's primary mission is crushing the `34–38 t/s` real-world `<think>` & mixed-entropy floor toward `46–55+ t/s` median while pushing peak `32K/128K` past `105–110+ t/s`!**

**Where real-world PP time actually went (`1,643.2 s` total):**
- `PP > 2,048t` (`37` turns): **`1,404.0 s` (`85.4%` of all PP time!)** at `233.7 t/s` median (file reads & compactions).
- `PP 513–2,048t` (`33` turns): `162.0 s` (`9.9%`) at `216.7 t/s`.
- `PP 1–128t` (`72` tool-return turns): `44.0 s`, **`539–664 ms` median latency** (`48–73 t/s`).

### 2.2 Hybrid VRAM + PCIe GTT Physical Ceiling Model (RX 590 + `Ora-2.6bpw`)

Using measured RX 590 effective VRAM BW (`~200 GB/s`), PCIe GTT direct-read BW (`10.40 GB/s`), and real `Ora-2.6bpw` tensor bytes for verify batch `W = k + 1`:
- **MoE Expert Union (`9.00 GB` total, `top-8/256`):**
  - At `W = 7` (`k = 6` drafts): union $= 1 - (1 - 8/256)^7 = 19.93\% \Rightarrow 1.794\text{ GB}$ active experts.
  - At `89.7%` VRAM hit rate:
    - VRAM portion (`1.609 GB / 200 GB/s`): **`8.05 ms`**
    - GTT PCIe portion (`0.185 GB / 10.4 GB/s`): **`17.79 ms`** (**`66.5%` of all MoE time is pure PCIe miss transfer!!**)
    - Total MoE physical floor = **`25.84 ms`** vs V9 measured **`26.76 ms`** (**`96.6%` of physical BW ceiling!**).
  - **Every `+1.0%` VRAM hit rate = `-1.73 ms/round` saved!**
- **Dense + `lm_head` + Micro-ops (`W = 7`):**
  - Dense weights (`~1.05 GB`): BW floor `5.25 ms` vs V9 measured **`~20.5 ms`** (huge compute/dispatch gap!).
  - `lm_head` `Q5_K` (`0.350 GB`): BW floor `1.75 ms` vs V9 Rocket **`3.25 ms`** (`2,192 GFLOP/s`).
  - Micro-ops (after V9 `MULTI_ADD + HC_POST_GATE3`): **`~8.7 ms`** (`CPY 1.50 ms`, `MUL 0.85 ms`, `SCALE 0.81 ms`, `GET_ROWS 0.75 ms`, `RMS_NORM_MUL 0.75 ms`).
- **MTP Draft (`blk.40`, when SAM misses — 68.5% of OpenCode TG time!):**
  - `1.36 ms/step` × `4..6` steps + `1.97 ms` catch-up = **`7.4–10.1 ms/round`**, of which **`40.5%` (`0.55 ms/step`) is `draft lm_head` (`q5_K m=65536`)**!
- **Step 0 Action:** Measure exact RX 590 D2D copy GB/s and FP32 GEMM TFLOP/s once, record `THEORY.md`, and track every V10 sprint as `% of practical ceiling`.

### 2.3 Verified Dead Ends (DO NOT Re-Attempt)
- Predictive H2D expert prefetch during decode (`-25%` to `-45%` DDR4 contention).
- Monolithic 1-pass GDN Chunkwise WY kernel (`0.73×–0.87×` VGPR/LDS explosion).
- Parallel CPU MoE miss arm on i7-7700 (loses to GPU-direct `10.40 GB/s` GTT).
- `split_k` on `q8_0 hc_down` (`EMBER_VK_GCN_SPLITK_OPT`: breaks PPL gate `4.8716 -> 4.8985`).
- `EMBER_VK_BK256_Q8_MIN_M=256` on `q8_0 hc_down` (`BM=32` launches only 9 WGs -> `32 -> 85 us` regression).
- `DFlash2` in `128K` profile (`500–800 MiB` exceeds the `158 MiB` VRAM headroom at `118K`).

---

## 3. Polaris Quasar V10 Sprint Plan (Priority Order — Real-World OpenCode Impact First!)

### Sprint 1 (HERO — Targets `68.5%` of OpenCode TG Time + Cures `12.67 t/s` Blackouts): Frequency-Remapped Compact Draft LM Head + Cost-Model `v*=0` Escape Valve (`EMBER_MTP_DRAFT_VOCAB_MAP`, `EMBER_MTP_COST_MODEL=2`)
- **Inspiration:** `sybil-solutions/levers.md:26–28` (`+14–27%` c1 via pruned draft LM head) + V9 production autopsy (`acc=0.02` blackouts on high-ID tokens & `40.5%` of MTP spent on `q5_K m=65536`).
- **Files:** `src/llama-context.cpp`, `src/models/qwen4exp.cpp`, `common/speculative.cpp`, `ggml/src/ggml-vulkan/ggml-vulkan.cpp` (or lightweight row-indexed gather / compact `Q5_K` draft head slice).
- **Design:**
  - **1A — Frequency-Pruned / Remapped Draft Vocab (`16K–24K` tokens):**
    - First A/B raw `EMBER_MTP_DRAFT_VOCAB=32768` vs `24576` vs `65536` (0 code changes, instant data!).
    - Then build a tiny `~24K` frequency-ranked token ID table (`top_24k_vocab.bin`, `96 KiB`, covering `> 98.5%` of English + Portuguese + JS/TS/Python/C++ + JSON/XML + `<think>`/`<tool_call>` tokens regardless of raw token ID!).
    - Either: (i) gather only those `24K` `Q5_K` rows once at MTP context init into a **`33.8 MiB` compact `output.weight` view in GTT/VRAM**? Wait — **ZERO VRAM invariant!** Even better: pass a `24K` `int32_t` row-index list (`96 KiB` VRAM!) to `mul_mat_vec_q5_k` (`indexed_rows` mode for `blk.40` `n=1`!), reading `output.weight` in place (`0 MiB` extra weight VRAM!!) and mapping argmax/top-K back to real token IDs in `O(1)`!
    - **Predicted Gain:** Cuts `blk.40` `lm_head` from `0.55 ms -> ~0.21 ms` (`-2.0 ms/round`!) AND fixes high-ID Portuguese/code token blind spots that caused `acc=0.02` (`12.67 t/s`) blackouts! **`0.0000%` Δ PPL** (target still verifies on full `248,320` vocab!).
  - **1B — Cost-Model `v* = 0 / 1` Escape Valve + Accurate Expert-Union Cost:**
    - Update `EMBER_MTP_COST_MODEL` to model exact MoE expert-union PCIe miss scaling $U(W) = 1 - (1 - 8/256)^W$ (instead of linear `3.8 ms`), and allow `v* = 0` (bypass `blk.40` completely!) or `v* = 1` whenever `sigma[0] < 0.18` (with periodic 1-draft probe every 8 steps to recover cleanly).
    - Also add **Grammar-Forced `0.00 ms` Draft** (from `extensa`) for deterministic JSON/XML `<tool_call>` spans!
- **Predicted Gain:** **`+6%` to `+14%`** on real-world `<think>` / mixed-entropy OpenCode turns (`34.9 -> 38–41+ t/s`), eliminates `12.67 t/s` blackouts (`12.7 -> 20+ t/s`), **`0.0000%` Δ PPL**, **`0 MiB` VRAM**.
- **Kill Line:** `< +3%` on `code-gen` / `long4k` / `T=0.6` chat or any regression on `mix` / `sam-edit`.

### Sprint 2 (CPU Stall Eliminator — `0 MiB` VRAM): Multi-Graph Decode Cache (`EMBER_MULTI_GRAPH_CACHE=1`)
- **Evidence from V9 Production Autopsy:** `2,657` `realloc_same` events (`11.19%` of all `23,742` steps!) because SAM & Cost-Model MTP switch verify batch size `N` across `{1, 2, 3, 4, 5, 6, 7}` while `llama_context` caches only 1 graph!
- **Files:** `src/llama-context.cpp`, `src/llama-context.h`, `ggml/src/ggml-backend.cpp` (or `ggml-vulkan.cpp`).
- **Design:**
  - Keep a small LRU / direct-mapped cache of built `llm_graph_result` objects keyed by `(n_tokens, n_kv_padded, is_mtp)` for `n_tokens = 1..8` (only ~8 tiny CPU `ggml_cgraph` structs, `< 4 MiB` host RAM, **`0 MiB` VRAM** because they all bind into the single pre-reserved `EMBER_DECODE_RESERVE_N=8` compute buffer!).
  - Wait: verify `ggml_backend_sched_alloc_graph` doesn't need reallocation when swapping back to an already-allocated shape of identical `n_tokens` / `n_kv_padded` (or bucket Cost-Model verify batch sizes to `{1, 2, 4, 7}` as a quick A/B baseline first!).
- **Predicted Gain:** Eliminates `95%+` of the `2,657` graph rebuilds (`-1.5` to `-3.5 ms` average CPU overhead on mixed-depth turns -> **`+3%` to `+6%`** on real-world OpenCode sessions!), **`0.0000%` Δ PPL**.
- **Kill Line:** `< +2%` real-world decode gain or any memory leak / graph corruption across 100+ mixed-N steps.

### Sprint 3 (GPU Kernel Floor — `37.3%` MoE + `29%` Dense + `14%` Micro-Ops): RADV ACO ISA Audit + Targeted Shader Wins
- **Inspiration:** `sybil-solutions/levers.md:80` (`2.35×` win from reading real GPU ISA) + V9 `GGML_VK_PERF_LOGGER=1` breakdown.
- **Step 0 (Mandatory Profile First!):**
  1. Run `RADV_DEBUG=shaders` on `mul_mat_vec_id_iq2_s_swiglu.comp`, `mul_mat_vec_id_iq2_xs_swiglu.comp`, `mul_mat_vec_id_iq2_xxs_swiglu.comp` to capture real Polaris10 ACO VGPR count, SGPR count, scratch spills, LDS size, and wave occupancy!
  2. Run `GGML_VK_PERF_LOGGER=1` on:
     - **Decode @ `27K` and `81K`** (check `FLASH_ATTN_EXT` verify scaling & `LIGHTNING_INDEXER`!)
     - **Prefill `1024t` @ `27K`** (stage breakdown: Dense vs `mul_mm_id` vs `FA` vs `LI` vs `GDN`!)
     - **Short tool-return prefill `n=32 @ 75K`** (find where the `539 ms` latency sits!)
- **High-Probability Targets (guided strictly by Step 0 numbers):**
  - **3A — Fix any VGPR spill / low occupancy in `iq2_{s,xs,xxs}_swiglu.comp`** (currently `177–287 GFLOP/s` vs `down`'s `380–586 GFLOP/s`!).
  - **3B — `MUL_MAT + SCALE` or `CPY` reduction in Qwen4 micro-ops (`8.7 ms` remaining):**
    - Investigate why `CPY: 235 × 6.38 us = 1.50 ms` and `SCALE: 181 × 4.49 us = 0.81 ms` (`80 × lo_inject = scale(hc_down, 0.25)` + `80 × silu` = `0.58 ms`) are still unfused!
    - Also investigate the `+55 MiB` VRAM growth from `7.541 GiB` (`81K`) to `7.596 GiB` (`118K`) to keep `>= 200 MiB` free headroom at `100%` full `128K`!
  - **3C — Prefill MoE `mul_mm_id` / `EXPDEC` M-block tuning** (only if Step 0 prefill audit shows `MoE` > 40% of `27K` prefill!).
- **Predicted Gain:** **`+4%` to `+10%`** across ALL turns (including `acc < 60%` `<think>` turns!) and **`+5%` to `+12%`** on `> 2K` prefill (`233 -> 250–265 t/s`!).
- **Kill Line:** `< +2%` per sub-lever (measured via interleaved A-B-A controls) or any PPL delta.

### Sprint 4 (PCIe Bottleneck Attack — `17.79 ms` = `66.5%` of MoE Time!): Smarter MoE VRAM Hit Rate (`89.7% -> 92%+`)
- **Physics from Section 2.2:** At `89.7%` hit rate, `17.79 ms` of every `W=7` round is pure PCIe `10.40 GB/s` GTT miss transfer! Every `+1%` VRAM hit rate buys **`-1.73 ms/round` (`+2.8%` end-to-end decode!)**.
- **Files:** `src/llama-moe-cache.cpp`.
- **Ideas to A/B rigorously:**
  - **4A — Non-uniform per-layer `n_hot` allocation driven by real layer entropy / miss concentration** (using `warm-profile-v9-ora.bin`! Layers with sharper Zipf expert skew need fewer slots to hit 95%, freeing VRAM slots for flat-distribution middle layers that currently bleed GTT misses!).
  - **4B — Frequency-aware CRF tuning (`half_life`, `min_crf_ratio`, `2-hit` admission vs `max_swaps_layer`)** re-swept now that `WARM_PROFILE` is active (V4 tuned `half_life=64` for cold starts — with a loaded warm profile, a longer half-life `96–128` + sharper victim selection may lift steady-state hit rate `+1–2.5%`!).
  - **4C — Re-evaluate `GDN` FP16 persistent state (`src/llama-memory-recurrent.cpp`)** *ONLY IF* it passes Gate 3 (`-c 8192` PPL) + Gate 4 (`110K` Needle Retrieval — remembering `gotchas.md:58`'s warning about FP16 state garbage!): halving 30-layer GDN state (`~360 MiB -> ~180 MiB`?) would directly convert `+180 MiB` VRAM into **`+500` extra hot MoE experts in VRAM (`+2%` permanent hit rate across ALL 128K sessions!!)**!
- **Predicted Gain:** **`+3%` to `+8%`** across all decode workloads (especially `long4k`, `full27k`, `long80k`, and OpenCode `<think>`!).
- **Kill Line:** `< +0.5%` hit rate gain or any PPL/needle degradation (revert FP16 GDN immediately if Gate 3 or Gate 4 shows any degradation!).

### Sprint 5: Full V10 Qualification Matrix, Needle-in-a-Haystack Gate, Immutable Checkpoint & Live `:8080` Launch
- Add **Needle-in-a-Haystack (`64K` & `110K`, 3 depths)** + **mixed-entropy `T=0.6` OpenCode `<think>` panel** to `bench-v4.py`.
- Pass **all 5 Quality & Integrity Gates** (`4.8716`, `4.8816`, `<= 3.7574` @ `-c 8192`, `6/6` Needles at `64K` & `110K`, `3/3` Grammar/Tool-Calling).
- Run full 5-profile V10 benchmark matrix (`32K`, `64K + 27K`, `128K + 27K + 81K` w/ 0.5s continuous VRAM/GTT monitor, `192K`, `256K`) with interleaved A-B-A controls.
- Create immutable `~/qwen4-ember-lab/checkpoint-turbo-v10/` (`SHA256SUMS` + `git apply --check` against `0a59041a`), sync `C:\Users\Pc_Lu\.Dev-projects\Qwen4-35b-a3b`, update `README.md` & `docs/QWEN4-TURBO-REPORT.md`, commit & push to `origin/main`, and launch `128K V10` live on `:8080` (`server-v10-128k.log`).

---

## 4. Quick Environment Reference
- **Remote repo:** `~/qwen4-ember-lab/llama.cpp` (build: `cmake --build build --target llama-server llama-perplexity -j 8`).
- **Live V9 production log (do NOT delete):** `~/qwen4-ember-lab/server-v9-128k.log`.
- **Warm expert profile:** `~/qwen4-ember-lab/warm-profile-v9-ora.bin` (`42 KiB`).
- **Benchmark harness:** `~/qwen4-ember-lab/bench-v4.py` (`mix`, `sam`, `code`, `long4k`, `full27k`, `long80k`).
- **PPL corpus:** `~/qwen4-ember-lab/ember/benchmarks/corpus/ppl_qwen4.txt`.
- **Local git repo:** `C:\Users\Pc_Lu\.Dev-projects\Qwen4-35b-a3b` (`origin/main` at `13bad40`).
- **PowerShell 5.1 note:** Never use `&&`/`||` or bash heredocs; pipe remote bash via `@' ... '@ | ssh lucas@100.98.105.22 "tr -d '\r' | bash -s"`.

---

## 5. Addendum — 4h42m Production Endurance & Client Anti-Reread Baseline (2026-12-11)

Extended live soak on `server-v9-128k.log` (`PID 4299`, zero restarts) after adding the isolated OpenCode anti-reread stack:

| Window | Turns | Context Range | Prefill Total / Share | Avg Prefill / Turn | Decode Effective | `>= 8.1K` Output Hits | Peak VRAM / GTT |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Pre-opt (T1–T162)** | `162` | `16.8K–118.0K` | `386,903` tok / **`28.1%`** | `2,388` tok (`10.14 s`) | `37.3 t/s` | `2` | `7.596 / 6.485 GiB` |
| **Post-opt (T163–T322)** | `160` | `1.6K–106.9K` | `295,763` tok / **`18.7%`** | `1,849` tok (`7.64 s`) | `35.5 t/s` (`36–49.5` @ `30–62K`) | `3` | **`7.596 / 6.485 GiB` (0 leak!)** |
| **Combined 4h42m Soak** | **`322`** | up to `118.0K` | **`682,666` P + `345,771` G (`1.03M` tok)** | — | **0 crashes / 0 OOM** | **`5` (`1.6%`)** | **Flat `7.596 GiB` @ 4h42m** |

### Concrete Additions for V10
1. **Zero-leak stability confirmed:** `VRAM` stayed pinned at `7.596 GiB` (`8,155,893,760 B`) across `4h42m` and `> 1.03M` tokens. The dominant remaining engine bottleneck is unchanged: **`pp2K–pp16K` prefill (`~242 t/s`)** when compaction or hot-reload invalidates KV prefix (e.g., `13,547` tok = `52.4 s`).
2. **Server-side soft `<think>` guardrail (Sprint 5 / QoL candidate):** `5 / 322` turns hit OpenCode's `output: 8192` cap inside `<think>` during multi-file 3D geometry planning, aborting before emitting tool calls. Evaluate `llama-server --reasoning-budget` (or clean soft `</think>` closure around `2000–2500` tokens) in V10 so runaway thinking closes cleanly and still emits the tool call instead of truncating on `length` (verify Gate 5 tool-calling 3/3 PASS).
3. **Isolated OpenCode client baseline (keep untouched for reproducible V10 A/B):** `C:\Users\Pc_Lu\.config\opencode\opencode.json` uses isolated `codebase-memory-mcp v0.13.0` (`codemode: false`, `--ui=false`), `polaris-quasar-efficiency.md`, `tool_output: { max_lines: 250, max_bytes: 12288 }`, and `compaction: { auto: true, keep: { tokens: 12000 }, buffer: 32768 }` — cutting real-world prefill wall-time share by **-33% (`28.1% -> 18.7%`)** and capping peak context below `107K`.
