# Polaris Quasar V11 — Super Engineering Handoff & Blueprint ("Operation Acceptance")

> **Base:** Polaris Quasar V10 (`commit d52a894` on `origin/main`, immutable remote checkpoint `~/qwen4-ember-lab/checkpoint-turbo-v10/`, built on `ggml-org/llama.cpp@0a59041a`).
> **Target Model:** `Ora-2.6bpw` (`/mnt/windows-d/qwen4-ember-models/Ora-2.6bpw/Qwen4-35B-A3B-Ora-2.6bpw-00001-of-00002.gguf`, `9,000 MiB` MoE trunk + `Q4_0` PLE `/mnt/windows-d/qwen4-ember-models/ISTA-IQ3_XXS/ngram/Qwen4-35B-A3B-ngram-Q4_0.gguf`).
> **Hardware:** AMD Radeon RX 590 8 GB (`Polaris10 / gfx803`, Mesa 26.2.1 RADV ACO — **0 register spills / 0 scratch across all 423 pipelines**, `VRAM 7.75 GiB`, `GTT 7.78 GiB`, `SCLK 1545 MHz`, `MCLK 2000 MHz` via `sudo -n /usr/local/sbin/tiel-agentic-perf on`, measured PCIe 3.0 GTT direct read `10.40 GB/s`) + Intel i7-7700 (4c/8t) + 16 GB DDR4 + CachyOS Linux (`ssh lucas@100.98.105.22`, remote shell `fish` -> pipe bash via `ssh lucas@100.98.105.22 "tr -d '\r' | bash -s"`).
> **Core Thesis of V11:**
> With V10, the RX 590 is at **`~96.6%` of its physical silicon & PCIe 3.0 roofline** (`0` spills, `-408` dispatches, `91%` VRAM hit rate, `IQ2_4W` and `SMART_MM_TILE` both measured `0.0%` neutral). Yet at `~55–62%` real-world acceptance (`mean len ~3.2–3.8`), we extract only **`~55–60%` of the generation throughput that this exact silicon ceiling can already deliver** (`38–42 t/s` vs `75–101 t/s` at `95–100%` acceptance on the exact same GPU verify latency!).
> **V11's single, obsessive mission:** Lift sustained real-world agentic acceptance from **`55–63% -> 75–88%+`** (and mean accepted length from **`3.2–3.8 -> 4.8–6.0+`**) with **`0.000 GiB` extra VRAM** and **`0.0000%` Δ PPL** (100% mathematically lossless defaults) by attacking **every remaining algorithmic leak in speculative verification & multi-source draft diversity**.

---

## 1. Strict Invariants (NEVER Violate)

1. **Production Tiel & All Previous Checkpoints Untouched:** Never modify `~/bin/tiel-agentic`, `~/llama.cpp`, `~/models/Tiel`, `/mnt/windows-d/qwen4-ember-models/ISTA-IQ3_XXS/`, `checkpoint-turbo-v7/`, `checkpoint-turbo-v8/`, `checkpoint-turbo-v9/`, `checkpoint-turbo-v10/`, or `server-v7/v8/v9/v10-128k.log`.
2. **Zero Extra VRAM (`+0.000 GiB` Budget):** V10 peaks at `7.469 GiB` (`81K`) and `7.573 GiB` (`110K` NIH) out of `7.750 GiB` physical VRAM (`+180 MiB` safety margin). **All V11 drafters, indices, and caches MUST live in host RAM (`16 GB DDR4`, `0 MiB` VRAM)** or reuse existing buffers (`<= 256 KiB` index tensors). Never `SIGKILL` a Vulkan process mid-prefill — always stop cleanly with `SIGTERM` + wait.
3. **100% Lossless Defaults & 5 Mandatory Quality/Integrity Gates:**
   - **Gate 1:** `Ora-2.6bpw` KV `Q4_0/Q4_0` (`-c 512 --chunks 8 -b 512 -ub 512`, `EXPDEC_MAX_N=256`): **`4.8716`** (`0.0000%` Δ)
   - **Gate 2:** `Ora-2.6bpw` KV `Q8_0/Q4_0` (`-c 512 --chunks 8 -b 512 -ub 512`, `EXPDEC_MAX_N=256`): **`4.8816`** (`0.0000%` Δ)
   - **Gate 3:** Long-Context PPL (`-c 8192 --chunks 2 -b 1024 -ub 1024`): **`<= 3.7574`** (V10 achieved **`3.7535`**)
   - **Gate 4:** Needle-in-a-Haystack Retrieval @ **`80K` (`~205K` chars / `79.6K` tok)** and **`110K` (`~283K` chars / `109.4K` tok)**, 3 depths (`15% / 50% / 85%`): **`6/6 PASS`** + zero VRAM spill (`<= 7.60 GiB`).
   - **Gate 5:** Grammar & Tool-Calling (`json_schema top_k=5`, XML `tool_calls` + `<think>`, `top_k=1` contradictory stress + `--reasoning-budget 256`): **`3/3 PASS`** (`0` crashes, valid JSON/tools).
   - **Gate 6 (NEW in V11 — Stochastic Distribution Equivalence):** Any probabilistic rejection sampling lever (`Sprint 1`) MUST pass a chi-square / empirical distribution sanity check against `--spec-type none` at `T = 0.6` (`top_p = 0.95`, `--presence-penalty 0.35`) proving **mathematically exact target distribution preservation**!
4. **Scientific Discipline (Interleaved A-B-A Controls):**
   - Gate every V11 lever behind an explicit `EMBER_*` env flag.
   - Always test with **interleaved A-B-A controls** (`control -> candidate -> control`) using the **REAL production OpenCode sampling regime (`T=0.6, top_p=0.95, --presence-penalty 0.35 --repeat-last-n 256 --jinja --backend-sampling`)** in addition to greedy `T=0` SHA256 regression checks!
   - Accept into V11 defaults ONLY levers that beat both neighboring controls on sustained throughput/acceptance, preserve 100% lossless quality, and beat their declared kill line.
5. **Remote Disk Headroom & Client Baseline:**
   - Root Btrfs (`sdb3`) has `~3.4 GiB` free — keep scratch work in `/tmp` and clean up immediately.
   - Keep `C:\Users\Pc_Lu\.config\opencode\opencode.json` untouched for apples-to-apples OpenCode comparison.

---

## 2. Why Acceptance Currently Plateaus at `52–63%` (Forensic Codebase Audit)

A direct source-level audit of `common/speculative.cpp`, `common/sampling.cpp`, `include/llama.h`, and `tools/server/server-context.cpp` (V10 baseline `0a59041a + polaris-quasar.patch`) exposed **FIVE massive, concrete acceptance leaks** that cost `+15%` to `+35%` real-world throughput:

### Leak #1 (HUGE — Hidden in Plain Sight!): Greedy Sample-and-Match Caps Stochastic Acceptance at `p_max`!
- **Where:** `launchers/run-qwen4-turbo-*.sh` omit `--spec-draft-sampling probabilistic`, so `tools/server/server-context.cpp:4952` calls `common_sampler_sample_and_accept_n()` (`common/sampling.cpp:797`) instead of `common_sampler_sample_and_accept_n_rejection()` (`common/sampling.cpp:848`).
- **The Math:** In live OpenCode sessions (`T = 0.6`, `top_p = 0.95`, `--presence-penalty 0.35`), suppose the target distribution at a `<think>` or PT-BR token is `p = [0.55, 0.30, 0.15]`.
  - Under **greedy sample-and-match** (V10 today): even with a **literally perfect drafter (`q == p`)**, the drafter always proposes token 0 and the target independently draws token 0 only `55%` of the time -> **hard ceiling = `55.0%` acceptance!**
  - Under **Leviathan Exact Rejection Sampling (`min(1, p(x)/q(x))` + residual `norm(max(0, p - q))`)**: the exact same drafter hits $\sum_x \min(p(x), q(x)) =$ **`100.0%` acceptance** — and an imperfect 1-layer `blk.40` (`q = [0.50, 0.30, 0.20]`) hits **`95.0%` instead of `55.0%`**, while remaining **100% mathematically lossless**!
- **Already Half-Wired in `llama.cpp`!**
  - `common_sampler_sample_and_accept_n_rejection()` ALREADY exists at `common/sampling.cpp:848`!
  - `common/speculative.cpp:2629` (our V10 patch!) ALREADY remaps `dp.result_q` candidate IDs back through `draft_vocab_map_ptr`!
  - `include/llama.h:1247–1259` ALREADY exposes GPU backend top-K candidate & probability readbacks (`llama_get_sampled_probs_ith`, `llama_get_sampled_candidates_ith`) — only `~320–512 bytes` per verify token over PCIe instead of `1 MiB` full logits!

### Leak #2 (HUGE — Affects BOTH `T = 0` AND `T > 0`!): Penalty- & Truncation-Blind MTP Drafter (`spec_retune` Gap)
- **Where:** `common/speculative.cpp:35–60` (`spec_retune`) and `common/speculative.cpp:2171–2185` (`common_speculative_impl_draft_mtp` init).
- **The Bug:** The target runs with `--presence-penalty 0.35 --repeat-last-n 256` (plus client `top_p = 0.95`, `min_p`, `top_k`). Meanwhile, `blk.40` (`draft-mtp`) initializes its sampler with **ONLY `top_k = 10` (`spec_retune` copies ONLY `dp.temp` and `dp.seed`!)** — **ZERO presence penalty, ZERO repeat window, ZERO `top_p`/`min_p`!**
- **Impact:** On every token that appeared in the last 256 tokens (articles, Portuguese connectors, variable names, TypeScript keywords), the target subtracts `-0.35` from its logit while `blk.40` does NOT. Whenever the margin between rank-1 and rank-2 is `< 0.35`, `blk.40` systematically drafts the repeated token while the target systematically picks the non-repeated token — guaranteed rejection on both `T = 0` and `T > 0`!

### Leak #3 (Stops Probabilistic Drafts Prematurely!): `raw_p < 0.30f` Cutoff in `EMBER_MTP_COST_MODEL=2`
- **Where:** `common/speculative.cpp:2613`: `if (raw_p < 0.30f || ...)`.
- **The Bug:** Under greedy drafting, `raw_p` is `p_max` (usually `0.40–0.95`). Under **probabilistic rejection sampling**, `raw_p` is the probability of the *sampled* token (which can legitimately be `0.18–0.28` when `p ≈ q` has `85%` rejection acceptance!). Cutting off at `raw_p < 0.30f` aborts good probabilistic drafts prematurely (note `common/speculative.cpp:4128` even warns about `p_min` under probabilistic mode!).

### Leak #4 (The Anti-Reread Paradox): `Slot-SAM` Only Sees the Current Prompt — Blind to the Rest of the Repo & Pre-Compaction History
- **Where:** `common/speculative.cpp:3632` (`common_speculative_impl_ember_sam`).
- **The Gap:** Because OpenCode's anti-reread stack minimizes pasting full source files into the prompt (saving `-33%` prefill time!), `Slot-SAM` never sees class definitions, method signatures, shader uniforms, imports, or boilerplate from other files in the repository (*Aetherblade*) — and loses all learned patterns whenever OpenCode compacts context!
- Furthermore, `common_speculative_draft()` is strictly **all-or-nothing** between `impls[0]` (SAM) and `impls[1]` (MTP): if SAM finds a high-confidence 2–3 token match, we either waste half the `W=6..7` verify window OR discard the SAM match and run all 6 sequential `blk.40` passes!

### Leak #5 (Wasted Verify Slots During Tool Calls & JSON): Grammar-Blind Drafting
- **Where:** `common/speculative.cpp` + `common/sampling.cpp`.
- **The Gap:** In OpenCode agentic runs, every tool call (`<tool_call>\n<function=...>\n<parameter=...>...</parameter>\n</function>\n</tool_call>`) and strict JSON response has **40–65% structurally forced tokens**! Today, `blk.40` spends `1.36 ms/token` guessing them (and occasionally drafts grammar-illegal tokens that guarantee `0%` acceptance + immediate rollback!), instead of letting the active `llama_grammar` emit deterministic forced tokens at **`0.00 ms` with `100%` acceptance** and filtering illegal MTP candidates in `< 0.05 ms`!

---

## 3. Acceptance-to-Throughput Math on the RX 590 (Why Every `+10%` Acceptance Is Gold)

From V10's measured RX 590 verify curve (`W=1..7: 28.8 / 33.4 / 46.6 / 55.9 / 62.8 / 70.2 / 75.6 ms`) + `blk.40` draft (`1.36 ms/tok`, `0.00 ms` on SAM/Grammar hits):

| Real-World Acceptance (`acc`) | Mean Accepted Tokens / Verify (`E[a+1]`) | Avg Round Time (`ms`) | Effective Sustained TG (`t/s`) | Regime |
|---:|---:|---:|---:|---|
| `45%` | `~2.3` | `~66 ms` | `~34.8 t/s` | V9 `<think>` floor |
| `58%` | `~3.2` | `~74 ms` | `~43.2 t/s` | V10 `<think>` / PT-BR |
| **`72%`** | **`~4.4`** | **`~76 ms`** | **`~57.9 t/s`** | **V11 Target (Sprint 1 alone @ `T=0.6`!)** |
| **`82%`** | **`~5.3`** | **`~74 ms`** | **`~71.6 t/s`** | **V11 Target (Sprints 1 + 2 + 3 combined!)** |
| **`95–100%`** | **`~6.7–7.0`** | **`~71 ms`** | **`~94–101 t/s`** | **Physical RX 590 Roofline (SAM / Grammar hit)** |

---

## 4. Polaris Quasar V11 Sprint Plan (Acceptance-First, Priority Order)

### Step 0 (Mandatory Baseline & Diagnostic Profiler — 0 Code Changes First!)
1. **Collect Live V10 OpenCode Telemetry (if available):** Parse `~/qwen4-ember-lab/server-v10-128k.log` after the user's real Aetherblade session to compare V10 vs V9 real-world weighted TG, acceptance distribution buckets (`<45%`, `45–60%`, `60–80%`, `80–100%`), and SAM cooldown skip counts.
2. **Build the V11 6-Regime Acceptance Benchmark Suite (`/tmp/v11_acc_bench.py`, later folded into `bench-v4.py`):**
   - Measure **BOTH `T = 0.0` (deterministic)** AND **`T = 0.6, top_p = 0.95` (live OpenCode stochastic)** with `--presence-penalty 0.35 --repeat-last-n 256 --jinja --backend-sampling` on `128K`:
     1. `pt_think` (`256t` — PT-BR `<think>` + technical explanation)
     2. `sam_loop` (`256t` — *Aetherblade* Three.js TypeScript refactor)
     3. `code_novel` (`256t` — novel C++/TypeScript algorithm with zero prompt copy)
     4. `repo_crossfile` (`256t` — editing a file referencing symbols from 5 sibling project files NOT pasted in prompt!)
     5. `tool_call_heavy` (`256t` — multi-step XML `<tool_call>` + strict JSON schema output)
     6. `sam_edit` (`512t` — verbatim code edit guardrail; must stay `>= 73 t/s` / `100%` acc!)
   - **Zero-Code Quick Probe First:** Immediately test `--spec-draft-sampling probabilistic --spec-draft-p-min 0` (stock `llama.cpp` flag!) on `T = 0.6` vs greedy baseline (`--backend-sampling` on vs off) to measure:
     - Exact raw acceptance jump from Leviathan rejection sampling,
     - Exact PCIe/CPU overhead of `common_sampler_sample_and_accept_n_rejection` with `--backend-sampling`!

---

### Sprint 1 (MEGA-HERO — Targets ALL `T > 0` & Penalty Divergence, 100% LOSSLESS, `0 MiB` VRAM): GPU-Fast Leviathan Rejection Sampling + Penalty-Synchronized MTP + Cost Model v3
- **Files:** `common/speculative.h`, `common/speculative.cpp`, `common/sampling.h`, `common/sampling.cpp`, `tools/server/server-context.cpp`.
- **Sub-Levers:**
  1. **1A — Fast GPU-Backed Leviathan Rejection Sampling (`EMBER_GPU_REJECTION_SAMPLING=1` + `--spec-draft-sampling probabilistic`):**
     - Audit `common_sampler_sample_and_accept_n_rejection()` (`common/sampling.cpp:848`) when `--backend-sampling` is active:
       - Verify `gsmpl->set_logits(ctx, idxs[i])` populates `cur_p` directly from GPU `llama_get_sampled_probs_ith()` + `llama_get_sampled_candidates_ith()` (top-K `40–64` candidates = `< 512 bytes` over PCIe!) rather than triggering a `248,320 * 4 = 1 MiB` full-vocab readback per verify position!
       - If `--backend-sampling` returns only `top_k = 40` probs, check edge case when `draft[i]` is outside the target's GPU top-40 (`p_x = 0` -> exact rejection with residual draw from GPU top-40, **still 100% lossless** whenever target sampler already has `top_k <= 40`!).
       - Verify `draft_q` (from `blk.40` `top_k = 10..32`) and `cur_p` (from target GPU top-K) are both properly normalized probabilities after `temp`/`top_p`/`min_p` so `min(1, p_x / q_x)` is exact (verify with **Gate 6**!).
  2. **1B — Penalty- & Truncation-Synchronized MTP Draft Sampler (`EMBER_MTP_PENALTY_SYNC=1`):**
     - Extend `common_speculative_draft_params` (`common/speculative.h:56`) to pass the target slot's active sampling parameters: `top_k`, `top_p`, `min_p`, `penalty_last_n`, `penalty_repeat`, `penalty_freq`, `penalty_present`, plus a pointer/view to the target sampler's recent token history (`prev` ring buffer from `common_sampler`)!
     - Update `spec_retune()` (`common/speculative.cpp:35`) + `draft_mtp` to apply the exact same `presence_penalty` (`0.35`, `repeat_last_n=256`) and `top_p`/`min_p` on `blk.40`'s draft candidates (`top_k = 16..32` on GPU -> penalty & softmax on CPU in `< 0.02 ms`, `0 MiB` VRAM!) before sampling/argmax!
     - **Works on BOTH `T = 0` greedy AND `T > 0` stochastic!**
  3. **1C — Probabilistic-Aware Cost Model v3 (`EMBER_MTP_COST_MODEL=3`) & Draft Temperature Calibration (`EMBER_MTP_DRAFT_TEMP_SCALE`):**
     - When `params.probabilistic && dp.result_q != nullptr`, stop using `raw_p < 0.30f` (which kills valid non-argmax probabilistic samples!). Instead compute expected acceptance from calibrated `sigma[slot_j]` modulated by draft **distribution entropy / top-1 mass** (`H(q)` or `q_max`), keeping the exact RX 590 expert-union cost curve $T(W) = 25 + 200 \cdot (1 - (1 - 8/256)^W)$ and `v*=0` escape valve!
     - Add `EMBER_MTP_DRAFT_TEMP_SCALE` (sweep `0.80, 0.90, 0.95, 1.00, 1.05, 1.15`): because Leviathan rejection sampling corrects ANY proposal distribution `q` back to exact `p`, sharpening or softening `T_draft = alpha * T_target` is **100% lossless** and directly maximizes $\sum \min(p, q)$!
- **Predicted Gain:** **`+12%` to `+30%`** acceptance & sustained TG on live OpenCode `T = 0.6` (`pt_think`, `sam_loop`, `code_novel`: **`40 -> 48–55+ t/s`**), plus **`+2%` to `+5%`** on `T = 0` greedy via penalty sync! **`0 MiB` VRAM, 100% lossless (Gate 6 PASS).**
- **Kill Line:** `< +5%` TG gain on `T = 0.6` stochastic suite or any distribution distortion on Gate 6 / regression on `T = 0` SHA256.

---

### Sprint 2 (MULTI-SOURCE DIVERSITY #1 — `0 MiB` VRAM, `< 0.05 ms` CPU, 100% LOSSLESS): Repo-Wide SAM + Compaction-Proof Session-SAM + Hybrid SAM+MTP Stitching
- **Files:** `common/speculative.h`, `common/speculative.cpp`, `tools/server/server-context.cpp` (optional `/ember/sam/reload` endpoint).
- **Sub-Levers:**
  1. **2A — Cross-File Repo-SAM (`EMBER_REPO_SAM_DIR=/path/to/repo`, `EMBER_REPO_SAM_MAX_TOK=524288`):**
     - Build a **shared, read-only Suffix Automaton in host RAM** (`~25–45 MiB` RAM for `512K` tokens, **`0 MiB` VRAM**) once at startup by walking `EMBER_REPO_SAM_DIR` (ignoring `.git`, `node_modules`, `build`, `dist`, binary files; indexing `.ts,.tsx,.js,.jsx,.py,.cpp,.hpp,.c,.h,.glsl,.comp,.rs,.go,.json,.md`) and tokenizing with `model->vocab` (separated by a sentinel token `-1` between files so suffix matches never bleed across file boundaries!).
     - Chain as `impls[1]` right after `Slot-SAM` (`impls[0]`), with its own independent adaptive circuit breaker (`EMBER_SAM_ADAPTIVE=1`) and `min_match = 7` (greedy) / `8` (stochastic).
     - Optional: expose `POST /ember/sam/reload` (or lightweight periodic mtime check) so OpenCode / user can refresh the Repo-SAM in `< 1s` after big refactors without restarting `llama-server`!
     - **Probabilistic Compatibility:** When `--spec-draft-sampling probabilistic` is active (`T > 0`), SAM produces a point-mass / deterministic draft (`dp.result_q` empty -> falls back seamlessly to `common_sampler_sample_and_accept_n` for SAM rounds, just like V10!). Measure whether SAM still wins at `T = 0.6` when `match_len >= 8–10` (high-confidence verbatim spans have `p_max > 0.90` even at `T = 0.6`!).
  2. **2B — Compaction-Proof Session-SAM (`EMBER_SESSION_SAM=1`, `EMBER_SESSION_SAM_MAX_TOK=131072`):**
     - Maintain a persistent host-RAM ring (`~10 MiB` RAM, `0 MiB` VRAM) of accepted tokens across turns (and optionally persisted to `session-sam-v11.bin`, analogous to `warm-profile-v10-ora.bin`!), surviving OpenCode context compactions (`compaction.keep: 12000`) so the drafter remembers project patterns, user style, and PT-BR phrasing immediately after compaction!
  3. **2C — Hybrid SAM+MTP Stitching (`EMBER_SAM_MTP_STITCH=1`):**
     - Today, if `Slot-SAM` or `Repo-SAM` produces `k_sam` tokens with `2 <= k_sam < n_max` (e.g., completing a 3-token identifier/signature and then reaching an unseen continuation), `common_speculative_draft()` stops at `k_sam` (under-utilizing the verify batch) or rejects the match (`< min_take`) and forces `blk.40` to run all `6` sequential steps (`8.2 ms`).
     - **Design:** Allow `common_speculative_draft()` to take `k_sam` tokens (`k_sam >= 2`) at `0.00 ms`, push them into `blk.40` (`draft_mtp`) in **ONE parallel batch catch-up decode (`n = k_sam + 1` tokens in `~1.8 ms`, ~3× faster than `k_sam` serial steps!)**, and let `blk.40` extend the draft up to `n_max`!
     - **Note on `result_q` under stitching:** Either run stitched rounds with `result_q = nullptr` (for `T=0` or high-confidence prefix) OR assign `q_sam = {token: 1.0}` for SAM prefix? Wait: in exact Leviathan rejection, a point mass `q(x) = 1.0` accepts with probability `min(1, p(x) / 1.0) = p(x)` and draws residual `(p - q)_+ / (1 - p(x))` — **EXACTLY identical to lossless sample-and-match on the SAM prefix, AND allows seamless probabilistic rejection on the MTP tail in the SAME verify batch!!** Verify that math carefully in implementation (`q_x = 1.0 -> accept w.p. p_x, else sample from p excluding x` — wait: check `p_x` vs `1.0`! If `q(x)=1.0`, `min(1, p(x)/1.0) = p(x)`, and on rejection `max(0, p(y) - 0) = p(y)` for `y != x` and `max(0, p(x) - 1) = 0` for `y == x`, whose normalized sum is `1 - p(x)` -> total marginal probability of `x` is `p(x)`, total marginal probability of `y != x` is `(1 - p(x)) * p(y)/(1 - p(x)) = p(y)`!! **IT IS 100% MATHEMATICALLY EXACT EVEN FOR HYBRID SAM+MTP PROBABILISTIC REJECTION!!**).
- **Predicted Gain:** **`+8%` to `+20%`** on cross-file *Aetherblade* coding (`repo_crossfile`) and post-compaction sessions; **`+3%` to `+6%`** from Hybrid SAM+MTP Stitching on partial identifier matches! **`0 MiB` VRAM, 100% lossless.**
- **Kill Line:** `< +3%` on `repo_crossfile` / `sam_loop` or any regression on `mix` / `sam_edit` / `pt_think`.

---

### Sprint 3 (MULTI-SOURCE DIVERSITY #2 — `0 MiB` VRAM, `0.00 ms` CPU, 100% LOSSLESS): Deterministic Grammar & Tool-Call Forced Drafting + Grammar-Filtered MTP (`EMBER_GRAMMAR_DRAFT=1`)
- **Files:** `src/llama-grammar.h`, `src/llama-grammar.cpp`, `common/sampling.h`, `common/sampling.cpp`, `common/speculative.cpp`, `tools/server/server-context.cpp`.
- **Design:**
  1. **3A — Forced-Token Grammar Drafter (`0.00 ms`, `100%` acc):**
     - Add a lightweight read-only clone/probe helper on `llama_grammar` (`ember_grammar_probe_forced(grmr, vocab, max_tokens)`):
       - Inspects the active grammar stacks when `grammar_should_apply(gsmpl)` is true (i.e., after `<tool_call>` triggers lazy grammar or under `json_schema`).
       - Whenever the grammar rule at the top of all active stacks is a deterministic literal / single-character / single-token continuation (e.g., `"\n<function="`, `"\n<parameter="`, `"</parameter>\n"`, `"</function>\n</tool_call>"`, `": "`, `", \""`), greedily packs up to `n_max` forced tokens in `< 0.05 ms`!
       - **Zero risk of non-uniqueness:** Only emit a forced token when **strictly 1** token (or unique longest literal prefix matching the tokenizer's greedy BPE encoding) is valid under all active stacks (or validate with `llama_sampler_apply` on a cloned grammar!).
  2. **3B — Grammar-Filtered MTP (`EMBER_MTP_GRAMMAR_MASK=1`):**
     - Pass a read-only pointer/clone of the slot's active `grmr` (when `grammar_should_apply(gsmpl)` is true) into `draft_mtp`.
     - Inside `draft_mtp`'s draft loop (`common/speculative.cpp:2571`), apply `grmr` to `blk.40`'s top-16 candidates (`< 0.03 ms` CPU!) and advance the cloned grammar as each draft token is appended!
     - **Impact:** Eliminates `100%` of grammar-illegal MTP drafts during JSON & XML `<tool_call>` generation (and cleanly rescales `dp.result_q` over the grammar-valid subset so probabilistic rejection stays 100% exact!).
- **Predicted Gain:** **`+15%` to `+35%`** TG during XML `<tool_call>` & strict `json_schema` generation (`tool_call_heavy`), zero grammar-induced rollbacks, **`0 MiB` VRAM, 100% lossless (Gate 5 3/3 PASS)**.
- **Kill Line:** `< +5%` on `tool_call_heavy` or any single failure in Gate 5 (`5A`, `5B`, `5C`) or slowdown when grammar is inactive (`lazy` idle path must have `0.00 ms` overhead!).

---

### Sprint 4 (MULTI-SOURCE DIVERSITY #3 — `0 MiB` VRAM, 100% LOSSLESS): Dynamic Prompt/Repo-Injected Draft Vocab (`auto:65536+session`) + Multi-Source Arbitrator
- **Files:** `src/llama-model.h`, `src/llama-model.cpp`, `src/models/qwen4exp.cpp`, `common/speculative.cpp`.
- **Design:**
  1. **4A — Dynamic Prompt/Repo Rare-Token Injection (`EMBER_MTP_DRAFT_VOCAB_MAP=auto:65536+session`):**
     - In V10, `auto:65536` builds the `65,536`-entry sorted row-index map once at model load (all control tokens + all `~6,351` accented PT-BR tokens + high-ID code staples + lowest BPE IDs).
     - In V11, reserve the top **`2,048` lowest-frequency tail slots** of that `65,536` table as a **dynamic domain overlay**: whenever a prompt (or `Repo-SAM`) contains unique token IDs `>= 65536` not already in the static map (e.g., rare domain identifiers, specialized Portuguese/technical words, CJK/Unicode symbols in comments), inject them into the `2,048` dynamic slots, re-sort the `65,536` `int32` array (`< 0.4 ms` CPU), and DMA-upload `256 KiB` to the existing GPU index tensor (`0 MiB` extra VRAM!).
  2. **4B — Cross-Source Confidence Boost (`W = 7..8` ONLY on `> 90%` SAM/Grammar Consensus):**
     - Check whether raising `--spec-draft-n-max` from `6 -> 8` ONLY when `Slot-SAM` / `Repo-SAM` / `Grammar-Draft` has `match_len >= 12` (or `>= 92%` verified rolling acceptance) pushes `sam-edit` / verbatim / tool-call bursts from `75–80 t/s` toward **`85–95+ t/s`** on `128K` without hurting mixed-entropy turns (remember `EMBER_DECODE_RESERVE_N` must be `>= n_max + 1`, so check VRAM delta of `RESERVE_N=9` vs `8` — if VRAM grows `> 20 MiB`, keep `n_max = 6`!).
- **Predicted Gain:** **`+2%` to `+6%`** on domain-specific Portuguese/code prompts + verbatim/tool bursts, **`0 MiB` VRAM, 100% lossless.**
- **Kill Line:** `< +1.5%` on target workloads or `> 10 MiB` VRAM growth.

---

### Sprint 5 (STRICTLY OPT-IN RESEARCH LAB — NEVER ENABLED BY DEFAULT!): Relaxed / Typical Speculative Acceptance (`EMBER_SPEC_LOSSY_TAU`) & GDN Tree Feasibility Audit
- **IMPORTANT INVARIANT:** Default launchers MUST keep `EMBER_SPEC_LOSSY_TAU=0` (**100% lossless**). This sprint exists strictly to build an **opt-in experimental "Turbo-Draft" mode** and scientifically map the speed-vs-quality Pareto frontier requested by the user!
- **5A — Opt-In Typical / Relaxed Acceptance (`EMBER_SPEC_LOSSY_TAU`, default `0.0` = OFF):**
  - Implement in `common/sampling.cpp` (only when `tau > 0.0f`): accept `draft[i]` if standard Leviathan passes **OR** `p_x >= tau * p_max` (with `p_x >= min_abs_p`, e.g., `0.08`, and NEVER bypassing active grammar!).
  - Benchmark Pareto frontier across `tau in {0.0 (lossless), 0.85, 0.75, 0.60}` on:
    - Throughput & acceptance (`pt_think`, `sam_loop`, `code_novel`),
    - **Gate 4 (NIH `80K/110K`)**, **Gate 5 (Tool-Calling 3/3)**, and a **10-prompt coding/math correctness smoke check**.
  - Document the exact curve honestly in `QWEN4-TURBO-REPORT.md` so the user can opt into `SPEC_LOSSY_TAU=0.75` ONLY for fast brainstorming/prototyping if desired, while keeping production default **100% lossless (`0.0`)**.
- **5B — Explicit Anti-Dead-End Note (DO NOT Waste Time on Full Tree Verification Unless Proven Otherwise):**
  - Why standard EAGLE-2/3 / Medusa 16–32 node tree speculation is a **structural trap** on Qwen4-35B-A3B + RX 590:
    1. **30 of 40 Qwen4 layers are Gated DeltaNet (GDN) recurrent states (`S_t`)**, NOT stateless attention — tree verification requires per-branch state forking & rollback inside `gated_delta_net` kernels (`src/llama-memory-recurrent.cpp` + Vulkan GDN shaders).
    2. **RX 590 MoE PCIe Ceiling:** Active expert union $U(W) = 1 - (1 - 8/256)^W$ scales verify latency sharply with total nodes `W` (`W=7: 75.6ms -> W=14: ~112ms`).
    3. Only a **fixed-budget Width-2 Micro-Tree (`W <= 6`, 2 branches of 3 tokens)** could ever break even on PCIe, and ONLY if Sprints 1–4 still leave `T = 0.6` acceptance below `75%` AND GDN branch-state rollback can be added cleanly with `0 MiB` extra VRAM. Treat as **deferred / V12+ research**, NOT V11 core!

---

### Sprint 6: Full V11 Qualification Matrix, All 6 Quality Gates, Immutable Checkpoint & Live `:8080` Launch
- Pass **ALL 6 Quality & Integrity Gates** (Gate 1 `4.8716`, Gate 2 `4.8816`, Gate 3 `<= 3.7574`, Gate 4 `6/6` NIH `80K/110K` zero spill, Gate 5 `3/3` Grammar/Tool-Calling + `--reasoning-budget`, Gate 6 Stochastic Distribution Equivalence for Leviathan rejection!).
- Run the **Full 5-Profile V11 Matrix** (`32K`, `64K + 27K`, `128K Hero + 27K + 81K` w/ 0.5s peak VRAM/GTT polling, `192K`, `256K`) **PLUS** the **V11 6-Regime Stochastic Acceptance Matrix (`T = 0.6, top_p = 0.95, --presence-penalty 0.35`)** comparing V10 vs V11 head-to-head!
- Create immutable `~/qwen4-ember-lab/checkpoint-turbo-v11/` (`SHA256SUMS`, `qwen4-polaris-turbo-v11.patch` verified with `git apply --check` against `0a59041a`, V11 launchers, `warm-profile-v11-ora.bin`, upgraded `bench-v4.py`).
- Sync `C:\Users\Pc_Lu\.Dev-projects\Qwen4-35b-a3b` (`patches/polaris-quasar.patch`, `shaders/`, `launchers/`, `benchmarks/bench-v4.py`, `README.md`, `docs/QWEN4-TURBO-REPORT.md`), commit & push to `origin/main`, and launch `128K V11` live on `:8080` (`~/qwen4-ember-lab/server-v11-128k.log`).

---

## 5. Verified Dead Ends (Carry-Forward from V3–V10 — DO NOT Re-Attempt)
- **GPU Shader Micro-Tuning on MoE/Prefill:** `IQ2_4W` (`0.0%` — PCIe GTT already at `96.6%` of `10.40 GB/s`), `SMART_MM_TILE=1/2` (`-13% / 0.0%`), `EXPDEC_MAX_N=1024` / `-ub 512` (slower prefill), `split_k` on `q8_0 hc_down` (breaks PPL gate), `BK256_Q8_MIN_M=256` (`32 -> 85 us` regression).
- **Smaller Draft Vocab Maps (`auto:16384 / 24576 / 49152`):** Lose English/code acceptance; keep `65536` (`auto:65536` or `auto:65536+session`).
- **FP16 GDN State:** All 30 GDN layers combined are only `~74.88 MiB` (`~37 MiB` savings — not worth long-context quality risk).
- **`DFlash2` / Multi-Layer Neural Drafter in `128K`:** `500–800 MiB` VRAM exceeds the `180 MiB` RX 590 VRAM headroom at `110K–128K`.
- **Longer CRF Half-Life (`128 / 1.12`):** `+25%` more decode swaps for `0%` hit-rate gain; keep `64 / 1.05`.
- **Predictive H2D Expert Prefetch / CPU MoE Miss Arm / Monolithic 1-Pass GDN WY Kernel:** All previously measured as regressions on i7-7700 + RX 590.

---

## 6. Quick Environment Reference (V10 Baseline Ready for V11)
- **Remote repo:** `~/qwen4-ember-lab/llama.cpp` (base `0a59041a37667478c8dd35f5b37ed264455372ef`; build: `cmake --build build --target llama-server llama-perplexity -j 8`).
- **Immutable checkpoints (DO NOT touch):** `~/qwen4-ember-lab/checkpoint-turbo-v{7,8,9,10}/`.
- **Warm profile:** `~/qwen4-ember-lab/warm-profile-v10-ora.bin` (`42 KiB`, snapshot to `warm-profile-v11-ora.bin` before V11 runs).
- **Benchmark harness:** `~/qwen4-ember-lab/bench-v4.py` (already includes 0.5s peak VRAM/GTT polling + `pt_think` & `sam_loop` prompts).
- **PPL corpus:** `~/qwen4-ember-lab/ember/benchmarks/corpus/ppl_qwen4.txt`.
- **Local git repo:** `C:\Users\Pc_Lu\.Dev-projects\Qwen4-35b-a3b` (`origin/main` at `d52a894`).
- **PowerShell 5.1 note:** Never use `&&`/`||` or bash heredocs directly; pipe remote bash via `@' ... '@ | ssh lucas@100.98.105.22 "tr -d '\r' | bash -s"`.
