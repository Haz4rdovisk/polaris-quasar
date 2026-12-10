# Polaris Quasar v6 — Handoff & Investigação Total

> **Baseline de entrada:** Polaris Quasar v5 (`commit 93d36dd`, `~/qwen4-ember-lab/checkpoint-turbo-v5/` com 45 arquivos verificados via `SHA256SUMS`, `OPT_V1` em Btrfs, **`0.0000%` Δ PPL** vs v3/v4).
> **Hardware alvo:** AMD Radeon RX 590 8 GB (Polaris10 / gfx803, `SCLK 1545 MHz / 7.12 TFLOPS`, `MCLK 2000 MHz / 256 GB/s`, `VRAM 7.75 GiB`, `GTT 7.78 GiB`, `PCIe 3.0 x16 / 10.40 GB/s`) + Intel Core i7-7700 (4c/8t, 4.2 GHz) + 16 GB DDR4 + CachyOS Linux.
> **REGRA N° 1 DA V6:** **Começar obrigatoriamente pela Fase 0 (Investigação Total)** — medir GPU, CPU, PCIe, ISA/VGPRs e taxas de duplicação *antes* de escrever uma única linha de otimização. Nenhuma hipótese entra no código sem evidência empírica.

---

## 1. Estado Atual Validado (Polaris Quasar v5 — `commit 93d36dd`)

### 1.1 Benchmarks Oficiais V5 (`OPT_V1`, `k=8`, `MCLK=2000 MHz`)
| Perfil (`q4_0/q4_0`) | Zero-Sync | v4 (TG / PP) | **V5 (TG / PP)** | Longo (PP / TG) | Peak VRAM | % Teto Efetivo RX 590 |
|---|---:|---|---|---|---|---:|
| **32K Peak (`MTP5`)** | 40/40 | `51.89 / 277.91` | **`55.54 / 298.10 t/s`** | `6,2K`: **`261.71`** / `28.55` | 7.39 GiB | **50.6% TG / 71.0% PP** |
| **32K Max Peak (`MTP7`)** | 40/40 | — | **`56.39 / 298.24 t/s`** | `6,2K`: **`261.23`** / `27.35` | 7.41 GiB | **51.4% TG / 71.0% PP** |
| **32K Steady (`MTP2`)** | 40/40 | `46.99 / 279.48` | **`48.50 / 296.83 t/s`** | `6,2K`: **`261.17 / 33.06`** | 7.38 GiB | **47.1% TG / 70.7% PP** |
| **64K Diário (`4224/7360`)** | 40/40 | `49.34 / 277.75` | **`51.77 / 295.55 t/s`** | `27K`: **`190.08 / 22.91`** | 7.48 / 7.59 GiB | — |
| **128K Agêntico (`3200/7000`)** | 33/40 | `41.85 / 265.37` | **`42.86 t/s`** *(241.7 PP\*)* | — | 7.40 GiB | — |
| **192K Safe (`2688/5632`)** | 26/40 | `34.70 / 240.54` | **`36.60 t/s`** *(218.7 PP\*)* | — | 7.09 GiB | — |
| **256K Máximo (`2176/5120`)** | 23/40 | `28.88 / 201.84` | **`32.22 / 250.20 t/s`** | — | 7.82 GiB | — |

*\*128K e 192K tiveram `read=91–120 MiB` em `mix-meas2` (camadas não-hybrid fora do GTT após o teste `full27k` evictar page cache) — investigar na Fase 0.4!*

### 1.2 O Que a V5 Já Conquistou (Não Quebrar!)
1. **Zero-Sync Hybrid GTT Prefill (`EMBER_MOE_HYBRID_PREFILL=1`):** `count_experts.comp` (bit-31) + `mul_mm.comp` / `mul_mm_funcs.glsl` (`HYBRID_COLD_BANK`) para os 6 tipos MoE (`IQ3_S / IQ2_S / IQ3_XXS / IQ2_XXS / IQ2_XS / IQ1_M`). Eliminou 246 splits CPU↔GPU e cópias de `7 GiB/ubatch` no prefill (`1836t` -> `298 t/s`, `6238t` -> `261.7 t/s`, `256K` -> `250.2 t/s`).
2. **Zero-Copy MTP Draft Vocab Slicing (`EMBER_MTP_DRAFT_VOCAB=98304`):** `ggml_view_2d` sem cópia (`0 MiB` VRAM extra) em `src/models/qwen4exp.cpp` (`graph_mtp` apenas). Derrubou `blk.40` LM Head de `160 ms -> 62 ms` (`1.37 ms/passo`, `2.3×` mais rápido), mantendo `100.00%` de aceitação (`105/105`) e verificação completa `248.320` no target.
3. **Fast Top-K Draft Sampler (`EMBER_FAST_DRAFT_SAMPLE=1`) + `--backend-sampling`:** Scan linear direto em `common/speculative.cpp` + preenchimento único de `-INFINITY` em `src/llama-context.cpp`.
4. **Fused SwiGLU 40/40 (100% Trunk):** Todos os 6 tipos MoE fundidos em 1 pass (`VRAM + Hybrid GTT`, FMA bit-exact).
5. **Fix `#if NUM_COLS <= 4` (`q4_k / q5_k / q6_k`, `-24 ms`) + Polaris10 Narrow-N Tiled `IQ4_XS` (`BM=32, BN=8, BK=32`, `-32.6 ms`).**

---

## 2. Ambiente, Acesso & Invariantes Inegociáveis

- **Servidor Linux:** `lucas@100.98.105.22` (shell remoto `fish`; do PowerShell 5.1 no Windows, usar `(@' ... '@) | ssh lucas@100.98.105.22 "tr -d '\r' | bash -s"` ou enviar scripts Python via `scp` para `/tmp/`).
- **Árvore de trabalho remota:** `~/qwen4-ember-lab/llama.cpp` (base `0a59041a`), benchmark `~/qwen4-ember-lab/bench-v4.py`, checkpoint imutável `~/qwen4-ember-lab/checkpoint-turbo-v5/`.
- **Repositório local Windows:** `C:\Users\Pc_Lu\.Dev-projects\Qwen4-35b-a3b` (`origin/main` = `https://github.com/Haz4rdovisk/polaris-quasar.git`).
- **Atenção:** pode haver um `llama-server` live rodando na porta `8080` (`PID` em `~/qwen4-ember-lab/server-v5-live.log`) — **encerrar ou checar antes de rodar benchmarks** para não disputar VRAM/GTT!

### Invariantes Obrigatórios (NUNCA violar)
1. **Produção Tiel 100% intocada:** `~/bin/tiel-agentic`, `~/llama.cpp`, `~/models/Tiel`.
2. **Modelos originais 100% intocados:** `/mnt/windows-d/qwen4-ember-models/ISTA-IQ3_XXS/`.
3. **Contextos `32K / 64K / 128K / 192K / 256K`** dentro de `7.75 GiB` VRAM e `7.78 GiB` GTT (zero OOM).
4. **Quality Gate (`llama-perplexity -c 512 --chunks 8 -b 512 -ub 512 --moe-cache-mib 4416` em `~/qwen4-ember-lab/ember/benchmarks/corpus/ppl_qwen4.txt`):**
   - `KV Q8_0 / Q4_0`: **`4.6932`** (`0.0000%` Δ PPL)
   - `KV Q4_0 / Q4_0`: **`4.7630`** (`0.0000%` Δ PPL)
5. **Hashes determinísticos (`temperature=0, seed=42`):**
   - `mix-warm (32t)`: `01bd38d36ba8fbd2`
   - `mix-meas1/2 (128t)`: `0f71ce7a738e936c`
   - `long4k-meas (MTP2)`: `85f3aeba3d573e7d`
   - `full27k-meas (64K)`: `a30d859cb04c61ce`
6. **Clocks de performance:** `sudo -n /usr/local/sbin/tiel-agentic-perf on` (`MCLK=2000 MHz`).
7. **Pegadinha do `bench-v4.py`:** ele **limpa todas as env vars `EMBER_*`, `TIEL_VK_*`, `GGML_VK_*`** do shell externo! Sempre passar via `--env CHAVE=VALOR` (inclusive `--env EMBER_MOE_HYBRID_GTT=1`!) e `--extra=--backend-sampling` (com `=`).

### Lições da V5 (NÃO Repetir Experimentos Já Refutados!)
- ❌ **`count_experts` Grouped Hybrid no decode (`batch <= 6`):** adicionou 60 barreiras `ggml_vk_sync_buffers()` + `max_tiles` sparse -> regrediu **`-4.67 t/s`**.
- ❌ **Baixar `rm_kq` de `4` para `1` ou `2` em `mul_mat_vec`:** multiplicou workgroups e tráfego de `B` -> regrediu **`-2.53 t/s` (`rm=2`)** a **`-17.4 t/s` (`rm=1`)**.
- ❌ **Rotear `Q4_K / Q5_K / Q6_K` para `mul_mm` com `BK=32` (`narrow_n8`):** re-decodifica scales de superblocks de 256 elementos **8× por superblock** -> regrediu `-2 a -5 t/s` (só `IQ4_XS` ganhou com `BK=32`!).
- ❌ **`split_k` em `hc_down_inject` no prefill (`split_k_reduce`):** quase zero ganho (`+0.97 t/s`) e alterou ordem de soma em K por 1 ULP, derrubando acceptance do `MTP5` (`105/105 -> 104/108`).
- ❌ **`--ub 1536` / `2048`:** estoura o teto físico de `7.75 GiB` VRAM na RX 590 8 GB (`ub=1024` é o limite ótimo).

---

## 2.5 Achados Forenses de Produção Real (Maratona Agêntica 3h40 — `621K` Tokens no OpenCode)

Antes mesmo da Fase 0 sintética, uma sessão real completa no OpenCode em `high effort` (criação de jogo 3D artesanal em Three.js, `3.333+` linhas em 7 módulos, `64K` diário) gerou **evidência empírica direta de produção** (`100` turns, `166.44 min` de GPU ativa, `74.0°C` estável, zero crash/OOM):

- **Split real de tempo GPU (64K `40/40`):** **Decode = `76.7%` (`7.661s` / `234.016` tok @ `30.54 t/s` média)** vs **Prefill = `23.3%` (`2.325s` / `386.942` tok @ `166.4 t/s` média)**.
- **Telemetria ao vivo no `128K` (`33/40`, `27K+` contexto, `high effort`):** `25.95 t/s` de média (`mean_len = 3.50`, `19–32 t/s` instantâneo), Prefill `162.5 t/s` (`1898t` sobre `27K` KV), **`136 graph reallocs` em 1 único turn** e `backend sampling` desativado pela grammar. Mesmo com `gpu_busy_percent = 92%`, o aproveitamento efetivo da banda de `256 GB/s` da RX 590 no uso real ainda está em **apenas `~30–35%`**!
- **Escala de contexto no Decode (QSA + Hybrid GTT `40/40`):** `32–48K` = `32.09 t/s` (`mean_len 3.84`) vs `48–64K` = **`31.00 t/s`** (`mean_len 3.69`) — **apenas `-3.4%` dobrando o contexto até 64K!** O gargalo de `76.7%` do tempo é o **piso de alta entropia** (`mean_len 2.5–3.5`: `116.320` tokens @ `27.06 t/s`, principalmente os `~101K` tokens de `<reasoning>`).

### 5 Pontos-Chave Descobertos em Produção que Entram como P0/P1 na V6:
1. **`--backend-sampling` desativado em `136 / 137` turns (`99.3%`) por causa da Grammar JSON de Tool Calling!**
   - O OpenCode envia schemas de tools -> `llama-server` loga `backend sampling is not compatible with grammar, disabling` -> todo token volta pro sampler CPU + cópia D2H de `993 KB` de logits!
   - **Ação V6:** investigar na Fase 0 quanto CPU/PCIe a grammar + CPU sampling custa por token e criar fast-path (ex: top-K/argmax GPU ou bypass de grammar fora de `<tool_call>`).
2. **`+5.321` `graph reallocs` em 100 turns (`14.44%` de TODOS os grafos foram realocados!!):**
   - Com `MTP5 (p_min=0.5)`, o tamanho do batch de verify oscila o tempo todo (`n = 1..6`). Como o `llama_context` guarda só 1 grafo anterior, cada variação força rebuild/realloc do grafo Vulkan (`5.321×`!).
   - **Ação V6 (`V6-2C`):** cache de grafos por tamanho `n=1..6` ou reuso sem realloc -> zera `~5.000` realocações por sessão!
3. **`35 / 132` LCP Prefix Misses (`f_keep` caindo até `0.22`) + `10` Compactions + `7` Checkpoint Erases -> `~33 min` só em re-prefills (`2K–10K+`)!**
   - Com `-np 1` e `--cache-ram 0`, chamadas auxiliares (título, compaction) ou quebras de prefixo despejam o KV cache de `40K` tokens do slot único, forçando re-prefills de `10K+` tokens (`51s` cada)!
   - **Ação V6 (`V6-6B`):** testar **`--cache-ram` calibrado (ex: `512–1024 MiB` na RAM livre)** para restaurar KV checkpoints em milissegundos em vez de 50s de re-prefill, **E** turbinar o perfil **`128K`** (evita as 10 compactions em sessões longas de `high effort`!).
4. **Prefill em contexto cheio (`30K–50K` KV) cai de `298 t/s` para `164–178 t/s` (`-45%`):**
   - Na Fase 0, perfilar `GGML_VK_PERF_LOGGER=1` **também com `30K–45K` de KV preenchido** (não apenas em `1836t` vazio!) para isolar quanto vem de `FLASH_ATTN_EXT` vs `lightning_indexer_fp32` vs `MUL_MAT_ID`.
5. **Alavanca #1 do tempo real de relógio = subir o piso `mean_len 2.5–3.5` (`27.06 t/s -> 35–40 t/s`):**
   - `50%` de todos os tokens gerados numa sessão real de `high effort` vivem na faixa `mean_len 2.5–3.5` (`n=3..4` verify + `n=1` draft). Portanto **`V6-1` (quebra do cliff `Q4_K/Q5_K` para `n=3..6`)** e **`V6-2` (Host/Sync/reallocs/grammar)** têm o maior impacto direto no tempo real do usuário!

---

## 3. FASE 0 OBRIGATÓRIA — INVESTIGAÇÃO TOTAL DA V5 (Comece Por Aqui!)

Antes de qualquer código de otimização, executar um diagnóstico de 4 pilares sobre o binário atual da **v5 (`93d36dd`)**:

### Pilar 0.1 — Perfil GPU + Wall Completo da V5 (`GGML_VK_PERF_LOGGER=1`)
Rodar `GGML_VK_PERF_LOGGER=1` em **4 regimes** com o binário final v5 (`40/40` SwiGLU + `HYBRID_PREFILL=1` + `DRAFT_VOCAB=98304` + `FAST_DRAFT_SAMPLE=1` + `-bs`):
1. `32K MTP5` (`mix-meas2` + `long4k`)
2. `32K MTP2` (`mix-meas2` + `long4k`)
3. `32K NO-MTP` (`--mtp 0`, `n=1` puro — isola o piso real do modelo sem spec!)
4. `64K` (`mix-meas2`) e `256K` (`mix-meas2`)

**Perguntas exatas que o Pilar 0.1 deve responder em milissegundos:**
- Com `HYBRID_PREFILL=1`, **quantos graph blocks** sobraram no prefill de `1836t`? (Caíram de `246` para `3` ou ainda existe algum split escondido por causa de `PLE` / `token_embd` / `blk.40`?)
- Quanto do tempo total de Prefill (`6.15s = 298 t/s`) é **GPU** vs **Host+Copy**?
- Dentro do GPU do Prefill (`HYBRID_PREFILL=1`), qual é o tempo e os `GFLOPS/s` reais de `mul_mm_id_hybrid` vs o antigo `mul_mm_id`?
- No Decode `MTP5` (`2.27s = 55.54 t/s`), qual a soma exata de **GPU ms** vs **Host+Copy+Sync ms** (na v5-s2 estava `1825 ms` GPU vs `~475 ms` Host = **20.6% do tempo total!**)?

### Pilar 0.2 — Anatomia dos `~475 ms` de Host / CPU / Vulkan Sync no Decode (Instrumentação Cirúrgica!)
O maior mistério em aberto da v5 é: **onde exatamente se perdem os `~450–500 ms` fora da GPU durante `128` tokens (`21` verify steps + `106` draft steps + `21` draft-prefill steps)?**
Instrumentar temporariamente (ou perfilar via `perf record -g` / `clock_gettime(CLOCK_MONOTONIC)` por fase) e quebrar esses `~475 ms` em:
1. **`ctx_tgt` (`21` chamadas):**
   - `PLE` CPU (`token_embd` + `per_layer_token_embd` para 6 tokens)
   - `ggml_backend_sched_graph_compute` (build/encode command buffers Vulkan + `vkQueueSubmit` + `vkWaitForFences`)
   - `moe_cache` (`post_step_schedule_read` + `CRF` update + `fn_swap_experts`)
2. **`ctx_dft` (`106` draft steps `n=1` + `21` prefill steps `n=6`):**
   - Quantos `ms` são `llama_decode(ctx_dft)` (CPU graph rebuild? command buffer recording? `vkQueueSubmit` + `vkWaitForFences` síncrono `127×`?!)
   - Quantos `ms` são cópia D2H dos `98.304 × 4 = 384 KiB` de logits (`106 × 384 KiB = 40.7 MiB` + stall de fence)?
   - Quantos `ms` são `common_speculative` (`FAST_DRAFT_SAMPLE` + `batch.add` + `kv_cache_seq_rm`)?
   - **ATENÇÃO:** verificar se `draft-mtp` em `common/speculative.cpp` realmente executou o nosso bloco `EMBER_FAST_DRAFT_SAMPLE` (checar se Qwen4 usa `common_speculative_impl_draft_simple` ou outra subclasse `draft_mtp`!!).
3. **`llama-server` slot/HTTP loop + `--poll 100`:** quanto tempo o loop do servidor consome entre steps?

### Pilar 0.3 — Inspeção ISA / VGPR / Occupancy & Taxa de Duplicação de Experts na Polaris10
1. **Inspeção de VGPRs/SGPRs/Spills via Mesa RADV (`VK_KHR_pipeline_executable_properties` ou `RADV_DEBUG=shaders`):**
   - Medir `vgprs`, `sgprs`, `scratch_bytes` (spills!) e `waves_per_simd` reais gerados pelo compilador ACO/LLVM do RADV para:
     - `mul_mat_vec_q4_k` (`n=1` vs `n=6` -> por que `LM Head n=6` ainda custa `4.98 ms` = `54.8 GB/s` vs `1.40 ms` = `194.7 GB/s` em `n=1`?!)
     - `mul_mat_vec_q5_k` (`n=6`, `143 ms`)
     - `mul_mat_vec_q4_k` `hc_up/hc_dn` (`n=6`, `163 ms`)
     - `mul_mat_vec_id_iq3_s_swiglu` (`167 ms`) e `mul_mat_vec_id_iq3_s` (`down`, `98 ms`)
     - `mul_mm` `iq3_s_f32_hybrid` (prefill, `~1,000+ ms`)
2. **Medição Exata da Duplicação de Experts em `batch = 6` (`mix`, `long4k`, `code`, `full27k`):**
   - Usando `sel_log_host` (que já é lido todo step!), imprimir por camada quantos experts **únicos** (hot VRAM e cold GTT!) existem entre os `6 × 8 = 48` pares `(token, k)` do verify step!
   - Isso diz matematicamente o **teto máximo exato** que deduplicação de experts em `batch=6` pode entregar (tanto em VRAM quanto em PCIe GTT!).

### Pilar 0.4 — Auditoria de Page Cache em 128K / 192K / 256K & Memória Restante
- Descobrir por que `128K` e `192K` fizeram `read=91–120 MiB` em `mix-meas2` enquanto `256K` fez `read=0.0 MiB` (`250.20 t/s` PP!) — verificar quanto de RAM livre sobra e se as camadas não-hybrid estão sendo evictadas pelo `madvise` ou falta de `EMBER_MOE_PREFETCH`.
- Conferir se há espaço para colocar `per_layer_token_embd` (ou parte do `ctx_dft`) ou otimizar os budgets `VRAM / GTT` em `128K / 192K / 256K`.

---

## 4. Frentes Candidatas da Polaris Quasar v6 (Priorizar Pós-Investigação!)

> Estas são as **6 frentes de maior potencial** já identificadas pelos limites da v5 — a ordem final e as metas exatas serão recalibradas com os dados reais da **Fase 0**.

| Frente | Alvo no Perfil V5 | Ideia Técnica Central | Potencial Estimado | Δ PPL |
|---|---|---|---|---:|
| **V6-1 (P0 — Quebra do Cliff `n=6`)** | `Q4_K / Q5_K / Q6_K` `n=6` (`~510 ms` GPU = 28% GPU Decode!) | Decodificar cada superblock de 256 elementos **1 única vez** e multiplicar pelas `6` colunas com **zero VGPR spill** (via `mul_mm` com **`BK=256` / `BN=8`**, ou `mul_mat_vec` especializado `NUM_COLS=6` com staging de `B` em LDS e `acc` otimizado p/ ACO GCN Wave64). Ataca diretamente `LM Head n=6` (`105 ms -> ~45 ms`), `Q5_K n=6` (`143 ms -> ~75 ms`) e `Q4_K n=6` (`264 ms -> ~150 ms`). | **`-150 a -240 ms`** Decode (**`+5 a +9 t/s`!**) | **`0.00%`** |
| **V6-2 (P0 — Host/Sync Killer)** | `~475 ms` Host+Copy+Sync no Decode (`20.6%` do Wall!) | 1) **GPU-Side Argmax + Top-1 Prob no `ctx_dft`** (`8 bytes` D2H ao invés de `384 KiB` × `106`!); 2) Verificar/corrigir se `draft-mtp` usa `common_speculative_impl_draft_mtp` vs `draft_simple`; 3) Reduzir command buffer overhead / graph rebuilds no `ctx_dft` e `PLE` CPU (ex: batching ou pre-recording / async overlap). | **`-150 a -280 ms`** Decode (**`+5 a +10 t/s`!**) | **`0.00%`** |
| **V6-3 (P1 — Prefill `300 -> 360+ t/s`)** | `MUL_MAT_ID` prefill (`~1.9s`), `hc_down_inject` (`385 ms`), `MUL/CONT/ADD` (`426 ms`), `blk.40` prefill (`~360 ms`) | 1) **Tile `BM=64, BN=64` (sem `split_k`!) para `m <= 512, k >= 4096`** -> `80` workgroups saturando 36/36 CUs com soma em K **100% bit-exact** (`-150 ms` em `hc_down_inject`!); 2) Tuning de `mul_mm` (`mul_mm_id_hybrid` warptiles / LDS padding / `IQ2_S/IQ3_S` decode); 3) Investigar se `blk.40` precisa rodar prefill em todos os `1836` tokens ou só nos últimos tokens necessários ao KV/MTP (`-250 a -350 ms`!). | **`+40 a +80 t/s` PP** (`298 -> 340–380 t/s` = **81–90% do teto!**) | **`0.00%`** |
| **V6-4 (P1 — MoE Batch=6 Zero-Barrier Dedup)** | `MoE SwiGLU + Down` (`~550 ms` GPU = 30% GPU Decode!) | Somente se o Pilar 0.3 confirmar alta duplicação de cold/hot experts em `batch=6`: deduplicação **sem 60 barreiras** (ex: 1 único dispatch `count_experts` global por step ou dedup apenas nos cold GTT experts via tabela pré-computada/atomic-free, ou `BATCH_Z` nos `down` kernels `mul_mat_vec_iq*.comp`). | **`-60 a -140 ms`** Decode (**`+2 a +5 t/s`**, grande impacto em **64K–256K**) | **`0.00%`** |
| **V6-5 (P2 — Elementwise & HC Megakernel)** | `ADD + CPY + RMS_NORM + SCALE + MUL + HC` (`~190 ms` em MTP5 / `~980 ms` em `n=1`) | Fundir cadeias quentes de Hyper-Connections (`RMS_NORM + MUL + SCALE`, `DSV4_HC_PRE/POST + ADD`) para cortar milhares de micro-dispatches no decode (maior ganho em `n=1` e `MTP2`). | **`-50 a -100 ms`** em `MTP5` / **`-300 ms`** em `n=1` | **`0.00%`** |
| **V6-6 (P2 — 128K/192K/256K Zero-Disk-Read)** | `read=91–120 MiB` em `128K/192K` | Corrigir evicção das camadas não-hybrid em `128K/192K` e otimizar distribuição de slots VRAM/GTT para contextos longos. | `128K PP 241 -> 280+ t/s`, `128K–256K TG +3–6 t/s` | **`0.00%`** |

---

### 4.5 Apostas Ousadas / Moonshots Arquiteturais (Não Se Limitar a Ganhos Incrementais!)
> **Diretriz explícita do usuário:** não se acomodar em micro-otimizações nem parar ao encostar nos `40 t/s` — usar a Fase 0 para abrir caminho para **saltos estruturais reais** que aproveitem a RX 590 perto do limite físico em todos os contextos!

1. **Draft-on-GPU Zero-Roundtrip Speculative Loop (`ctx_dft` 100% na GPU):**
   - Hoje cada passo do draft (`5–7×` por verify!) faz roundtrip CPU -> build/submit Vulkan -> `vkWaitForFences` -> D2H de `384 KiB` de logits -> amostragem CPU -> próximo token.
   - **Aposta ousada:** rodar a cadeia de `k` passos do `blk.40` com **argmax/top-1 + threshold `p_min` direto em compute shader na GPU** (transferindo `8 bytes` ou encadeando os passos com 1 único sync/fence por ciclo MTP), atacando de uma vez a maior fatia dos `~475 ms` de Host+Sync!
2. **Super-Kernel `BK=256` Multi-Coluna Zero-Spill (`Q4_K / Q5_K / Q6_K` em Wave64 LDS):**
   - Hoje `LM Head n=6` cai de `194.7 GB/s -> 54.8 GB/s` (**`3.5×` abaixo da banda real da placa!**).
   - **Aposta ousada:** escrever kernel GCN/Polaris10 sob medida (decodificação cooperativa de 1 superblock `256` elems por wave em LDS/VGPR + multiplicação imediata pelas `n=2..8` colunas sem spill) para devolver `150–190 GB/s` em `n=3..6` — ganho imediato em **todos** os contextos (`32K -> 256K`)!
3. **Grammar Lazy / Bypass Fast-Path para Reabilitar `--backend-sampling` em Agentes:**
   - Hoje o OpenCode envia JSON tool schemas -> `llama-server` desliga `--backend-sampling` em **`99.3%` dos turns** (`136/137`), pagando D2H de `993 KB` + sampler CPU mesmo nos `95%` do texto que são `<reasoning>` ou resposta livre fora de `<tool_call>`!
   - **Aposta ousada:** criar fast-path no `llama-server` / `common_sampler` que mantenha **GPU backend sampling ativo** fora dos blocos restritos pela grammar (ou faça filtro top-K na GPU antes de validar na grammar), eliminando o imposto agêntico no OpenCode.
4. **Adaptive MTP Depth + Overlap Assíncrono (PCIe × VRAM):**
   - **MTP Adaptativo por Entropia:** quando o modelo está em `<reasoning>` (alta entropia), cortar draft cedo se `p_top1` cair, evitando desperdiçar steps; quando está em código/estruturado (alta confiança), esticar `k=7..8` para voar acima de `65–75 t/s`!
   - **Overlap real PCIe × GPU:** sobrepor prefetch/evict do MoE cache (ou cópias assíncronas em queue transfer) enquanto `attention` / `LM Head` executam na VRAM.
5. **Empurrar o `128K` para perto de `40/40` Zero-Sync (Quebrar a Barreira das 7 Camadas Faltantes):**
   - Hoje o `128K` fica em `33/40` zero-sync (perdendo ~5–9 t/s vs `64K`) porque `VRAM + GTT` aperta com o KV de `128K`.
   - **Aposta ousada:** auditar todos os buffers de VRAM/GTT no `128K` (compute scratch, KV padding, duplicações, `blk.40` KV, `QSA` sparse KV ou compactação lossless/near-lossless que passe no Quality Gate) para tentar espremer **`37–40/40` camadas zero-sync no `128K`** — se couber, o `128K` dá um salto imediato pro patamar de velocidade do `64K`!
6. **Cache de Grafos Multi-Batch (`n=1..8`) + `--cache-ram` Inteligente:**
   - Zerar os `5.321` `graph reallocs` por sessão (`136` por turn!) e eliminar os re-prefills de `50s` quando o OpenCode dispara chamadas auxiliares (título/compaction).

---

## 5. Estrela-Guia & Metas Alvo da Polaris Quasar v6 (Sujeitas à Recalibração na Fase 0)

> **ESTRELA-GUIA (NORTH STAR) DA V6 — USO REAL EM PIOR CENÁRIO:**
> Alcançar **`~40+ t/s` de média bruta real mesmo no pior cenário agêntico** (`64K` contexto cheio, `high effort` com `<reasoning>` denso `mean_len 2.5–3.5`, grammar de tools ativa no OpenCode), com **efeito cascata automático** levantando `32K` (`45+ t/s` reais), `128K` (`35–40+ t/s` reais) e `192K–256K`.
> **Regra de ambição:** `40 t/s` no pior cenário é o **piso desejado, NÃO um teto** — se uma arquitetura ousada permitir ir muito além (`45–50+ t/s` reais / `75–85+ t/s` pico) preservando **`0.0000%` Δ PPL**, ir com força total!

| Perfil (`OPT_V1`, RX 590 8 GB) | v4 | v5 (Atual) | **Meta Realista v6** | **Meta Audaciosa v6** | % Teto Efetivo na v6 |
|---|---:|---:|---:|---:|---:|
| **64K Real Pior Cenário (`high effort` + tools)** | — | `~30.5 t/s` | **`38–42 t/s`** | **`44–50+ t/s`** | **Estrela-Guia!** |
| **128K Real Pior Cenário (`high effort` + tools)** | — | `~26.0 t/s` | **`34–38 t/s`** | **`40–44+ t/s`** *(se `38–40/40`)* | **Cascata P0!** |
| **32K Pico (`MTP5`)** | `51.89 t/s` | `55.54 t/s` | **`64–68 t/s`** | **`72–78+ t/s`** | **~58%–71%** |
| **32K Max (`MTP7`)** | — | `56.39 t/s` | **`67–72 t/s`** | **`76–85+ t/s`** | **~61%–77%** |
| **32K Steady (`MTP2`)** | `46.99 t/s` | `48.50 t/s` | **`54–58 t/s`** | **`60–65+ t/s`** | **~52%–63%** |
| **64K Diário Pico (`40/40`)** | `49.34 t/s` | `51.77 t/s` | **`59–63 t/s`** | **`66–74+ t/s`** | — |
| **128K Agêntico Pico** | `41.85 t/s` | `42.86 t/s` | **`48–52 t/s`** | **`55–62+ t/s`** | — |
| **256K Máximo Pico** | `28.88 t/s` | `32.22 t/s` | **`36–39 t/s`** | **`41–46+ t/s`** | — |
| **Prefill `1836t`** | `277.9 t/s` | `298.1 t/s` | **`340–360 t/s`** | **`375–400 t/s`** | **~81%–95%** |
| **Prefill `6238t` (`long4k`)** | `224.1 t/s` | `261.7 t/s` | **`300–320 t/s`** | **`335–360 t/s`** | — |
| **Prefill Contexto Cheio (`30–50K` KV)** | — | `~164 t/s` | **`205–230 t/s`** | **`240–270 t/s`** | — |
| **PPL Gate (`Q8/Q4` & `Q4/Q4`)** | `4.6932` / `4.7630` | `4.6932` / `4.7630` | **`4.6932` / `4.7630`** (`0.00%`) | **`4.6932` / `4.7630`** (`0.00%`) | Gate rígido |

---

## 6. Protocolo de Execução para a Próxima Sessão (Passo a Passo)

1. **Checklist inicial no servidor (`lucas@100.98.105.22`):**
   - Verificar se há `llama-server` live na porta `8080` e encerrar antes dos testes.
   - Ativar `sudo -n /usr/local/sbin/tiel-agentic-perf on` e checar `MCLK=2000 MHz` + temperatura GPU.
2. **Executar Fase 0 (Investigação Total — Pilares 0.1 a 0.4):**
   - Produzir um relatório quantitativo fechado com:
     - Quebra exata de 100% do Wall Time de **Prefill** e **Decode** (GPU vs cada componente de Host/CPU/Sync).
     - Contagem de `VGPR / SGPR / scratch_bytes / occupancy` dos 5 kernels quentes via RADV.
     - Taxa real de duplicação de experts (`unique / 48`) em `batch=6` (hot VRAM vs cold GTT).
     - Causa raiz do `read=91–120 MiB` em `128K/192K`.
   - Apresentar o diagnóstico + plano priorizado de Sprints V6 ao usuário (ou partir direto para o Sprint 1 se autorizado).
3. **Executar Sprints V6 com A/B rigoroso:**
   - Cada mudança atrás de flag `EMBER_*` para A/B isolado; descartar e remover imediatamente qualquer experimento que não entregue ganho líquido real ou quebre bit-exact/PPL.
4. **Validação Final & Entrega V6:**
   - Matriz completa `32K (MTP5/MTP7/MTP2)` + `64K (+full27k)` + `128K` + `192K` + `256K` + **2 PPL Gates (`4.6932` / `4.7630`)**.
   - Criar `~/qwen4-ember-lab/checkpoint-turbo-v6/` com `SHA256SUMS`, validar `git apply --check` sobre `0a59041a`, atualizar os 5 launchers, sincronizar repo local (`patches/`, `shaders/`, `launchers/`, `README.md`, `docs/QWEN4-TURBO-REPORT.md`), e verificar Tiel produção + modelos originais 100% intactos.
