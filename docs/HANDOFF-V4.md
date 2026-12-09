# Polaris Quasar — Handoff Técnico para v4

> **Propósito:** Documento de retomada exata para continuar a otimização de **Qwen4-35B-A3B ISTA GSQ-RCO IQ3_XXS** na **AMD Radeon RX 590 8 GB (Polaris/gfx803) + i7-7700 + 16 GB DDR4 (CachyOS Linux)** a partir do estado validado da **v3**, rumo à **v4 (meta: `50–55+ t/s` TG em 32K/64K, `44–46 t/s` steady em `MTP2`, e `280–300+ t/s` prefill, preservando qualidade e contextos `32K–256K`)**.

---

## 1. Estado Atual Consolidado (Baseline da v4 = Polaris Quasar v3)

- **Repositório GitHub público:** `https://github.com/Haz4rdovisk/polaris-quasar` (branch `main`, commit inicial `541de77`, espelhado localmente no workspace Windows `C:\Users\Pc_Lu\.Dev-projects\Qwen4-35b-a3b`).
- **Base upstream no servidor Linux (`~/qwen4-ember-lab/llama.cpp`):** `ggml-org/llama.cpp` commit `0a59041a37667478c8dd35f5b37ed264455372ef` com patch completo em `patches/polaris-quasar.patch` (validado com `git apply --check`).
- **Checkpoints imutáveis no servidor (todos com `SHA256SUMS`):**
  - `~/qwen4-ember-lab/checkpoint-turbo-v1/`
  - `~/qwen4-ember-lab/checkpoint-turbo-v2/`
  - `~/qwen4-ember-lab/checkpoint-turbo-v3/` *(referência atual — sempre validar contra ela)*
- **Invariantes obrigatórios (NUNCA quebrar):**
  1. **Preservar produção Tiel 100% intacta:** `~/bin/tiel-agentic`, `~/llama.cpp`, `~/models/Tiel`.
  2. **Preservar modelos originais intactos:** `/mnt/windows-d/qwen4-ember-models/ISTA-IQ3_XXS/` (GGUF original `14,47 GiB` e PLE BF16 `38,15 GiB`).
  3. **Contexto útil mínimo:** `>= 32K` (suportar `32K / 64K / 128K / 192K / 256K`).
  4. **Gate de qualidade obrigatório:** toda alteração não-lossless deve ser medida com `llama-perplexity` (`-c 512 --chunks 8` em `ember/benchmarks/corpus/ppl_qwen4.txt`) e hashes de saída determinísticos (`temperature=0, seed=42`).
  5. **Performance clocks:** garantir `sudo -n /usr/local/sbin/tiel-agentic-perf on` (`MCLK=2000 MHz`, CPU `governor=performance`, `epp=performance`).

### Notas de Ambiente & Acesso Remoto
- Shell remoto padrão é **`fish`**; shell local Windows é **PowerShell 5.1** (sem `&&` ou `||`).
- Sempre executar scripts bash remotos via stdin sanitizado: `(@' ... '@) | ssh <host> "tr -d '\r' | bash -s"` ou `python3 -`.
- Nunca usar pipe binário (`ssh | tar`) pelo PowerShell 5.1 (corrompe bytes); usar `scp` com `.tar.gz`.
- Arquivos ativos de modelo v3:
  - Modelo cirúrgico Btrfs (`OPT_V1`, `13,69 GiB`): `~/models/Qwen4-ISTA-OPT/Qwen4-35B-A3B-ISTA-OPT-00001-of-00002.gguf`
  - PLE Q4_0 (`10,73 GiB`, `Δ PPL = +0,12%`): `/mnt/windows-d/qwen4-ember-models/ISTA-IQ3_XXS/ngram/Qwen4-35B-A3B-ngram-Q4_0.gguf`
  - Espaço livre aproximado: `/` (Btrfs) `~5,6 GiB` livres; `/mnt/windows-d` (NTFS) `~66 GiB` livres.

---

## 2. Limites Físicos Medidos do Hardware

- **GPU:** AMD Radeon RX 590 8 GB (Polaris10 / gfx803, 36 CUs, Wave64, `256 GB/s` VRAM teórico, L2 `2 MB`, `device->subgroup_clustered == true` com hardware DPP para clusters 16/32).
- **VRAM real:** `7,75 GiB` heap0; **teto seguro em RADV = `<= 7,45 GiB`**. Passar de `~7,55 GiB` causa spillover RADV para GTT/RAM e thrashing catastrófico.
- **GTT / TTM kernel limit:** `/sys/module/ttm/parameters/pages_limit = 2040480` = **`7.970,6 MiB` (`7,78 GiB`)** (`50%` da RAM de `15,57 GiB`). Submissões que somem `GTT slabs + async staging + spillover > 7.970 MiB` falham com `radv/amdgpu: Not enough memory for command submission` (`ErrorDeviceLost`).
- **PCIe 3.0 x16 DMA medido:**
  - Native `Vulkan_Host` GTT (`HOST_VISIBLE | HOST_COHERENT | HOST_CACHED`, `AMDGPU_GEM_CREATE_VM_ALWAYS_VALID`): **`10,45 GB/s` zero-copy**, latência **`0,165 ms/submit`** (testado até `6,5–7,0 GiB` em slabs de `512 MiB`).
  - Staging ring (`memcpy` + DMA): **`5,53 GB/s`**.
- **Arquitetura do modelo (`qwen4exp`):**
  - 40 camadas trunk (`10` Full-Attn com QSA Lightning Indexer `top_k=2048` + `30` Gated DeltaNet SSM) + 1 camada MTP (`blk.40`, `Q4_K`, `432 MiB`).
  - `256` experts/camada, `8` ativos (`k=8`), vocab `248.320`, Hyper-Connections (`4` streams), PLE (`qwen4exp.ple.layers=[1]`, `16` heads, dim `128`).
  - Footprint de experts das 40 camadas trunk (`il = 0..39`): **`11.548 MiB` (`11,28 GiB`)** em mixed-quant (`30× IQ3_S, 4× IQ2_S, 3× IQ3_XXS, 1× IQ2_XXS, 1× IQ2_XS, 1× IQ1_M`).

---

## 3. Benchmarks & Hashes de Referência (v3)

| Perfil (v3) | Contexto | KV | MTP (`p_min`) | Cache / GTT (MiB) | `1836t` PP | `1836t` TG | `6238t` PP | `6238t` TG | VRAM Pico |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| Baseline 32K original | 32K | Q8/Q8 | 2 (`0`) | 4096 / 0 | 207,87 | 20,74 | 150,14 | 18,11 | ~7,3 GiB |
| **v3 — 32K Pico (`blk.40` GPU)** | 32K | Q4/Q4 | 5 (`0.5`) | 4544 / 6656 | 244,01 | **48,58** | 214,98 | 29,06 | 7,38 GiB |
| **v3 — 32K `MTP7` (`blk.40` GPU)** | 32K | Q4/Q4 | 7 (`0.5`) | 4544 / 6656 | **265,17** | 48,21 | 202,53 | 25,47 | 7,39 GiB |
| **v3 — 32K Steady (`blk.40` GPU)** | 32K | Q4/Q4 | 2 (`0`) | 4544 / 6656 | 242,46 | 41,32 | **215,11** | **31,92** | 7,38 GiB |
| **v3 — 64K Diário (`blk.40` GPU)** | 64K | Q4/Q4 | 5 (`0.5`) | 4160 / 7000 | 263,31 | **47,31** | 212,56 | 27,91 | 7,39 GiB |
| **v3 — 64K Prompt Real `27.053t`** | 64K | Q4/Q4 | 5 (`0.5`) | 4160 / 7000 | **179,37** | 22,99 | — | — | 7,47 GiB |
| **v3 — 128K (`blk.40` GPU)** | 128K | Q4/Q4 | 5 (`0.5`) | 3200 / 6656 | 214,85 | **34,95** | 187,97 | 24,77 | 7,40 GiB |
| **v3 — 192K Safe** | 192K | Q4/Q4 | 5 (`0.5`) | 2816 / 6144 | 211,69 | **32,28** | 180,22 | 22,21 | 6,76 GiB |
| **v3 — 256K Max** | 256K | Q4/Q4 | 5 (`0.5`) | 2176 / 5120 | 186,00 | **24,18** | 170,49 | 19,11 | 7,34 GiB |

- **Hashes determinísticos de referência (`KV Q4/Q4`, `temperature=0, seed=42`):**
  - `mix-warm (32t)`: `01bd38d36ba8fbd2`
  - `mix-meas (128t)`: `0f71ce7a738e936c`
  - `long4k-meas (128t, MTP2)`: `85f3aeba3d573e7d`
  - `full27k-meas (128t)`: `a30d859cb04c61ce`
- **PPL de referência (`-c 512 --chunks 8`, `ppl_qwen4.txt`):**
  - Original + PLE BF16 + KV Q8/Q8: `4,6087`
  - `OPT_V1` + PLE Q4_0 + KV Q8/Q4: `4,6932` (`+1,83%`)
  - `OPT_V1` + PLE Q4_0 + KV Q4/Q4: `4,7630` (`+3,35%`)

---

## 4. Anatomia Exata dos Milissegundos Restantes na v3

Com `GGML_VK_PERF_LOGGER=1` na v3 (`32K`, `MTP2`, `128` tokens):
- **Tempo de parede v3 (`MTP2`):** `24,20 ms/tok` (`41,32 t/s`) | **`MTP5 (p_min=0.5)`:** `20,58 ms/tok` (`48,58 t/s`)
- **Tempo puro de GPU (`MTP2`):** **`15,60 ms/tok` (`64,1 t/s` teto teórico)** across ~`1.934` submits (`~45` submits/passo!)
- **Overhead fora da GPU (`MTP2`):** **`~8,60 ms/tok`**:
  - `~2,5 ms/tok`: **40 syncs CPU↔GPU por passo** (o `llama_moe_cache` sincroniza a GPU em CADA uma das 40 camadas para ler `topk` na CPU, rodar `plan()` e subir misses).
  - `~2,5–3,0 ms/tok`: **PCIe DMA + staging `memcpy`** dos ~13% misses (`~40%` dos experts ainda ficam em mmap fora dos `6,5–7,0 GiB` de GTT).
  - `~2,0–2,5 ms/tok`: **Overhead CPU** (`draft-mtp` controle/sync, PLE lookup, `token_embd`, `llama_moe_cache::plan()`, submissão Vulkan).

### Top Ops GPU Pós-v3 (`128 tokens`, `MTP2`, `1.996 ms` total = `15,60 ms/tok`)
| Op / Shape | Total (128t) | `ms/tok` | Chamadas | Observação para v4 |
|---|---:|---:|---:|---|
| `MUL_MAT_VEC q4_K m=248320 n=1 k=2048` | `127,1 ms` | `0,99` | `87×` | `output.weight` no draft MTP (`2×/step`, `5×` no MTP5) |
| `MUL_MAT_ID iq3_s m=512 k=2048` | `111,0 ms` | `0,87` | `1462×` | `ffn_gate` + `ffn_up` (2 dispatches separados!) |
| `MUL_MAT_VEC q4_K m=260 n=3 k=8192` | `94,3 ms` | `0,74` | `3526×` | `hc_down_inject` — **apenas `44 GB/s` (17% da RX 590!)** |
| `MUL_MAT_VEC q4_K m=248320 n=3 k=2048` | `91,6 ms` | `0,72` | `43×` | `output.weight` no target (`2,13 ms/call` vs `1,46 ms` em `n=1`) |
| `MUL_MAT_VEC q5_K m=12288 n=3 k=2048` | `88,4 ms` | `0,69` | `602×` | `attn_qkv_gate` (`14` camadas) |
| `MUL_MAT_VEC iq4_xs m=12288 n=3 k=2048` | `82,3 ms` | `0,64` | `430×` | `attn_qkv_gate` (`10` camadas; ainda `1,6×` mais lento que `q4_K`) |
| `MUL_MAT_VEC q4_K m=8192 n=3 k=256` | `73,3 ms` | `0,57` | `3526×` | `hc_*_up` (já caiu `1,90×` com quarter-wave!) |
| `MUL_MAT_ID iq3_s m=2048 k=512` | `58,9 ms` | `0,46` | `731×` | `ffn_down` (já caiu `2,46×` com quarter-wave!) |
| `MUL_MAT_VEC q5_K m=2048 n=3 k=4096` | `52,3 ms` | `0,41` | `860×` | `ssm_out` |
| `MUL_MAT_VEC q4_K m=512 n=3 k=2048` | `51,9 ms` | `0,41` | `3612×` | `shexp` |
| `MUL_MAT_VEC f32 m=256 n=3 k=2048` | `42,6 ms` | `0,33` | `1763×` | roteadores F32 (`ffn_gate_inp`) |

---

## 5. Armadilhas Já Provadas (NÃO Perder Tempo Repetindo!)

1. **`VK_EXT_external_memory_host` (`userptr`):** BOs `userptr` não são `VM_ALWAYS_VALID`; o kernel AMDGPU roda `hmm_range_fault()` em cada `vkQueueSubmit` (`~17 ms/submit`, derrubando TG para `1,4 t/s`). **Usar exclusivamente slabs nativos `Vulkan_Host` GTT (`ggml_backend_dev_host_buffer_type`).**
2. **`EMBER_VK_GROUPED_MMVID_IQ=1`:** Mais lento na Polaris tanto em `batch=3` (`25,8` vs `28,3 t/s`) quanto em `batch=8` (`37,6` vs `48,2 t/s`) por custo de `count_experts` + barreiras vs reuso natural na L2 de 2 MB da RX 590.
3. **`EMBER_MOE_TOP_K <= 7`:** `k=7 edge=2` sobe PPL para `4,8258` (+4,71%) e colapsa aceitação MTP de `97,7%` para `49,6%`. **Sempre manter `k=8`.**
4. **`IQ4_XS` com `rm_kq=4`:** Regrediu `+0,75 ms/tok` (`82 -> 152 ms`). Manter `rm_iq=8` em `IQ4_XS`.
5. **`Q4_K` com `NUM_ROWS=1` em `m=260, k=8192`:** Sem ganho (`94,3 -> 93,6 ms`), pois quadruplica leituras de `B`.
6. **Requantizar `attn/ssm` para `Q4_K` (`OPT_V3A`):** Subiu PPL de `4,6932 -> 4,7917` (`+2,1%`, rejeitado).
7. **Ordem e formato de `-ot` vs `-cmoe`:** `llama.cpp` usa *first-match-wins* e descarta flags `-ot` repetidas (`DEPRECATED: only last value will be used`). Passar **um único `-ot` separado por vírgula antes de `-cmoe`**: `-ot 'blk\.40\.ffn_.*_exps\.weight=Vulkan0,token_embd\.weight=CPU,per_layer_token_embd\.weight=CPU'`.
8. **Rodar GGUF grande em NTFS (`/mnt/windows-d`):** Causa thrashing pesado no `ntfs3`. Modelos de inferência precisam estar no Btrfs nativo (`~/models/`).
9. **`--cache-ram` padrão (`8192 MiB`) em 16 GB de RAM:** Em sessões longas (`33K+` tokens) seguidas de troca de chat, o prompt-cache RAM salva checkpoints de gigabytes e joga `3+ GiB` de experts no `zram` swap, derrubando a velocidade para `6–11 t/s`. Usar **`--cache-ram 0`** nos launchers (o KV ativo da sessão atual já fica 100% na VRAM em `slot 0` com `f_keep=1.000`).

---

## 6. Plano de Ataque para a Polaris Quasar v4

### Frente V4-1 (Santo Graal — Potencial `+4 a +7 t/s`, `52–56+ t/s` pico / `45–47 t/s` steady): **Zero-Sync Disjoint `VRAM + GTT` Hybrid `MUL_MAT_ID`**

**Insight fundamental de capacidade (a conta fecha em 100%!):**
- Total de experts das 40 camadas trunk: **`11.548 MiB`** (`11,28 GiB`).
- Em **32K**: **`4.544 MiB` VRAM** + **`7.000 MiB` GTT `VM_ALWAYS_VALID`** = **`11.544 MiB` (99,97% de TODOS os experts das 40 camadas!)**.
- Hoje há **duplicação** (os `4,5 GiB` em VRAM são cópias dos experts que também estão nos `7,0 GiB` GTT ou em mmap) **e** o `llama_moe_cache` dá **40 syncs CPU↔GPU por passo**!

**Abordagem técnica:**
1. **Particionamento disjunto `Hot (VRAM)` + `Cold (GTT)` sem duplicação:**
   - Para cada camada `il = 0..39`, os `N_hot` experts mais frequentes (ex.: `~96–104` de `256` em 32K, escolhidos por frequência offline/online ou aquecimento inicial) moram em **VRAM** (`bank_vram`); os `256 - N_hot` restantes moram **exclusivamente em slabs nativos `Vulkan_Host` GTT (`bank_gtt`, `VM_ALWAYS_VALID`)** — liberando as páginas mmap originais via `MADV_DONTNEED`.
   - Em **32K/64K**, **100% dos experts de todas as 40 camadas ficam endereçáveis pela GPU sem nenhum mmap fallback!**
2. **Shader `MUL_MAT_ID` Híbrido (2 bindings: `data_a_vram` + `data_a_gtt` + `slot_map` na GPU):**
   - `slot_map[e]` na GPU guarda:
     - `>= 0`: índice no banco **VRAM** (`data_a_vram`)
     - `< 0`: `~slot` = índice no banco **GTT** (`data_a_gtt`), lido direto pela GPU via PCIe 3.0 x16 (`~10,5 GB/s` — para ~13% de misses, `~25 MiB/tok / 10,5 GB/s = 2,4 ms/tok`, **com ZERO `memcpy`, ZERO staging, ZERO comando de cópia e ZERO sync CPU↔GPU!**).
   - **Resultado:** O grafo inteiro das 40 camadas roda em **1 ÚNICO `vkQueueSubmit`** em vez de **45 submits/passo**!
   - Elimina de uma vez: **`~2,5 ms/tok` (40 syncs CPU↔GPU) + `~1,0 ms/tok` (CPU `plan()` + staging/transfer queue overhead)**!
3. **Promoção assíncrona periódica (opcional, a cada 32–64 tokens):**
   - Em vez de atualizar o LRU em cada camada de cada token, acumula contadores atômicos de acesso (`atomicAdd(expert_hits[il][e], 1)`) na GPU e, entre requisições (ou a cada 64 tokens), faz swap em batch de experts frios↔quentes entre VRAM e GTT.
   - Em `128K/192K/256K` (onde `VRAM + GTT < 11,5 GiB`), cai de volta automaticamente no modo v3 (ou cobre as camadas mais pesadas com GTT direto).

> **Dica de implementação:** Em `ggml-vulkan`, verificar `VK_KHR_buffer_device_address` na RX 590 RADV (`vulkaninfo | grep bufferDeviceAddress` — RADV Polaris suporta!) ou usar 2 storage buffers por dispatch (`binding 0` = VRAM bank, `binding 6` = GTT bank, `slot_map` no `binding 5` ou via `data_ids` com bit de sinal `slot < 0`!). Usar **bit de sinal em `data_ids` + 1 binding extra (`data_a_cold`)** é super limpo e compatível com o `ggml_vk` existente!

---

### Frente V4-2 (Compute puro GPU — `-1,0 a -1,5 ms/tok`, `0,00%` Δ PPL): **Fusão `ffn_gate + ffn_up + SwiGLU` e Otimização de `hc_*` (`3.526` dispatches!)**

1. **Fusão `gate + up + SwiGLU` em `MUL_MAT_ID` (`iq3_s`, `111,0 ms` = `0,87 ms/tok`):**
   - Hoje `ffn_gate_exps` e `ffn_up_exps` rodam em 2 dispatches separados + `GLU` (`SILU * MUL`) em um 3º dispatch (`~120` dispatches extras por passo).
   - Fundir `gate` e `up` em um único dispatch `MUL_MAT_ID_GATE_UP_SWIGLU` lê a ativação `x` uma única vez na L1, elimina o buffer intermediário e economiza ~`0,4–0,6 ms/tok` + 80 lançamentos/passo.
2. **Investigar `hc_*` (`167,6 ms` = `1,31 ms/tok` em 7.052 dispatches!):**
   - Por que `MUL_MAT_VEC q4_K m=8192 n=3 k=256` (`73,3 ms`) e `m=260 n=3 k=8192` (`94,3 ms`) rodam **3.526 vezes cada** em 128 tokens (`82×` por passo = `2×` por camada × 41 camadas)?
   - `m=260, k=8192` ainda roda a só **`44 GB/s` (17% da RX 590!)** porque `65` WGs × `64` threads subutilizam as 36 CUs.
   - **Testar Split-K=2 ou `WG=128` (`2` waves/WG, `rm_kq=2` -> `130` WGs = `7,2` waves/CU)** com redução híbrida leve (apenas 2 waves -> 1 soma em shared mem, sem loop logarítmico!), ou **quantizar `hc_down_inject` (`46,8 MiB`) para `Q4_0`** se `q4_0` tiver maior ocupação na Polaris (testar PPL!).
   - Verificar em `src/models/qwen4exp.cpp` se há operações redundantes nos 4 streams Hyper-Connections que podem ser fundidas (`DSV4_HC_PRE/POST`).

---

### Frente V4-3 (MTP Draft & Vocab Head — `-0,5 a -1,2 ms/tok`): **`output.weight` & `blk.40`**

1. **`blk.40` cirúrgico `Q4_K -> Q3_K` (LITERAL `0,0000%` Δ PPL no modelo alvo!):**
   - Já validado que `blk.40` em `Q3_K` manteve **`100,0%` de aceitação (`105/105`, `mean_len = 6,00`)** com `p_min=0.5`, economizando **`+102 MiB` de VRAM** (`432 -> 330 MiB`) e `-24%` de banda no draft.
   - Aplicar **somente** `--rule 'blk\.40\.ffn_(gate|up|down)_exps\.weight=q3_K'` sobre `OPT_V1` (SEM mexer em `attn/ssm`!), mantendo o PPL idêntico a `OPT_V1` (`4,6932` Q8/Q4) e devolvendo `+102 MiB` ao cache VRAM em `32K/64K/128K`!
2. **`output.weight` (`218,7 ms` = `1,71 ms/tok` — #1 op isolada da GPU!):**
   - Investigar por que `n=3` (`2,13 ms/call`) é `1,46×` mais lento que `n=1` (`1,46 ms/call`) em `mul_mat_vec_q4_k.comp` para `m=248320, k=2048` (em `MTP5`, `n=6` é ainda mais caro!).
   - Testar pipeline especializado para `output.weight` (`m >= 65536`): `NUM_ROWS=2` com `NUM_COLS=3..6` (reduz `temp[NUM_COLS][NUM_ROWS]` pela metade -> evita VGPR spilling em `n=3..6`!).
   - **Ideia avançada (0% perda de qualidade no alvo):** se o draft MTP só usa `output.weight` para propor tokens (verificados 100% pelo alvo!), manter um **`output_draft.weight` em `Q2_K`/`IQ2_S` (`~135 MiB`)** ou testar `output.weight` em **`IQ4_XS`/`Q4_0`** (ou `Q3_K` com **imatrix**!) — `output.weight` em `Q4_0` é ~`10%` mais rápido de dequantizar que `Q4_K` em GCN (sem unpack de escalas 6-bit).

---

### Frente V4-4 (Otimizar `IQ4_XS` sem perder PPL — `-0,4 ms/tok`):
- `OPT_V1` ainda tem `368 MiB` de `IQ4_XS` (`attn_qkv_gate`, `attn_q`, `ssm_out`) que gastam `~130 ms` (`1,0 ms/tok`), sendo `1,6×` mais lentos que `Q4_K` na Polaris.
- **Ideia limpa (0% perda de qualidade — na verdade MAIOR precisão!):** converter **APENAS** os 20 tensores `IQ4_XS` (`4,25 bpw`) -> **`Q4_K` (`4,50 bpw`)** (custa só `+21 MiB` VRAM, **NÃO** rebaixa `Q5_K`/`Q6_K`, portanto **Δ PPL ~ `0,00%`**!) -> economiza **`~0,35–0,45 ms/tok`** direto na GPU!
- Testar junto com `blk.40 -> Q3_K` (`+102 MiB` VRAM): saldo líquido = **`+81 MiB` de VRAM livre + `-0,45 ms/tok` na GPU + `~0,00%` Δ PPL!**

---

### Frente V4-5 (Prefill `280–300+ t/s` & Contextos Longos `64K–256K`):
- Ajustar `UB=2048` com `CACHE_MIB` calibrado (`4096` em 64K para manter `VRAM <= 7,45 GiB` sem spillover).
- Investigar `GATED_DELTA_NET` / `FLASH_ATTN_EXT` em prefill de `27K+` tokens (`179,37 t/s` atual -> ver profile `GGML_VK_PERF_LOGGER=1` de prefill!).
- Em `128K/192K/256K`, testar se `blk.40` em `Q3_K` (`330 MiB`) ou `Q2_K` (`252 MiB`) permite ligar `GPU_MTP=1` até em **192K**!

---

## 7. Checklist de Retomada (Primeiros Passos da Sessão v4)

1. Conferir perf clocks e nenhum processo sobrando:
   - `sudo -n /usr/local/sbin/tiel-agentic-perf on`
   - `pgrep -a llama-server` (deve estar vazio)
   - `cd ~/qwen4-ember-lab/checkpoint-turbo-v3 && sha256sum -c SHA256SUMS`
2. **Quick Win #1 (5 min, 0% risco de PPL):** testar **`OPT_V4_LOSSLESS`** = `OPT_V1` + somente `blk.40 -> Q3_K` (`+102 MiB` VRAM) + somente `IQ4_XS -> Q4_K` (`-21 MiB` VRAM, `+0,25 bpw` mais precisão!). Validar PPL (`-c 512 --chunks 8`) — esperado `<= 4,69` e **`> 50,0 t/s` já no primeiro passo!**
3. **Quick Win #2 (15 min, 0% risco de PPL):** especializar `mul_mat_vec_q4_k` para `output.weight` (`m >= 65536`, `NUM_ROWS=2` em `n >= 3`) + `m=260, k=8192` (`WG=128`, `rm=2` sem loop logarítmico).
4. **Projeto Principal v4 (o grande salto para `53–56+ t/s`):** prototipar **Frente V4-1 (Hybrid Hot-VRAM + Cold-GTT Zero-Sync `MUL_MAT_ID`)**, começando com um microbenchmark de leitura direta de `Vulkan_Host` GTT dentro de `mul_mat_vec_iq3_s.comp` para confirmar banda PCIe de leitura direta pelo shader na RX 590 (~`9–11 GB/s`), antes de integrar o `slot_map` com bit de sinal no `llama-moe-cache.cpp`!
