#!/usr/bin/env bash
# Qwen4-35B-A3B Polaris Quasar v10 Launcher (192K) — Ora-2.6bpw default
# Overrides: MODEL, PLE, HOST, PORT, CTX, THREADS, MTP_DRAFT, MTP_PMIN,
#   GPU_MTP (default 1), KV_QUALITY=0|1, HYBRID_GTT=1|0, FUSE_SWIGLU=1|0,
#   KV_GTT (default -1), EXPDEC_MIN_N (default 9), EXPDEC_MAX_N (default 512),
#   DRAFT_VOCAB_MAP (default auto:65536), MTP_COST_MODEL (default 2),
#   SAM_DRAFT (default 1), SAM_ADAPTIVE (default 1), MULTI_GRAPH_CACHE (default 1),
#   MOE_WATERFILL (default 1), REASONING_BUDGET (default -1, e.g. 2400),
#   CACHE_RAM (default 2048 MiB), UB, CACHE_MIB, GTT_MIB, EXTRA_ARGS
set -euo pipefail

ROOT="${ROOT:-$HOME/qwen4-ember-lab}"
BIN_DIR="${BIN_DIR:-$ROOT/llama.cpp/build/bin}"
MODEL="${MODEL:-/mnt/windows-d/qwen4-ember-models/Ora-2.6bpw/Qwen4-35B-A3B-Ora-2.6bpw-00001-of-00002.gguf}"
PLE="${PLE:-/mnt/windows-d/qwen4-ember-models/ISTA-IQ3_XXS/ngram/Qwen4-35B-A3B-ngram-Q4_0.gguf}"
WARM_PROFILE="${WARM_PROFILE:-$ROOT/warm-profile-v10-ora.bin}"

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8080}"
CTX="${CTX:-196608}"
THREADS="${THREADS:-4}"
UB="${UB:-1024}"
MTP_DRAFT="${MTP_DRAFT:-6}"
MTP_PMIN="${MTP_PMIN:-0.5}"
ADAPTIVE_MTP="${ADAPTIVE_MTP:-1}"
SAM_DRAFT="${SAM_DRAFT:-1}"
SAM_ADAPTIVE="${SAM_ADAPTIVE:-1}"
MTP_COST_MODEL="${MTP_COST_MODEL:-2}"
MULTI_GRAPH_CACHE="${MULTI_GRAPH_CACHE:-1}"
MOE_WATERFILL="${MOE_WATERFILL:-1}"
MULTI_ADD="${MULTI_ADD:-1}"
HC_POST_FUSE="${HC_POST_FUSE:-1}"
PRESENCE_PENALTY="${PRESENCE_PENALTY:-0.35}"
REPEAT_LAST_N="${REPEAT_LAST_N:-256}"
REASONING_BUDGET="${REASONING_BUDGET:--1}"
DIRECT_SPARSE="${DIRECT_SPARSE:-1}"
LI_OPT="${LI_OPT:-1}"
GPU_MTP="${GPU_MTP:-1}"
KV_QUALITY="${KV_QUALITY:-0}"
HYBRID_GTT="${HYBRID_GTT:-1}"
FUSE_SWIGLU="${FUSE_SWIGLU:-1}"
HYBRID_PREFILL="${HYBRID_PREFILL:-1}"
DRAFT_VOCAB="${DRAFT_VOCAB:-65536}"
DRAFT_VOCAB_MAP="${DRAFT_VOCAB_MAP:-auto:65536}"
FAST_DRAFT_SAMPLE="${FAST_DRAFT_SAMPLE:-1}"
BACKEND_SAMPLING="${BACKEND_SAMPLING:-1}"
KV_GTT="${KV_GTT:--1}"
EXPDEC_MIN_N="${EXPDEC_MIN_N:-9}"
EXPDEC_MAX_N="${EXPDEC_MAX_N:-512}"
SPARSE_PREFILL="${SPARSE_PREFILL:-1}"
CACHE_RAM="${CACHE_RAM:-2048}"

if [[ "$KV_QUALITY" == "1" ]]; then
    CTK="q8_0"
    CTV="q4_0"
    CACHE_MIB="${CACHE_MIB:-3328}"
    GTT_MIB="${GTT_MIB:-5500}"
else
    CTK="q4_0"
    CTV="q4_0"
    CACHE_MIB="${CACHE_MIB:-3584}"
    GTT_MIB="${GTT_MIB:-5500}"
fi

for f in "$BIN_DIR/llama-server" "$MODEL" "$PLE"; do
    if [[ ! -r "$f" ]]; then
        echo "ERROR: required file missing or unreadable: $f" >&2
        exit 1
    fi
done

if command -v sudo >/dev/null 2>&1 && [[ -x /usr/local/sbin/tiel-agentic-perf ]]; then
    sudo -n /usr/local/sbin/tiel-agentic-perf on 2>/dev/null || echo "WARN: could not enable tiel-agentic-perf (continuing)" >&2
fi

export LD_LIBRARY_PATH="$BIN_DIR:${LD_LIBRARY_PATH:-}"
export EMBER_QSA_SHORT_SKIP=1
export TIEL_VK_GCN_MMID_NARROW=1
export GGML_VK_ALLOW_GRAPHICS_QUEUE=1
export GGML_VK_FA_GCN_OCCUPANCY_KB=18
export EMBER_VK_ASYNC_STAGING=1
export EMBER_VK_ASYNC_STAGING_MIB="${EMBER_VK_ASYNC_STAGING_MIB:-64}"
export EMBER_VK_HALFWAVE_K2=1
export EMBER_MOE_PREFETCH=1
export EMBER_MOE_SKIP_MTP=1
export EMBER_MOE_WARM_CACHE=1
export EMBER_MOE_WEIGHTED_SLOTS=1
export EMBER_VK_GTT_EXPERTS_MIB="$GTT_MIB"
export GGML_VK_ASYNC_USE_TRANSFER_QUEUE=1
export EMBER_MOE_HYBRID_GTT="$HYBRID_GTT"
export EMBER_MOE_HYBRID_PREFILL="$HYBRID_PREFILL"
export EMBER_MOE_HYBRID_MIN_CRF_RATIO="${EMBER_MOE_HYBRID_MIN_CRF_RATIO:-1.05}"
export EMBER_MOE_HYBRID_HALF_LIFE="${EMBER_MOE_HYBRID_HALF_LIFE:-64}"
export EMBER_MOE_HYBRID_MAX_SWAPS_PER_LAYER="${EMBER_MOE_HYBRID_MAX_SWAPS_PER_LAYER:-4}"
export EMBER_VK_FUSE_MMID_SWIGLU="$FUSE_SWIGLU"
export EMBER_VK_BK256_LDS="${EMBER_VK_BK256_LDS:-2}"
export EMBER_VK_BK256_Q5K_BM32="${EMBER_VK_BK256_Q5K_BM32:-1}"
export EMBER_VK_GCN_NARROW_MIN_N="${EMBER_VK_GCN_NARROW_MIN_N:-0}"
export EMBER_VK_FA_SPARSE_RATIO_DC="${EMBER_VK_FA_SPARSE_RATIO_DC:-2}"
export EMBER_VK_FA_SPARSE_RATIO_PF="${EMBER_VK_FA_SPARSE_RATIO_PF:-2}"
export EMBER_VK_FA_SPARSE_PREFILL="$SPARSE_PREFILL"
export EMBER_VK_KV_GTT="$KV_GTT"
export EMBER_VK_EXPDEC_MIN_N="$EXPDEC_MIN_N"
export EMBER_VK_EXPDEC_MAX_N="$EXPDEC_MAX_N"
export EMBER_MTP_DRAFT_VOCAB="$DRAFT_VOCAB"
if [[ -n "$DRAFT_VOCAB_MAP" && "$DRAFT_VOCAB_MAP" != "0" && "$DRAFT_VOCAB_MAP" != "off" ]]; then
    export EMBER_MTP_DRAFT_VOCAB_MAP="$DRAFT_VOCAB_MAP"
fi
export EMBER_FAST_DRAFT_SAMPLE="$FAST_DRAFT_SAMPLE"
export EMBER_DECODE_RESERVE_N="${EMBER_DECODE_RESERVE_N:-8}"
export EMBER_KV_PAD_LONG="${EMBER_KV_PAD_LONG:-1024}"
export EMBER_LAZY_GRAMMAR_BACKEND_SAMPLING="${EMBER_LAZY_GRAMMAR_BACKEND_SAMPLING:-1}"
export EMBER_QSA_DIRECT_SPARSE="$DIRECT_SPARSE"
export EMBER_VK_FA_DEQUANT_MAX_MIB="${EMBER_VK_FA_DEQUANT_MAX_MIB:-16}"
export EMBER_VK_LI_OPT="$LI_OPT"
export EMBER_ADAPTIVE_MTP="$ADAPTIVE_MTP"
export EMBER_GPU_PENALTIES_MTP="${EMBER_GPU_PENALTIES_MTP:-1}"
export EMBER_VK_BK256_MAX_N="${EMBER_VK_BK256_MAX_N:-32}"
export EMBER_SAM_DRAFT="$SAM_DRAFT"
export EMBER_SAM_ADAPTIVE="$SAM_ADAPTIVE"
export EMBER_MTP_COST_MODEL="$MTP_COST_MODEL"
export EMBER_MULTI_GRAPH_CACHE="$MULTI_GRAPH_CACHE"
export EMBER_MOE_WATERFILL="$MOE_WATERFILL"
export EMBER_MOE_WARM_PROFILE="$WARM_PROFILE"
export EMBER_VK_MULTI_ADD="$MULTI_ADD"
export EMBER_VK_HC_POST_FUSE="$HC_POST_FUSE"

OT_SPEC='token_embd\.weight=CPU,per_layer_token_embd\.weight=CPU'
if [[ "$GPU_MTP" == "1" ]]; then
    OT_SPEC='blk\.40\.ffn_.*_exps\.weight=Vulkan0,token_embd\.weight=CPU,per_layer_token_embd\.weight=CPU'
fi

EXTRA_CMD=()
if [[ "$BACKEND_SAMPLING" == "1" ]]; then
    EXTRA_CMD+=(--backend-sampling)
fi
if [[ "$REASONING_BUDGET" != "-1" ]]; then
    EXTRA_CMD+=(--reasoning-budget "$REASONING_BUDGET")
fi

echo "Starting Qwen4-35B-A3B Polaris Quasar v10 (192K) on http://$HOST:$PORT"
echo "  model=$(basename "$MODEL") | ctx=$CTX | kv=$CTK/$CTV (kv_gtt=$KV_GTT) | moe_cache=${CACHE_MIB}MiB | gtt=${GTT_MIB}MiB | cache_ram=${CACHE_RAM}MiB | vocab_map=$DRAFT_VOCAB_MAP | cost_model=$MTP_COST_MODEL | sam=$SAM_DRAFT/adaptive=$SAM_ADAPTIVE | mgraph=$MULTI_GRAPH_CACHE | waterfill=$MOE_WATERFILL | rbudget=$REASONING_BUDGET | pp=$PRESENCE_PENALTY/$REPEAT_LAST_N"

exec "$BIN_DIR/llama-server" \
    -m "$MODEL" \
    --ple "$PLE" \
    --host "$HOST" --port "$PORT" \
    -c "$CTX" \
    -ngl 99 \
    -ot "$OT_SPEC" \
    -cmoe --moe-cache-mib "$CACHE_MIB" \
    -fa on \
    -ctk "$CTK" -ctv "$CTV" \
    -t "$THREADS" -tb "$THREADS" \
    -ub "$UB" -b "$UB" \
    -np 1 \
    -lm auto \
    -lzm on \
    --poll 100 \
    --cache-ram "$CACHE_RAM" \
    --spec-type draft-mtp \
    --spec-draft-n-max "$MTP_DRAFT" \
    --spec-draft-p-min "$MTP_PMIN" \
    --spec-draft-type-k "$CTK" --spec-draft-type-v "$CTV" \
    --presence-penalty "$PRESENCE_PENALTY" \
    --repeat-last-n "$REPEAT_LAST_N" \
    --jinja \
    "${EXTRA_CMD[@]}" \
    ${EXTRA_ARGS:-} \
    "$@"
