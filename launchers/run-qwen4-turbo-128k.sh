#!/usr/bin/env bash
# Qwen4-35B-A3B Polaris Quasar v12 Launcher (128K) — Ora-3.5bpw-OPT 40/40 Zero-Sync
# Default: Ora-3.5bpw-OPT (99.6% BF16, 40/40 Zero-Sync w/ 9.5G GTT) + Q8_0 Vision (0 MiB VRAM CPU) + OceanZ DFlash2 MXFP4 (n_max=3, Tree-GDN=1) + SAM (n_max=7, burst=7) + Native Vulkan NVFP4 KV
# Overrides: MODEL, PLE, MMPROJ, VISION=1|0, MMPROJ_OFFLOAD=0|1, IMAGE_MIN_TOKENS (default 1024), DRAFT_MODEL, SPEC_MODE=dflash2|mtp, KV_MODE=nvfp4|q4_0, KV_QUALITY=0|1,
#   DFLASH2_N_MAX (default 3), SAM_N_MAX (default 7), DFLASH2_SAMPLING=greedy|probabilistic,
#   DFLASH2_TEMP_SCALE (default 1.00), DFLASH2_COST_MODEL (default 1), DFLASH2_VOCAB_MAP (default 0),
#   SAM_DRAFT (default 1), SAM_ADAPTIVE (default 1), SESSION_SAM (default 1), REPO_SAM_DIR (default ""),
#   SPEC_LOSSY_TAU (default 0.85; 0 = 100% lossless), REASONING_BUDGET (default -1),
#   HOST, PORT, CTX, THREADS, UB, CACHE_MIB, GTT_MIB, KV_GTT, CACHE_RAM, EXTRA_ARGS
set -euo pipefail

ROOT="${ROOT:-$HOME/qwen4-ember-lab}"
BIN_DIR="${BIN_DIR:-$ROOT/llama.cpp/build/bin}"
MODEL="${MODEL:-/mnt/windows-d/qwen4-ember-models/Ora-3.5bpw-OPT/Qwen4-35B-A3B-Ora-3.5bpw-OPT-00001-of-00002.gguf}"
MMPROJ="${MMPROJ:-/mnt/windows-d/qwen4-ember-models/Swift-Ora-2.6bpw-exp/mmproj-Qwen4-35B-A3B-Q8_0.gguf}"
VISION="${VISION:-1}"
MMPROJ_OFFLOAD="${MMPROJ_OFFLOAD:-0}"
IMAGE_MIN_TOKENS="${IMAGE_MIN_TOKENS:-1024}"
PLE="${PLE:-/mnt/windows-d/qwen4-ember-models/ISTA-IQ3_XXS/ngram/Qwen4-35B-A3B-ngram-Q4_0.gguf}"
DRAFT_MODEL="${DRAFT_MODEL:-/mnt/windows-d/qwen4-ember-models/dflash2-arena/oceanz-DFlash2-MXFP4.gguf}"
WARM_PROFILE="${WARM_PROFILE:-$ROOT/warm-profile-v12-ora35.bin}"

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8080}"
CTX="${CTX:-131072}"
THREADS="${THREADS:-4}"
UB="${UB:-1024}"

SPEC_MODE="${SPEC_MODE:-dflash2}"
DFLASH2_N_MAX="${DFLASH2_N_MAX:-3}"
SAM_N_MAX="${SAM_N_MAX:-7}"
DFLASH2_UB="${DFLASH2_UB:-64}"
DFLASH2_SAMPLING="${DFLASH2_SAMPLING:-greedy}"
DFLASH2_TEMP_SCALE="${DFLASH2_TEMP_SCALE:-1.00}"
DFLASH2_COST_MODEL="${DFLASH2_COST_MODEL:-1}"
DFLASH2_VOCAB_MAP="${DFLASH2_VOCAB_MAP:-0}"

MTP_DRAFT="${MTP_DRAFT:-6}"
MTP_PMIN="${MTP_PMIN:-0.5}"
ADAPTIVE_MTP="${ADAPTIVE_MTP:-1}"
MTP_COST_MODEL="${MTP_COST_MODEL:-3}"
GPU_MTP="${GPU_MTP:-1}"

SAM_DRAFT="${SAM_DRAFT:-1}"
SAM_ADAPTIVE="${SAM_ADAPTIVE:-1}"
SESSION_SAM="${SESSION_SAM:-1}"
SAM_GRAMMAR_MASK="${SAM_GRAMMAR_MASK:-1}"
SAM_BURST_N="${SAM_BURST_N:-7}"
REPO_SAM_DIR="${REPO_SAM_DIR:-}"
REPO_SAM_MAX_TOK="${REPO_SAM_MAX_TOK:-524288}"
SPEC_LOSSY_TAU="${SPEC_LOSSY_TAU:-0.85}"
TREE_GDN="${TREE_GDN:-1}"
TREE_THRESH="${TREE_THRESH:-0.68}"
TREE_MIN_ALT_P="${TREE_MIN_ALT_P:-0.18}"
TREE_SWAP="${TREE_SWAP:-1}"
TREE_SWAP_RATIO="${TREE_SWAP_RATIO:-1.04}"

MULTI_GRAPH_CACHE="${MULTI_GRAPH_CACHE:-1}"
MOE_WATERFILL="${MOE_WATERFILL:-1}"
MULTI_ADD="${MULTI_ADD:-1}"
HC_POST_FUSE="${HC_POST_FUSE:-1}"
TEMP="${TEMP:-0.6}"
PRESENCE_PENALTY="${PRESENCE_PENALTY:-0.35}"
REPEAT_LAST_N="${REPEAT_LAST_N:-256}"
REASONING_BUDGET="${REASONING_BUDGET:--1}"
DIRECT_SPARSE="${DIRECT_SPARSE:-1}"
LI_OPT="${LI_OPT:-1}"
KV_MODE="${KV_MODE:-nvfp4}"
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
if [[ -z "${CACHE_RAM:-}" ]]; then
    if [[ "$VISION" == "1" && "$MMPROJ_OFFLOAD" == "0" ]]; then
        CACHE_RAM="1536"
    else
        CACHE_RAM="4096"
    fi
fi

if [[ "$SPEC_MODE" == "dflash2" && ! -r "$DRAFT_MODEL" ]]; then
    echo "WARN: DFlash2 draft model missing ($DRAFT_MODEL), falling back to SPEC_MODE=mtp" >&2
    SPEC_MODE="mtp"
fi

if [[ "$KV_QUALITY" == "1" ]]; then
    CTK="q8_0"
    CTV="q4_0"
    CACHE_MIB="${CACHE_MIB:-4288}"
    GTT_MIB="${GTT_MIB:-7296}"
elif [[ "$KV_MODE" == "q4_0" ]]; then
    CTK="q4_0"
    CTV="q4_0"
    CACHE_MIB="${CACHE_MIB:-4672}"
    GTT_MIB="${GTT_MIB:-6912}"
else
    CTK="nvfp4"
    CTV="nvfp4"
    CACHE_MIB="${CACHE_MIB:-4672}"
    GTT_MIB="${GTT_MIB:-6912}"
fi

if [[ "$SPEC_MODE" == "mtp" && -z "${CACHE_MIB_OVERRIDE:-}" ]]; then
    # Reserve headroom for blk.40 (~475 MiB vs DFlash2 210 MiB)
    CACHE_MIB=$(( CACHE_MIB - 448 ))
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
export EMBER_SAM_BURST_N="$SAM_BURST_N"
export EMBER_SESSION_SAM="$SESSION_SAM"
export EMBER_SAM_GRAMMAR_MASK="$SAM_GRAMMAR_MASK"
if [[ -n "$REPO_SAM_DIR" ]]; then
    export EMBER_REPO_SAM_DIR="$REPO_SAM_DIR"
    export EMBER_REPO_SAM_MAX_TOK="$REPO_SAM_MAX_TOK"
fi
export EMBER_DFLASH2_ATTN_TAP=1
export EMBER_DFLASH2_N_MAX="$DFLASH2_N_MAX"
export EMBER_DFLASH2_COST_MODEL="$DFLASH2_COST_MODEL"
export EMBER_DFLASH2_ESCAPE="${DFLASH2_ESCAPE:-1}"
export EMBER_DFLASH2_PENALTY_SYNC=1
export EMBER_DFLASH2_GRAMMAR_MASK=1
export EMBER_DFLASH2_DRAFT_TEMP_SCALE="$DFLASH2_TEMP_SCALE"
export EMBER_DFLASH2_VOCAB_MAP="$DFLASH2_VOCAB_MAP"
export EMBER_MTP_COST_MODEL="$MTP_COST_MODEL"
export EMBER_SPEC_LOSSY_TAU="$SPEC_LOSSY_TAU"
export EMBER_TREE_GDN="$TREE_GDN"
export EMBER_TREE_THRESH="$TREE_THRESH"
export EMBER_TREE_MIN_ALT_P="$TREE_MIN_ALT_P"
export EMBER_TREE_SWAP="$TREE_SWAP"
export EMBER_TREE_SWAP_RATIO="$TREE_SWAP_RATIO"
export EMBER_MULTI_GRAPH_CACHE="$MULTI_GRAPH_CACHE"
export EMBER_MOE_WATERFILL="$MOE_WATERFILL"
export EMBER_MOE_WARM_PROFILE="$WARM_PROFILE"
export EMBER_VK_MULTI_ADD="$MULTI_ADD"
export EMBER_VK_HC_POST_FUSE="$HC_POST_FUSE"

OT_SPEC='token_embd\.weight=CPU,per_layer_token_embd\.weight=CPU'
SPEC_ARGS=()
if [[ "$SPEC_MODE" == "dflash2" ]]; then
    SPEC_ARGS=(
        --spec-type draft-dflash2
        -md "$DRAFT_MODEL"
        -ngld 99
        -ctkd f16 -ctvd f16
        --spec-draft-n-ubatch "$DFLASH2_UB"
        --spec-draft-n-max "$SAM_N_MAX"
        --spec-draft-n-min 1
        --spec-draft-p-min 0
    )
    if [[ "$DFLASH2_SAMPLING" == "probabilistic" ]]; then
        SPEC_ARGS+=(--spec-draft-sampling probabilistic)
    fi
else
    if [[ "$GPU_MTP" == "1" ]]; then
        OT_SPEC='blk\.40\.ffn_.*_exps\.weight=Vulkan0,token_embd\.weight=CPU,per_layer_token_embd\.weight=CPU'
    fi
    SPEC_ARGS=(
        --spec-type draft-mtp
        --spec-draft-n-max "$MTP_DRAFT"
        --spec-draft-p-min "$MTP_PMIN"
        --spec-draft-type-k "$CTK" --spec-draft-type-v "$CTV"
    )
fi

EXTRA_CMD=()
VISION_STATUS="off"
if [[ "$VISION" == "1" && -r "$MMPROJ" ]]; then
    EXTRA_CMD+=(--mmproj "$MMPROJ")
    if [[ "$MMPROJ_OFFLOAD" == "0" ]]; then
        EXTRA_CMD+=(--no-mmproj-offload)
        VISION_STATUS="q8_0(cpu/0VRAM)"
    else
        VISION_STATUS="q8_0(gpu)"
    fi
    if [[ "$IMAGE_MIN_TOKENS" != "0" ]]; then
        EXTRA_CMD+=(--image-min-tokens "$IMAGE_MIN_TOKENS")
        VISION_STATUS="${VISION_STATUS}[min=${IMAGE_MIN_TOKENS}]"
    fi
elif [[ "$VISION" == "1" ]]; then
    echo "WARN: Vision mmproj missing ($MMPROJ), starting text-only" >&2
fi
if [[ "$BACKEND_SAMPLING" == "1" ]]; then
    EXTRA_CMD+=(--backend-sampling)
fi
if [[ "$REASONING_BUDGET" != "-1" ]]; then
    EXTRA_CMD+=(--reasoning-budget "$REASONING_BUDGET")
fi

echo "Starting Qwen4-35B-A3B Polaris Quasar v12 (128K) on http://$HOST:$PORT"
echo "  model=$(basename "$MODEL") | vision=$VISION_STATUS | spec=$SPEC_MODE(df=$DFLASH2_N_MAX/sam=$SAM_N_MAX/$DFLASH2_SAMPLING) | ctx=$CTX | kv=$CTK/$CTV (kv_gtt=$KV_GTT) | moe_cache=${CACHE_MIB}MiB | gtt=${GTT_MIB}MiB | cache_ram=${CACHE_RAM}MiB | session_sam=$SESSION_SAM | repo_sam=${REPO_SAM_DIR:-off} | tau=$SPEC_LOSSY_TAU | tree=$TREE_GDN | temp=$TEMP | pp=$PRESENCE_PENALTY/$REPEAT_LAST_N"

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
    "${SPEC_ARGS[@]}" \
    --temp "$TEMP" \
    --presence-penalty "$PRESENCE_PENALTY" \
    --repeat-last-n "$REPEAT_LAST_N" \
    --jinja \
    "${EXTRA_CMD[@]}" \
    ${EXTRA_ARGS:-} \
    "$@"
