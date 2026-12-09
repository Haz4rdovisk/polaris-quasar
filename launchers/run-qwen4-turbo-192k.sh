#!/usr/bin/env bash
set -euo pipefail

# Qwen4-35B-A3B Polaris Quasar v5 Launcher (192K)
# OpenAI-compatible API via llama-server (RX 590 8GB + i7-7700 + 16GB DDR4)
# Override any option via env vars:
#   HOST, PORT, MTP_DRAFT (default 5), MTP_PMIN (default 0.5),
#   GPU_MTP (default 0), KV_QUALITY=0|1, HYBRID_GTT=1|0, FUSE_SWIGLU=1|0,
#   UB, CACHE_MIB, GTT_MIB, EXTRA_ARGS

LAB="$HOME/qwen4-ember-lab"
BIN_DIR="${BIN_DIR:-$LAB/llama.cpp/build/bin}"
MODEL="${MODEL:-$HOME/models/Qwen4-ISTA-OPT/Qwen4-35B-A3B-ISTA-OPT-00001-of-00002.gguf}"
PLE="${PLE:-/mnt/windows-d/qwen4-ember-models/ISTA-IQ3_XXS/ngram/Qwen4-35B-A3B-ngram-Q4_0.gguf}"

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8080}"
CTX="${CTX:-196608}"
UB="${UB:-1024}"
THREADS="${THREADS:-4}"
MTP_DRAFT="${MTP_DRAFT:-5}"
MTP_PMIN="${MTP_PMIN:-0.5}"
GPU_MTP="${GPU_MTP:-0}"
KV_QUALITY="${KV_QUALITY:-0}"
HYBRID_GTT="${HYBRID_GTT:-1}"
FUSE_SWIGLU="${FUSE_SWIGLU:-1}"
HYBRID_PREFILL="${HYBRID_PREFILL:-1}"
DRAFT_VOCAB="${DRAFT_VOCAB:-98304}"
FAST_DRAFT_SAMPLE="${FAST_DRAFT_SAMPLE:-1}"
BACKEND_SAMPLING="${BACKEND_SAMPLING:-1}"

if [[ "$KV_QUALITY" == "1" ]]; then
    CTK="q8_0"
    CTV="q4_0"
    CACHE_MIB="${CACHE_MIB:-2304}"
    GTT_MIB="${GTT_MIB:-5632}"
else
    CTK="q4_0"
    CTV="q4_0"
    CACHE_MIB="${CACHE_MIB:-2688}"
    GTT_MIB="${GTT_MIB:-5632}"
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
export EMBER_VK_FUSE_MMID_SWIGLU="$FUSE_SWIGLU"
export EMBER_MOE_HYBRID_PREFILL="$HYBRID_PREFILL"
export EMBER_MTP_DRAFT_VOCAB="$DRAFT_VOCAB"
export EMBER_FAST_DRAFT_SAMPLE="$FAST_DRAFT_SAMPLE"

OT_SPEC='token_embd\.weight=CPU,per_layer_token_embd\.weight=CPU'
if [[ "$GPU_MTP" == "1" ]]; then
    OT_SPEC='blk\.40\.ffn_.*_exps\.weight=Vulkan0,token_embd\.weight=CPU,per_layer_token_embd\.weight=CPU'
fi

echo "Starting Qwen4-35B-A3B Polaris Quasar v5 (192K) on http://$HOST:$PORT"
echo "  ctx=$CTX | kv=$CTK/$CTV | moe_cache=${CACHE_MIB}MiB | gtt_hybrid=${GTT_MIB}MiB (hybrid=$HYBRID_GTT, swiglu=$FUSE_SWIGLU, hybrid_pf=$HYBRID_PREFILL, draft_vocab=$DRAFT_VOCAB) | gpu_mtp=$GPU_MTP | ub=$UB | mtp=$MTP_DRAFT (p_min=$MTP_PMIN)"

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
    --cache-ram 0 \
    --spec-type draft-mtp \
    --spec-draft-n-max "$MTP_DRAFT" \
    --spec-draft-p-min "$MTP_PMIN" \
    --spec-draft-type-k "$CTK" --spec-draft-type-v "$CTV" \
    --jinja \
    $([[ "$BACKEND_SAMPLING" == "1" ]] && echo "--backend-sampling") \
    ${EXTRA_ARGS:-} \
    "$@"
