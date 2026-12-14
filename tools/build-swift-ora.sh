#!/usr/bin/env bash
# Operation Swift-Ora 2.6bpw — Phase 2 Reproducible Surgical Build Pipeline
# Preserves Ora-2.6bpw and all Polaris Quasar production checkpoints 100% untouched.
#
# Usage:
#   MODE=direct-gsq  ./tools/build-swift-ora.sh   # 11.94 GB (+67.98 MiB), 100% GSQ-RCO calibrated Swift attn (ZERO requant!)
#   MODE=exact-ora   ./tools/build-swift-ora.sh   # 11.87 GB (+0.00 MiB), 36 GSQ direct + 64 single-step BF16->Ora types
#   DRY_RUN=1        ./tools/build-swift-ora.sh   # Print full plan & exact size without writing output
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODE="${MODE:-direct-gsq}"
TIER="${TIER:-IQ2_S}"
DRY_RUN="${DRY_RUN:-0}"

BASE_ORA="${BASE_ORA:-/mnt/windows-d/qwen4-ember-models/Ora-2.6bpw/Qwen4-35B-A3B-Ora-2.6bpw-00001-of-00002.gguf}"
OUT_DIR="${OUT_DIR:-/mnt/windows-d/qwen4-ember-models/Swift-Ora-2.6bpw-exp}"
TOOL="${TOOL:-$SCRIPT_DIR/gguf-surgical-quant}"
FETCHER="${FETCHER:-$SCRIPT_DIR/fetch-swift-donor.py}"
IMATRIX="${IMATRIX:-}"

# Verified Phase 1 regex matching EXACTLY the 100 Swift-modified GGUF attention tensors (blk.0..39)
SWIFT_100_REGEX='^blk\.([0-9]|[1-3][0-9])\.(attn_qkv_gate|ssm_out|attn_q|attn_k|attn_v|attn_output)\.weight$'

if [[ ! -r "$BASE_ORA" ]]; then
    echo "ERROR: Base Ora-2.6bpw model not readable at: $BASE_ORA" >&2
    echo "       If on CachyOS, ensure /mnt/windows-d (/dev/sdb1) is mounted first." >&2
    exit 1
fi
if [[ ! -x "$TOOL" ]]; then
    echo "ERROR: Surgical quant binary missing or not executable: $TOOL" >&2
    exit 1
fi

mkdir -p "$OUT_DIR"

DONOR_GSQ="$OUT_DIR/Swift-attn-100-GSQ-${TIER}.gguf"
if [[ ! -r "$DONOR_GSQ" ]]; then
    echo "==> Fetching compact Swift GSQ-RCO-${TIER} 100-tensor donor (~775 MB instead of 13.4 GB)..."
    python3 "$FETCHER" --mode gsq --tier "$TIER" --out "$DONOR_GSQ"
fi

EXTRA_FLAGS=()
if [[ "$DRY_RUN" == "1" ]]; then
    EXTRA_FLAGS+=(--dry-run)
fi
if [[ -n "$IMATRIX" ]]; then
    EXTRA_FLAGS+=(--imatrix "$IMATRIX")
fi

if [[ "$MODE" == "direct-gsq" ]]; then
    OUT_GGUF="$OUT_DIR/Swift-Qwen4-35B-A3B-Ora-2.6bpw-GSQ-${TIER}-direct-00001-of-00002.gguf"
    MANIFEST="$OUT_DIR/Swift-Ora-GSQ-${TIER}-direct.manifest.tsv"
    echo "==> Running streaming surgical transplant (MODE=direct-gsq, ZERO requantization)..."
    "$TOOL" "$BASE_ORA" "$OUT_GGUF" \
        --donor "$DONOR_GSQ" \
        --transplant "$SWIFT_100_REGEX" \
        --policy direct \
        --set-kv "general.name=Swift-Qwen4-35B-A3B-Ora-2.6bpw-GSQ-${TIER}-exp" \
        --set-kv "swift_ora.mode=direct-gsq-${TIER}" \
        --manifest "$MANIFEST" \
        "${EXTRA_FLAGS[@]}"

    if [[ "$DRY_RUN" != "1" ]]; then
        echo "==> Independent post-write SHA-256 verification (811 Ora + 100 Swift)..."
        "$TOOL" --verify "$BASE_ORA" "$OUT_GGUF" \
            --donor "$DONOR_GSQ" \
            --transplant "$SWIFT_100_REGEX"
    fi

elif [[ "$MODE" == "exact-ora" ]]; then
    DONOR_BF16="$OUT_DIR/Swift-attn-100-BF16.gguf"
    if [[ ! -r "$DONOR_BF16" ]]; then
        echo "==> Fetching compact Swift BF16 100-tensor donor (2.56 GB instead of 71.8 GB)..."
        python3 "$FETCHER" --mode bf16 --out "$DONOR_BF16"
    fi
    OUT_GGUF="$OUT_DIR/Swift-Qwen4-35B-A3B-Ora-2.6bpw-exact-00001-of-00002.gguf"
    MANIFEST="$OUT_DIR/Swift-Ora-exact.manifest.tsv"
    echo "==> Running streaming surgical transplant (MODE=exact-ora: 36 GSQ direct + 64 single-step BF16->Ora)..."
    "$TOOL" "$BASE_ORA" "$OUT_GGUF" \
        --donor "$DONOR_GSQ" \
        --donor-bf16 "$DONOR_BF16" \
        --transplant "$SWIFT_100_REGEX" \
        --policy match-base \
        --set-kv "general.name=Swift-Qwen4-35B-A3B-Ora-2.6bpw-exact-exp" \
        --set-kv "swift_ora.mode=hybrid-gsq-bf16-exact-ora" \
        --manifest "$MANIFEST" \
        "${EXTRA_FLAGS[@]}"

    if [[ "$DRY_RUN" != "1" ]]; then
        echo "==> Independent post-write SHA-256 verification (811 Ora + 36 GSQ direct + 64 BF16->Ora)..."
        "$TOOL" --verify "$BASE_ORA" "$OUT_GGUF" \
            --donor "$DONOR_GSQ" \
            --transplant "$SWIFT_100_REGEX"
    fi
else
    echo "ERROR: Unknown MODE=$MODE (expected direct-gsq or exact-ora)" >&2
    exit 1
fi
