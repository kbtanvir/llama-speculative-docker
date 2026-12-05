#!/bin/bash
set -e

MODELS_PATH="${MODELS_PATH:-/models}"
MODEL_NAME="${MODEL_NAME:-Qwen_Qwen3-30B-A3B}"
QUANT="${QUANT:-Q4_K_M}"
MODEL_FILE="${MODEL_FILE:-${MODEL_NAME}-${QUANT}.gguf}"
# An empty DRAFT_FILE turns speculative decoding off.
DRAFT_FILE="${DRAFT_FILE-Qwen_Qwen3-0.6B-Q8_0.gguf}"
LLAMA_SERVER="${LLAMA_SERVER:-/app/llama-server}"

require() {
    if [ ! -f "$1" ]; then
        echo "error: model file not found: $1 (see 'Download the models' in README.md)" >&2
        exit 1
    fi
}

require "$MODELS_PATH/$MODEL_FILE"

ARGS=(
    --host 0.0.0.0
    --port 8080
    -m "$MODELS_PATH/$MODEL_FILE"
    -ngl "${GPU_LAYERS:-99}"
    --n-cpu-moe "${NCMOE:-20}"
    --threads "${THREADS:-6}"
    --no-mmap
    --mlock
    --cache-type-k "${CACHE_K:-q8_0}"
    --cache-type-v "${CACHE_V:-f16}"
    -fa on
    -c "${CTX:-32768}"
    --parallel 1
    --batch-size "${BATCH:-2048}"
    --ubatch-size "${UBATCH:-512}"
    --cont-batching
)

if [ -n "$DRAFT_FILE" ]; then
    require "$MODELS_PATH/$DRAFT_FILE"
    ARGS+=(
        --model-draft "$MODELS_PATH/$DRAFT_FILE"
        --spec-draft-n-max "${DRAFT_MAX:-16}"
        --spec-draft-n-min "${DRAFT_MIN:-4}"
    )
fi

# extra raw flags, split on spaces
if [ -n "$EXTRA" ]; then
    read -r -a EXTRA_ARR <<< "$EXTRA"
    ARGS+=("${EXTRA_ARR[@]}")
fi

echo ">>> launching: llama-server ${ARGS[*]}"
exec "$LLAMA_SERVER" "${ARGS[@]}"
