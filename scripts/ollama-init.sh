#!/bin/sh
set -eu

EMBEDDING_MODEL=${EMBEDDING_MODEL:-bge-m3}
LLM_MODEL=${LLM_MODEL:-qwen3:1.7b}
LLM_MODELFILE=${LLM_MODELFILE:-}

if ! ollama show "$EMBEDDING_MODEL" >/dev/null 2>&1; then
    ollama pull "$EMBEDDING_MODEL"
fi

if ollama show "$LLM_MODEL" >/dev/null 2>&1; then
    exit 0
fi

if [ -z "$LLM_MODELFILE" ]; then
    ollama pull "$LLM_MODEL"
    exit 0
fi

if [ ! -f "$LLM_MODELFILE" ]; then
    echo "Local LLM Modelfile not found: $LLM_MODELFILE" >&2
    exit 1
fi

model_directory=$(dirname "$LLM_MODELFILE")
model_file=$(basename "$LLM_MODELFILE")
(cd "$model_directory" && ollama create "$LLM_MODEL" -f "$model_file")
