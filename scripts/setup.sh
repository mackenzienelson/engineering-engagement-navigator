#!/usr/bin/env bash
# One-time setup on macOS / Linux: venv, dependencies, vector index, model choice, .env. Safe to re-run.
# Usage (from anywhere):  bash scripts/setup.sh              # picks an Ollama model for this hardware
#                         bash scripts/setup.sh gemma3:27b   # or name the model yourself
set -e
cd "$(dirname "$0")/.."

[ -x .venv/bin/python ] || python3 -m venv .venv
py=.venv/bin/python
$py -m pip install --quiet -r requirements-dev.txt
[ -f vector_db/active_index.json ] || $py -m navigator.vector_search index
$py -m navigator.answer --selfcheck
[ -f .env ] || cp .env.example .env

has_gpu=0
command -v nvidia-smi >/dev/null 2>&1 && has_gpu=1
# Apple silicon with >= 16 GB of memory handles the 12B model.
if [ "$(uname -s)" = Darwin ] && [ "$(uname -m)" = arm64 ] && [ "$(sysctl -n hw.memsize)" -ge 17179869184 ]; then
  has_gpu=1
fi

if command -v ollama >/dev/null 2>&1; then
  if ! grep -q '^NAVIGATOR_LLM_MODEL=' .env; then
    if [ -n "$1" ]; then model=$1; elif [ $has_gpu = 1 ]; then model=gemma3:12b; else model=gemma3:4b; fi
    echo "Ollama found. Pulling $model (GPU-class machine: $has_gpu)..."
    ollama pull "$model"
    printf '\nNAVIGATOR_LLM_BASE=http://127.0.0.1:11434/v1\nNAVIGATOR_LLM_KEY=ollama\nNAVIGATOR_LLM_MODEL=%s\n' "$model" >> .env
    [ $has_gpu = 1 ] || echo "No GPU: gemma3:4b runs on CPU at ~15-25 s per answer."
  fi
elif ! grep -q '^NVIDIA_API_KEY=.' .env; then
  echo "No Ollama found. Install it from https://ollama.com and re-run, or put a free key from"
  echo "https://build.nvidia.com into .env as NVIDIA_API_KEY=..."
fi

echo
echo "Setup done. Start the app with:"
echo "    .venv/bin/python -m navigator.server"
echo "then open http://localhost:8008"
