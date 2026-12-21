#!/bin/bash
set -uo pipefail
cd <scratchpad>/wt-nb
C="<repo>/eval/cache"
B=$HOME/.local/share/llama.cpp/build/bin
m() { # skrypt wariant
  echo "== $(date +%T) $1 $2"
  uv run python ../$1_run.py --system agent --split dev-tune --model minicpm5-2b-q4_k_s --llama-server $B/llama-server --llama-quantize $B/llama-quantize --work-dir "<repo>/eval/work" --lora "$C/$2/adapter.gguf" > ../$1-$2.log 2>&1
  echo "exit $? $(tail -1 ../$1-$2.log)"
}
for v in "$@"; do
  n=0; until [ -f "$C/$v/POBRANE" ]; do sleep 20; n=$((n+1)); [ $n -gt 540 ] && { echo "BRAK $v"; continue 2; }; done
  m heldout $v
  [ $v = sft-v2 ] || m devtune $v
done
