#!/bin/bash
# Kroki notatnika sft_colab.ipynb w terminalu Colaba, dla trzech wariantów po kolei.
set -euo pipefail
export PATH="$PATH:/root/.local/bin"
D=/content/sft-teachers-final.jsonl
cd /content/anna-grep
until grep -q "^=== WSZYSTKO" /content/run.log; do sleep 10; done
BASE=$(uv run --group train python -c "from huggingface_hub import snapshot_download; from anna_grep.train.sft import HF_REPO, HF_REVISION; print(snapshot_download(HF_REPO, revision=HF_REVISION, allow_patterns=['*.json','*.jinja']))" | tail -1)
mkdir -p /content/out
train() { # nazwa epoki lr
  local O=/content/sft-$1
  rm -rf $O
  echo "=== START $1 $(date +%T)"
  uv run --group train python /content/sft_finish.py --data $D --out $O --epochs $2 --lr $3 2>&1 | tee /content/sft-$1.log
  test -f $O/adapter/adapter_config.json && test -f $O/sft.meta.json
  uv run --group train --with sentencepiece python /content/llama.cpp/convert_lora_to_gguf.py --base "$BASE" --outtype f16 --outfile $O/adapter.gguf $O/adapter > /content/conv-$1.log 2>&1
  uv run --group train python /content/fidelity.py $D $O/adapter $O/fidelity.json > /content/fid-$1.log 2>&1
  mkdir -p /content/out/$1
  cp $O/adapter.gguf $O/sft.meta.json $O/fidelity.json /content/sft-$1.log /content/out/$1/
  echo "=== GOTOWE $1 $(date +%T) $(sha256sum $O/adapter.gguf | cut -c1-16)"
}
train sft-v4-finish 1 2e-5
train sft-v4-finish-lr1e4 1 1e-4
echo "=== WSZYSTKO2"
