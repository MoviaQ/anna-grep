#!/bin/bash
# Kroki notatnika sft_colab.ipynb w terminalu Colaba, dla trzech wariantów po kolei.
set -euo pipefail
export PATH="$PATH:/root/.local/bin"
D=/content/sft-teachers-final.jsonl
gunzip -kf $D.gz
echo "ead1928e7a2674646a2977d687fb724cbdf7d7a9b9126854b1eede65c20606c4  $D" | sha256sum -c
pip -q install uv
rm -rf /content/anna-grep /content/llama.cpp
git clone -q https://github.com/MoviaQ/anna-grep /content/anna-grep
git clone -q https://github.com/ggml-org/llama.cpp /content/llama.cpp
(cd /content/llama.cpp && git checkout -q 6e782a1)
cd /content/anna-grep
git checkout -q c512c9c && git log --oneline -1
uv sync -q --group train
uv run --group train python -m anna_grep.train.sft --data $D --out /content/sft-dry --dry-run 2>&1 | tee /content/dry.log
grep -q 179876 /content/dry.log || { echo "ZLE LICZBY DRY-RUN"; exit 1; }
BASE=$(uv run --group train python -c "from huggingface_hub import snapshot_download; from anna_grep.train.sft import HF_REPO, HF_REVISION; print(snapshot_download(HF_REPO, revision=HF_REVISION, allow_patterns=['*.json','*.jinja']))" | tail -1)
mkdir -p /content/out
train() { # nazwa epoki lr
  local O=/content/sft-$1
  rm -rf $O
  echo "=== START $1 $(date +%T)"
  uv run --group train python -m anna_grep.train.sft --data $D --out $O --epochs $2 --lr $3 2>&1 | tee /content/sft-$1.log
  test -f $O/adapter/adapter_config.json && test -f $O/sft.meta.json
  uv run --group train --with sentencepiece python /content/llama.cpp/convert_lora_to_gguf.py --base "$BASE" --outtype f16 --outfile $O/adapter.gguf $O/adapter > /content/conv-$1.log 2>&1
  uv run --group train python /content/fidelity.py $D $O/adapter $O/fidelity.json > /content/fid-$1.log 2>&1
  mkdir -p /content/out/$1
  cp $O/adapter.gguf $O/sft.meta.json $O/fidelity.json /content/sft-$1.log /content/out/$1/
  echo "=== GOTOWE $1 $(date +%T) $(sha256sum $O/adapter.gguf | cut -c1-16)"
}
train sft-v3 1 2e-5
train sft-v3-lr1e4 1 1e-4
train sft-v3-ep3 3 2e-5
echo "=== WSZYSTKO"
