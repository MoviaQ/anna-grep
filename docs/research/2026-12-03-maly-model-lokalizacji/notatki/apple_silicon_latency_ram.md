# Apple Silicon latency and RAM for 0.5B-2B 4-bit models (multi-turn agent, long tool outputs)

Labels: [measured] = number printed in a source; [secondhand] = source's own claim, not reproduced; [estimate] = my arithmetic or extrapolation; [recalled] = from my background knowledge of model configs, not re-fetched this session. Research budget (about 14 tool calls) was exhausted before several gaps could be closed; see Gaps in each section.

## 1. Measured prefill/decode tokens per second (MLX vs llama.cpp) and end-to-end estimate

### Takeaway
No source gave a measured M2 Pro number for a 1-2B 4-bit model. Best anchor: Qwen3-1.7B 4-bit on M4 Pro with oMLX measured 1,455 prefill tok/s and 171 decode tok/s at 1k context. For M2 Pro, extrapolation gives roughly 600-1,400 prefill tok/s and ~90-130 decode tok/s. Four turns of 4k-16k fresh prefill cost roughly 16-64 s at 1,000 tok/s without prefix caching, but only the new tokens with caching.

### Cited Findings
- llama.cpp Apple Silicon thread (Llama 2 7B, Q4_0, llama-bench, commit 8e672ef), pp512 / tg128 t/s [measured, secondhand community table]: M1 8-GPU 117.96/14.15; M1 Pro 16-GPU 266.25/36.41; M1 Max 32-GPU 530.06/61.19; M2 10-GPU 179.57/21.91; **M2 Pro 16-GPU 294.24/37.87; M2 Pro 19-GPU 341.19/38.86**; M2 Max 38-GPU 671.31/65.95; M3 10-GPU 186.75/21.34; M3 Pro 18-GPU 341.67/30.74 (150 GB/s); M3 Max 40-GPU 759.70/66.31. Bandwidths in table: M1/M2/M3 base 68/100/100 GB/s, Pro 200 (M3 Pro 150), Max 400. Old (2023-era) commit; no small-model rows for M1-M3. — [llama.cpp discussion #4167](https://github.com/ggml-org/llama.cpp/discussions/4167)
- Qwen3-1.7B 4-bit, Apple M4 Pro 16-core GPU 24 GB, oMLX v0.3.8, macOS 26.3 [measured, community-submitted]: 1k context PP 1,455 tok/s, TG 170.8 tok/s, TTFT 704 ms, peak memory 1.7 GB; 4k context PP 1,524 tok/s, TG 129.0 tok/s, peak 2.2 GB. — [omlx.ai benchmark](https://omlx.ai/benchmarks/hux2lr1t)
- Decode throughput, Apple M4 Max 128 GB, 4-bit (Q4_K_M for GGUF), versions not stated [measured, paper by vllm-mlx author, so interested party]: Qwen3-0.6B mlx-lm 356.2 vs llama.cpp 281.5 tok/s; Llama-3.2-1B mlx-lm 347.1 vs llama.cpp 331.3; Llama-3.2-3B 167.5 vs 155.8; Qwen3-4B 128.9 vs 118.2. So mlx-lm is ~5-27% faster than llama.cpp on decode for 0.6B-1B models; the gap is smaller for 1B Llama. — [arXiv 2601.19139](https://arxiv.org/html/2601.19139)
- MLX vs MLC-LLM vs Ollama vs llama.cpp vs PyTorch MPS paper: MLX highest sustained generation throughput; MLC-LLM lower TTFT at moderate prompt sizes; tested on 76-GPU-core 192 GB machine (MLX v0.26, llama.cpp b5963). I did not read its tables. — [arXiv 2511.05502](https://arxiv.org/pdf/2511.05502)
- Estimated (not measured) M2 Pro 16 GB Qwen3-1.7B Q4_K_M: ~23.8 tok/s decode, TTFT 8,134 ms; this is a calculator-site estimate and looks far too pessimistic against the M4 Pro measurement. — [willitrunai.com](https://willitrunai.com/es/can-run/qwen-3-1.7b-on-m2-pro-16gb)
- Informal M1 Max 35B Q8 post found MLX slower than llama.cpp per request [secondhand, non-peer-reviewed]. — [dev.to](https://dev.to/sleepyquant/mlx-vs-llamacpp-on-m1-max-with-35b-q8-the-honest-benchmark-3496)

### Inferences
- [estimate] Decode is bandwidth-bound. Scaling the M4 Pro 1k-context figure (273 GB/s, my recollection of spec, not sourced) to M2 Pro (200 GB/s): 171 x 200/273 = ~125 tok/s. Cross-check from 7B Q4_0 table: M2 Pro 38 tok/s with ~3.8 GB weights; 1.7B 4-bit (~1.0-1.1 GB, unverified) gives an upper bound near 38 x 3.8/1.1 = ~130. Realistic range 90-130 tok/s; decode drops with context (M4 Pro: 171 at 1k, 129 at 4k, -25%), so expect ~70-100 at 8-16k.
- [estimate] Prefill is compute-bound. 7B/1.7B parameter ratio ~4 gives M2 Pro 19-GPU ~1,300-1,400 tok/s from 341 pp512; the 16-GPU variant ~1,150. Allow a haircut for MLX vs llama.cpp differences and for long-context attention cost: plan on 600-1,400 tok/s. M4 Pro showed prefill flat from 1k to 4k (1,455 to 1,524), so no strong slowdown to 4k; beyond that unmeasured.
- [estimate] End-to-end, 4 turns, no prefix cache, whole context re-prefilled with each turn at constant size (4 x 4k = 16k tokens; 4 x 16k = 64k tokens): at 600 / 1,000 / 1,400 tok/s that is 26.7 / 16 / 11.4 s for 16k, and 106.7 / 64 / 45.7 s for 64k. Add decode: a ~100-token JSON list at ~100 tok/s = ~1 s per turn, i.e. negligible beside prefill. With prefix cache and cumulative context growth (each turn adds only new tool output), the total prefill equals the total unique tokens (e.g. 4 x 4k = 16k fresh tokens = same 11-27 s the first time, but turn 2+ no longer re-pay earlier turns). The saving is only large if turns share a long prefix; if each turn reads brand-new 4k-16k outputs, prefill of those new tokens is unavoidable.

### Gaps
- No measured M2 Pro (or M1/M3 Pro) numbers for any 1-2B 4-bit model in mlx-lm or llama.cpp; no recent llama-bench small-model table found. A 10-minute local run of `mlx_lm.generate --verbose` and `llama-bench -m <gguf> -p 4096,16384 -n 128` would replace all estimates.
- Prefill at 8k-32k context for 1-2B models on any Apple chip: not found.
- mlx-lm version numbers for the cited benchmarks: not stated.

## 2. Prefix/prompt caching, KV-cache quantization, rotating caches, and KV memory at 16k-32k

### Takeaway
Both runtimes support reusing a cached prefix across turns (mlx-lm via a prompt_cache object or its server's LRU cache; llama-server via per-slot cache_prompt, on by default). KV memory for Qwen3-1.7B is 112 KiB/token fp16, i.e. 1.75 GiB at 16k and 3.5 GiB at 32k, which fits easily in 16 GB; 8-bit KV roughly halves it.

### Cited Findings
- mlx-lm: `mlx_lm.cache_prompt` saves a prefilled prompt to a .safetensors file for reuse with `--prompt-cache-file`; the Python API supports prompt caching for multi-turn dialogue and repeated context; `--max-kv-size n` enables a rotating fixed-size KV cache (smaller = less RAM, lower quality). — [mlx-lm README](https://raw.githubusercontent.com/ml-explore/mlx-lm/main/README.md)
- mlx-lm entry point is `make_prompt_cache`; `mlx_lm.chat` keeps history by passing `prompt_cache` to `stream_generate`; the server has an in-memory LRU prompt cache lost on restart; a PR for disk persistence (#1405) was closed, so unconfirmed whether it shipped. — [DeepWiki summary via search](https://deepwiki.com/ml-explore/mlx-lm/7.4-prompt-caching), [PR #1405](https://github.com/ml-explore/mlx-lm/pull/1405)
- mlx-lm server option `--prefill-step-size` (default 2048) sets prompt tokens processed per step. — [mlx-lm README](https://raw.githubusercontent.com/ml-explore/mlx-lm/main/README.md)
- llama-server: `cache_prompt` defaults to true and reuses the common prefix on the same slot; `id_slot` pins a request to a slot; without pinning, a short side request can evict the main conversation's cache; `--cache-ram` (PR #16391) adds a host-RAM prompt cache; `--cache-reuse` / `n_cache_reuse` does KV shifting for chunks (flag description only from a Q&A dataset, unverified). — [discussion #13606](https://github.com/ggml-org/llama.cpp/discussions/13606), [discussion #8947](https://github.com/ggml-org/llama.cpp/discussions/8947), [PR #16391](https://github.com/ggml-org/llama.cpp/pull/16391), [slot pinning doc](https://cdn.jsdelivr.net/npm/pi-reasoning-zip@0.7.1/docs/llama-cpp-slot-pinning.md)
- Reported savings: vllm-mlx prefix cache, Qwen3-4B, 512-token shared prefix: TTFT 245 ms to 42 ms (5.8x) [measured, vllm-mlx not mlx-lm]; multimodal Qwen3-VL-8B turn 2: 21.7 s to 1.15 s. — [arXiv 2601.19139](https://arxiv.org/html/2601.19139)
- Qwen3-1.7B config: 28 layers, 8 KV heads, 16 attention heads, head_dim 128, hidden 2048, tied embeddings, vocab 151,936. — [HF config.json](https://huggingface.co/Qwen/Qwen3-1.7B/raw/main/config.json)
- Measured peak memory Qwen3-1.7B 4-bit on oMLX: 1.7 GB at 1k and 2.2 GB at 4k context (delta 0.5 GB for +3,072 tokens). — [omlx.ai](https://omlx.ai/benchmarks/hux2lr1t)

### Inferences
- [estimate, formula] KV bytes/token = 2 (K,V) x layers x kv_heads x head_dim x bytes. Qwen3-1.7B: 2x28x8x128x2 = 114,688 B = 112 KiB/token. At 4k / 16k / 32k: 0.44 / 1.75 / 3.5 GiB fp16. 8-bit KV about half (plus small scale/bias overhead); 4-bit about a quarter. Qwen3-0.6B has the same layers/heads/head_dim per my recollection [recalled], so the same KV cost despite fewer weights.
- [estimate, recalled configs] Llama-3.2-1B (16 layers, 8 KV heads, head_dim 64): 32 KiB/token = 0.5 / 1.0 GiB at 16k / 32k. Qwen2.5-1.5B (28 layers, 2 KV heads, head_dim 128): 28 KiB/token = 0.44 / 0.88 GiB. These configs were not fetched; verify before use.
- Check against measurement: formula predicts +0.34 GiB for +3,072 tokens; oMLX measured +0.5 GB. Same order; the extra ~0.15 GB is plausibly prefill activation buffers (my interpretation, not stated by source). Projected peak at 16k: ~1.1 GB weights/runtime + 1.75 GB KV + prefill buffers = about 3.5-4 GB; at 32k about 5-6 GB. Well within 16 GB. Memory is not the binding constraint; prefill time is.
- Rotating cache (`--max-kv-size`) can cap RAM but drops early tokens, which hurts if the agent must re-read earlier tool output; not useful here at these sizes.

### Gaps
- Exact mlx-lm flags for quantized KV (`--kv-bits`, `--kv-group-size`, `--quantized-kv-start`) are not in the README content I fetched; I believe they exist in generate/server but did not confirm. DeepWiki page fetch returned HTTP 429.
- No measured peak RAM at 16k-32k for any 1-2B model.
- Whether mlx-lm server prefix-matches across requests with trimming of divergent tails: not verified.

## 3. Speculative decoding and decode accelerators for short JSON output

### Takeaway
Probably not worthwhile. With ~100-token outputs and thousands of prefill tokens per turn, decode is ~1 s versus 10-60 s of prefill; a draft model also adds memory and, uncached, can slow agent loops.

### Cited Findings
- llama.cpp supports draft-free speculative types (`--spec-type` ngram-simple, ngram-map-k, ngram-mod) and draft models. — [llama.cpp speculative.md](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/docs/speculative.md)
- A llama.cpp benchmark reported draft-model speedups up to 1.7x for code, JSON and tool calls, but uncached agent loops ran 6% slower; with prompt cache on, agent steps were 10% faster, mostly credited to the cache. — [Towards Data Science](https://towardsdatascience.com/speculative-decoding-makes-tool-calls-faster-agents-need-a-cache)
- Survey table lists n-gram lookup at roughly 1.5-2x for repetitive output. — [Hitchhiker's Guide to Agentic AI](https://arxiv.org/pdf/2606.24937)
- Speedup depends strongly on drafter latency. — [arXiv 2509.04474](https://arxiv.org/pdf/2509.04474)

### Inferences
- [estimate] Even a 1.7x decode speedup on 1 s of decode saves ~0.4 s per turn. Prompt-lookup/n-gram decoding is the only plausible fit if the JSON repeats file paths or symbols from the tool output (high acceptance), and costs no extra RAM; worth a try only after prefix caching is in place. A tiny model is already its own draft candidate, so a draft model gains little.

### Gaps
- No mlx-lm prompt-lookup or draft-model measurements for 0.5-2B targets; no MTP (multi-token prediction) data for tiny models found.

## 4. Cold start, load-on-demand, MCP server design

### Takeaway
Not found: no measured load times for ~1 GB models in MLX or llama.cpp were located. Design guidance below is inference only.

### Cited Findings
- mlx-lm: wiring memory needs macOS 15+; `sudo sysctl iogpu.wired_limit_mb=N` can raise the wired limit for large models (irrelevant for a ~1 GB model on 16 GB). — [mlx-lm README](https://raw.githubusercontent.com/ml-explore/mlx-lm/main/README.md)
- llama-server slot state can be saved/restored to disk (`--slot-save-path`), recommended as a workaround for cache eviction. — [slot pinning doc](https://cdn.jsdelivr.net/npm/pi-reasoning-zip@0.7.1/docs/llama-cpp-slot-pinning.md) (flag itself not confirmed in official docs)

### Inferences
- [estimate] A 1 GB model read from NVMe SSD is typically sub-second to a few seconds when files are in the OS page cache and a few seconds cold; unverified. llama.cpp mmaps GGUF by default [recalled], so a second load after unload is fast while the page cache holds the file; MLX loads safetensors via its own loader (mmap behaviour not verified).
- Design: run the MCP server as a thin process (no model import at startup); lazily spawn a worker (mlx or llama-server) on first call, keep it for N minutes of idle, then exit so memory returns to OS; persist the system-prompt prefix cache to disk (mlx_lm.cache_prompt file or llama slot save) so a re-spawn skips re-prefilling it. Measure cold and warm load locally (`time` plus first-token latency, with `sudo purge` to force cold).

### Gaps
- Cold-load seconds for MLX vs llama.cpp, mmap and page-cache effects: not found; must be measured locally.

## 5. Measuring peak memory honestly on macOS

### Takeaway
Use physical footprint, not RSS, and not `mx.get_peak_memory()` alone: MLX's peak counts active buffers only and misses the allocator's cached pool.

### Cited Findings
- RSS drops when macOS compresses or swaps dirty pages while footprint still counts them. — [dev.to, The RSS illusion](https://dev.to/alexey-pelykh/the-rss-illusion-63-gb-process-on-a-32-gb-machine-298n)
- Apple: footprint includes dirty, compressed and swapped pages, and on Apple silicon covers CPU and GPU objects; peak available via rusage `ri_lifetime_max_phys_footprint`. — [WWDC22 10106](https://developer.apple.com/videos/play/wwdc2022/10106?time=413)
- MLX issue #3896 (mlx 0.32.0, M5 Max 128 GB): `get_peak_memory()` 46,506 MB vs `footprint` 110 GB phys_footprint (~2.4x); a synthetic test showed peak 1.00 GB, cache 60.06 GB, OS footprint 60.19 GB; active+cache matches footprint within 0.14 GB; `mx.set_cache_limit(0)` gave footprint 1.14 GB; `mx.clear_cache()` did not reliably return memory. Closed, no maintainer reply seen; explanation is from a community commenter. — [MLX issue #3896 mirror](https://upd.dev/ml-explore/mlx/issues/3896)

### Inferences
- Recommended protocol: record `footprint -p <pid>` (peak via rusage lifetime max or sampling) plus `get_active_memory() + get_cache_memory()` in MLX; `/usr/bin/time -l` reports "maximum resident set size" and "peak memory footprint" on macOS [recalled, not fetched]; for a bounded footprint set `mx.set_cache_limit`. The oMLX 1.7 GB / 2.2 GB numbers are tool-reported and their method is not stated.

### Gaps
- vmmap usage and exact `/usr/bin/time -l` field semantics: not sourced.

## 6. Cross-platform: llama.cpp backends, x86 CPU latency, MLX portability

### Takeaway
MLX is Apple-focused (CUDA/CPU backends exist per my recollection, unverified); llama.cpp is the portable choice. On x86 laptop CPUs expect roughly 10-35 tok/s decode for 0.6-1B Q4 models.

### Cited Findings
- Intel i5-generation laptop, 12 GB, CPU only, Ollama, Q4_K_M [measured, blog]: Qwen3 0.6B ~34-36 tok/s; TinyLlama 1.1B ~25-28; Gemma 3 1B ~18.6; (Gemma 4 E2B ~9.9). — [It's FOSS](https://itsfoss.com/testing-local-llms-without-gpu)
- llama-bench gist, "llama 1B Q4_0" (1.10B params, possibly TinyLlama), 11 threads: tg128 ~34.85 tok/s [measured, hardware unclear]. — [gist](https://gist.github.com/guilt/22838671058100e05fec8c209947060f)
- Lenovo Yoga 730-15IKB, 7B Q4_0: tg128 5.64 t/s, pp512 16.29 t/s [measured, old laptop]. — [mgroeber.de](https://www.mgroeber.de/benchmarking-llamacpp-on-legacy-hardware-2.html)

### Inferences
- [estimate] x86 CPU prefill is much slower than Apple GPU (7B pp512 16 t/s on that old laptop vs 294-341 on M2 Pro); scaling by 4x for 1.7B gives ~65 t/s, so a 16k prefill would take minutes: prefix caching or short contexts are essential off Apple Silicon without a GPU.

### Gaps
- CPU-only prefill numbers for 1-2B on modern x86 laptops; ONNX Runtime comparisons; CUDA/Vulkan numbers: not found.

## 7. LoRA fine-tuning with MLX on 16 GB

### Takeaway
The official LORA.md gives no 16 GB figure; levers to cut memory are known, but no measured 0.5-2B numbers were found.

### Cited Findings
- mlx-lm LORA.md: `--batch-size` default 4 (lower to 2 or 1 saves memory; `--grad-accumulation-steps` keeps effective batch); `--num-layers` default 16 (8 or 4 reduces memory); `--grad-checkpoint` trades compute for memory; split long examples into shorter sequences; QLoRA by training on a quantized model; M1 Max 32 GB reached "about 250 tokens-per-second" on wikisql (Mistral-7B, batch 1, 4 layers). — [LORA.md](https://raw.githubusercontent.com/ml-explore/mlx-lm/main/mlx_lm/LORA.md)

### Inferences
- [estimate] A 0.5-2B 4-bit base with LoRA on 4-16 layers, batch size 1-2 and grad checkpointing is plausibly feasible in 16 GB; training speed should exceed the 7B figure by a few times, but nothing was measured. KV is not needed for training; activations scale with sequence length x batch.

### Gaps
- Measured memory and tokens/s for 0.5-2B LoRA on M2 Pro; maximum sequence length at 16 GB: not found.
