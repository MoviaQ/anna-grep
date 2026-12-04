# New open-weight small base models (0.5B-4B, 2025-2026) for a fine-tuned local code-search agent

Researched 2026-12-04. Tags: **[P]** primary source read (official card, blog or paper page fetched), **[V]** vendor claim (primary page, but the vendor's own unverified number), **[S]** secondary or third-party source / search snippet only, **[NF]** not found. Fifteen tool calls in total, so several candidates from the brief were **not researched**. They are listed under Gaps, not filled in from memory.

## 1. Gemma 4 (with Gemma 3n / Gemma 3 for comparison)

### Takeaway
Gemma 4 exists, was announced on 2026-04-02 and uses Apache 2.0. The two small variants are E2B and E4B. Because of Per-Layer Embeddings, E2B is 5.1B parameters in total, and its 4-bit GGUF files are about 3.0-3.2 GB. That is roughly twice the 1-1.5 GB weight budget, so Gemma 4 E2B does not fit the budget as a standard GGUF or MLX file.

### Cited Findings
- Announced 2026-04-02. There are four models: E2B, E4B, a 26B MoE (about 3.8B active) and a 31B dense model. The license is named "Apache 2.0", which the post calls commercially permissive. The post claims native function calling, structured JSON output and system instructions. Day-one support is claimed for Transformers, TRL, vLLM, llama.cpp, MLX, Ollama, LM Studio, Unsloth, SGLang and others [P/V] — [Google blog](https://blog.google/innovation-and-ai/technology/developers-tools/gemma-4/)
- **Conflict:** a search snippet of the ai.google.dev card and the scale study below both mention a **Gemma 4 12B**, but the launch blog lists only four models. A 12B was probably added later. Not verified [S].
- E2B is 2.3B effective and 5.1B with embeddings. E4B is 4.5B effective and 8B with embeddings. They have 35 and 42 layers. PLE gives each decoder layer its own token embedding. Attention is hybrid: 512-token sliding windows interleaved with global layers, the last layer always global, with p-RoPE. Context is 128K and the vocabulary 262K. The models take text, image and audio (vision encoder about 150M, audio encoder about 300M parameters). The page does not mention MatFormer. Native function calling is stated, and the license page links Apache 2.0 [P] — [Gemma 4 model card](https://gemma.ai/models/gemma-4/model-card/) (redirected from ai.google.dev/gemma/docs/core/model_card_4)
- Benchmarks, E2B / E4B [V]: Tau2 (average of 3) 24.5 / 42.2; LiveCodeBench v6 44.0 / 52.0; Codeforces ELO 633 / 940; MRCR v2 8-needle 128K 19.1 / 25.4; MMLU-Pro 60.0 / 69.4; GPQA-D 43.4 / 58.6. **The card reports no BFCL score** — [Gemma 4 model card](https://gemma.ai/models/gemma-4/model-card/)
- Thinking is switched on by `<|think|>` at the start of the system prompt. With thinking off, E2B and E4B (unlike the larger models) emit no empty thought block. Earlier thoughts are dropped from the history **except in tool-call turns**, where they must be kept. Recommended sampling is temperature 1.0, top_p 0.95, top_k 64 [P] — [model card](https://gemma.ai/models/gemma-4/model-card/)
- Unsloth gemma-4-E2B-it GGUF sizes: Q4_K_M 3.11 GB, Q4_0 3.04 GB, IQ4_XS 2.98 GB, UD-Q4_K_XL 3.18 GB, Q3_K_M 2.54 GB, UD-IQ2_M 2.29 GB, BF16 9.31 GB. The mmproj vision tower is a separate file of about 987 MB [P] — [unsloth/gemma-4-E2B-it-GGUF](https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/tree/main). A QAT GGUF exists as well — [unsloth/gemma-4-e2b-it-qat-GGUF](https://huggingface.co/unsloth/gemma-4-e2b-it-qat-GGUF) (size not checked)
- LiteRT-LM lists E2B at 2.58 GB and E4B at 3.65 GB [S, search snippet] — [LiteRT-LM Gemma 4](https://ai.google.dev/edge/litert-lm/models/gemma-4)

### Inferences
- PLE tables can live in slower memory in a runtime built for it (LiteRT). llama.cpp and MLX still ship the full 5.1B parameters, so the 1-1.5 GB budget cannot be met even at Q3 (2.5 GB). E2B would only fit after raising the budget to about 3 GB.
- On Tau2, E2B (24.5) is far below Qwen3.5-2B (48.8, vendor number, section 2). The harnesses may differ, so the two numbers are not strictly comparable.
- The rule about keeping thinking in tool-call turns is a likely source of chat-template bugs in multi-turn SFT data.

### Gaps
- Gemma 3n and Gemma 3 1B/4B: **not researched** (no tool budget left).
- MLX file sizes for Gemma 4 E2B: [NF]. Gemma 4 BFCL v3/v4 numbers: [NF] on the official card.

## 2. Other 2025-2026 candidates

### Takeaway
Three alternatives in the budget were checked against primary sources: Qwen3.5-2B (Feb/Mar 2026, Apache-2.0, 262K context, BFCL-V4 43.6 vendor), MiniCPM5-1B (Apache-2.0, 131K context, XML tool calls) and LFM2.5-1.2B-Instruct (BFCLv3 49.12 with a custom handler). The remaining families in the brief were not checked.

### Cited Findings
- **Qwen3.5-2B**: 24 hybrid layers, 6 × (3 × Gated DeltaNet + 1 × Gated Attention), hidden size 2048. Context is 262,144 tokens. License Apache-2.0. Non-thinking by default (`enable_thinking` turns it on, and the Qwen3 `/think` and `/nothink` switches are unsupported). The card warns that 2B is "more prone to entering thinking loops". Tool parser is `qwen3_coder` in vLLM and SGLang. BFCL-V4: 2B 43.6, 0.8B 25.3. TAU2-Bench: 2B 48.8, 0.8B 11.6 (thinking mode). The card gives no LiveCodeBench or SWE number. Citation year is February 2026 [P/V] — [HF Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B). The highlights mention MoE while the overview shows dense FFNs, so the card contradicts itself.
- The Qwen3.5 Small series (0.8B, 2B, 4B, 9B) was released 2026-03-02 under Apache 2.0, with Base versions. Artificial Analysis estimates 4-bit sizes of under 2 GB for 2B and 0.8B and about 3 GB for 4B. Its Intelligence Index scores are 4B 27 vs Qwen3-4B-2507 18, 2B 16, 0.8B 9 [S] — [Artificial Analysis](https://artificialanalysis.ai/articles/qwen3-5-small-models); [Gigazine](https://gigazine.net/gsc_news/en/20260303-qwen-3-5-small)
- **MiniCPM5-1B** (OpenBMB): 1,080,632,832 parameters (680M non-embedding). Uses `LlamaForCausalLM` with 24 layers and GQA (16 query, 2 KV heads). Context is 131,072 tokens. License Apache-2.0 for code and weights. Tool calls are XML-style, parsed by `--tool-call-parser minicpm5` in SGLang (the recommended backend). Official GGUF and MLX 4-bit repos exist (sizes not stated). Fine-tuning cookbooks cover TRL+PEFT, LLaMA-Factory, ms-swift, Unsloth and xtuner. The card gives no BFCL or tau numbers (the leaderboard is an image). MMLU-Pro is 48.85. Release date not stated [P] — [HF openbmb/MiniCPM5-1B](https://huggingface.co/openbmb/MiniCPM5-1B)
- A community fine-tune card reports base MiniCPM5-1B BFCL non-live 41.51 and live 60.24. Unofficial [S] — [HF derivative](https://huggingface.co/GnLOLot/MiniCPM5-1B-Claude-Opus-Fable5-V2-Thinking). A MiniCPM5-2B also exists per Artificial Analysis [S] — [AA tiny models](https://artificialanalysis.ai/models/open-source/tiny)
- **LFM2.5-1.2B-Instruct** (Liquid AI): BFCLv3 49.12, a "weighted average with a custom Liquid handler", so it is not comparable to leaderboard numbers [V via S] — [Ollama listing](https://ollama.com/LiquidAI/lfm2.5-1.2b-instruct). By default it emits Pythonic tool calls between special tokens, and JSON can be requested in the system prompt [S] — [Cactus card](https://huggingface.co/Cactus-Compute/LFM2.5-1.2B-Instruct/blob/main/README.md). vLLM ≥0.23.0 needs the LFM2 tool parser [S] — [vLLM recipe](https://recipes.vllm.ai/LiquidAI/LFM2.5-1.2B-Instruct). Release date and license: [NF] in what was read.

### Inferences (approximate 4-bit weight size ≈ params × ~4.5-5 bits; not measured)
- MiniCPM5-1B ≈ 0.6-0.7 GB; LFM2.5-1.2B ≈ 0.7-0.8 GB; Qwen3-1.7B ≈ 1.0-1.2 GB; Qwen3.5-2B ≈ 1.1-1.3 GB (consistent with the AA estimate of "<2 GB"). All four fit the budget. Gemma 4 E2B and Qwen3.5-4B (about 3 GB per AA) do not.

### Gaps
- **Not researched (no tool budget left):** Qwen3-4B-Instruct-2507 card numbers; LFM2 / LFM2.5 license text and newer LFM releases; SmolLM3; IBM Granite 4 nano/tiny; Phi-4-mini and successors; NVIDIA Nemotron Nano small models; MiniCPM 4; Ministral 3B or newer; Llama 3.2 1B/3B; OLMo 2/3 1B. Their dates, licenses, BFCL and sizes are all [NF] here.
- Official BFCL v4 leaderboard rows for any of these models: not fetched.

## 3. Evidence of fine-tuned performance on code search and agent tasks

### Takeaway
The one head-to-head fine-tuning study, "Small Agents with Semantic Search" (arXiv 2610.05099), found Qwen3-1.7B to be the best SFT student, ahead of MiniCPM5-1B and LFM2.5-1.2B. It was also the only model trained with RL. A separate scale study suggests that Gemma 4 E2B and E4B are stronger *untuned* localizers than Qwen3 at a similar effective size.

### Cited Findings
- 2610.05099 trains Qwen3-1.7B, MiniCPM5-1B and LFM2.5-1.2B-Instruct on teacher trajectories with weighted SFT. GRPO RL was applied **only to Qwen3-1.7B**. The tool is ColGREP, a local late-interaction search engine with a 17M-parameter encoder. Native function calling ran through vLLM with thinking disabled, and malformed calls got up to 3 corrective retries [P] — [arXiv 2610.05099](https://arxiv.org/html/2610.05099)
- File F1 on SWE-bench Lite with colgrep: Qwen3-1.7B base 34.51, SFT 55.09, +RL 67.29 (above the teacher DeepSeek-V4-Flash at 63.96 and untrained Qwen3-32B at 63.50). MiniCPM5-1B base 7.72, SFT 47.10. LFM2.5-1.2B base 11.29, SFT 46.87. On Multi-SWE-bench Flash with colgrep: Qwen3 SFT 44.58 and RL 54.00, MiniCPM5 SFT 40.77, LFM2.5 SFT 39.06 [P] — [same](https://arxiv.org/html/2610.05099)
- After SFT with grep only, LFM2.5 (39.28 Lite) beats MiniCPM5 (31.93) but trails Qwen3 (50.13). CPU latency was measured with llama.cpp on **BF16** GGUF. No 4-bit quantized evaluation was done [P] — [same](https://arxiv.org/html/2610.05099)
- The pre-registered scale study (arXiv 2610.33958, **untuned** models, function Acc@10, grep / extended tools): Qwen3-1.7B 0.089 / 0.166; Qwen3-4B 0.114 / 0.214; **Gemma 4 E2B 0.146 / 0.226**; **Gemma 4 E4B 0.188 / 0.254**; Gemma 4 12B 0.216 / 0.227 (it failed to submit in 53-57% of episodes). Qwen3.5 and LFM2.5 were not tested [P] — [arXiv 2610.33958](https://arxiv.org/html/2610.33958)

### Inferences
- No published evidence shows that a newer base (Qwen3.5-2B, Gemma 4, MiniCPM5, LFM2.5) **beats Qwen3-1.7B after fine-tuning**. In 2610.05099 the newer 1B-class bases end about 8 F1 points below Qwen3-1.7B after SFT on Lite. They are also smaller (1.1-1.2B vs 1.7B), so the gap mixes base quality with model size.
- Gemma 4 E2B leads untuned, but it carries 5.1B total parameters, so its advantage is not like-for-like under a memory budget.

### Gaps
- No fine-tuning results found for Qwen3.5-2B or Gemma 4 E2B on localization or SWE-agent tasks [NF].
- How 4-bit quantization affects the fine-tuned agents' F1: [NF].

## 4. Tooling and known issues

### Takeaway
All shortlisted models have official or day-one support in vLLM and in at least one of GGUF/MLX. Each uses a **different tool-call format and parser**, which matters for SFT data and for serving.

### Cited Findings
- Gemma 4: support from day one in TRL, Unsloth, vLLM, llama.cpp and MLX [V] — [blog](https://blog.google/innovation-and-ai/technology/developers-tools/gemma-4/). Thinking traces must be kept in tool-call turns [P] — [card](https://gemma.ai/models/gemma-4/model-card/)
- Qwen3.5: `qwen3_coder` parser; risk of thinking loops at 2B; no `/think` soft switch [P] — [card](https://huggingface.co/Qwen/Qwen3.5-2B)
- MiniCPM5: XML calls with the `minicpm5` parser (SGLang recommended); Unsloth and TRL cookbooks; official GGUF and MLX [P] — [card](https://huggingface.co/openbmb/MiniCPM5-1B)
- LFM2.5: Pythonic calls by default; vLLM ≥0.23 with the LFM2 parser [S] — [vLLM recipe](https://recipes.vllm.ai/LiquidAI/LFM2.5-1.2B-Instruct)

### Inferences
- Gated DeltaNet in Qwen3.5 may lag in llama.cpp, MLX and quantization maturity compared with plain-attention Qwen3. This was **not checked**.

### Gaps
- Specific mlx-lm and llama.cpp issues (template bugs, parser bugs, quantization sensitivity) were not searched for any model [NF].

## 5. Ranked shortlist for a ~1-1.5 GB budget (inference, based on the facts above)

1. **Qwen3-1.7B** (keep as the default). It has the only direct fine-tune+RL evidence on this task, with 67.29 / 54.00 file F1 [P, 2610.05099], and fits about 1.1 GB at 4-bit (estimate).
2. **Qwen3.5-2B**, the strongest newer challenger. It is Apache-2.0, has 262K context and the best vendor tool numbers in the budget (BFCL-V4 43.6, TAU2 48.8), and should fit at about 1.2-1.3 GB (estimate). Risks: no fine-tuning evidence yet, thinking loops, the new hybrid architecture, and possible tool-call format drift. It is worth an SFT A/B run against Qwen3-1.7B on the same data.
3. **LFM2.5-1.2B-Instruct**. After SFT it is close to MiniCPM5 and better with grep. Its ~0.75 GB size leaves headroom for higher-bit quantization. License not verified.
4. **MiniCPM5-1B**. It is Apache-2.0 with official GGUF, MLX and fine-tuning cookbooks, but its base localization score is the weakest (7.72).
- **Excluded under this budget:** Gemma 4 E2B (3.0-3.1 GB at Q4 [P]). It is the best *untuned* small localizer in 2610.33958, so it becomes the first candidate if the budget is raised to about 3 GB.
