# Base-model follow-up: licenses, sizes, quantization, teacher licenses (date 2026-12-03)

Confidence: [P] = page read via WebFetch (a small-model summary of the page, not raw text); [S] = search snippet / third party. Tool budget (~15) was exceeded slightly; remaining gaps are listed, not filled from memory.

## 1. Per-model license, params, context, file sizes, tool-calling evidence

### Takeaway
Qwen3 / Qwen3.5 / Qwen2.5-Coder / MiniCPM4 are Apache-2.0 (no derivative restrictions). LFM2.5 uses "LFM Open License v1.0" ($10M revenue cap on commercial use). Gemma and Llama 3.2 allow publishing fine-tunes but impose terms propagation and (Llama) naming/attribution. Official 4-bit sizes found only for Qwen3-1.7B (MLX 968 MB) and LFM2.5 (Q4_K_M 731 MB); Qwen's official GGUF repos ship only Q8_0 (0.6B: 639 MB, 1.7B: 1.83 GB).

### Cited Findings
| Model | License | Params / context | Files found | Tool-calling evidence |
|---|---|---|---|---|
| Qwen3-0.6B | Apache-2.0 (LICENSE file present in GGUF repo, not read) [P] | not re-read (card not fetched) | Official GGUF: only Q8_0 = 639 MB [P] | not checked |
| Qwen3-1.7B | Apache-2.0 [P] | 1.7B total, 1.4B non-embedding; 32,768 ctx [P] | GGUF Q8_0 1.83 GB [P]; MLX 4-bit model.safetensors 968 MB (folder 984 MB) [P] | Card: "Qwen3 excels in tool calling capabilities" (vendor claim, no number) [P]; LFM card reports BFCLv3 46.30 (vendor-reported by a competitor) |
| Qwen3.5-0.8B | Apache-2.0 [P] | 0.8B (safetensors lists 0.9B); 262,144 ctx native; non-thinking default [P] | not checked | BFCL-V4 25.3 (thinking-mode table) [P] |
| Qwen3.5-2B | Apache-2.0 [P] | 2B incl. vision encoder; 262,144 ctx native [P] | Card gives no GGUF; 380 quantized variants in model tree (sizes not read) [P] | BFCL-V4 43.6 (thinking table) vs 39.9 Qwen3-4B-2507 [P] (from earlier notes) |
| Qwen2.5-Coder-1.5B-Instruct | Apache-2.0 [P] | 1.54B (1.31B non-emb); 32,768 ctx [P] | GGUF Q4_K_M 1.12 GB, Q5_K_M 1.29 GB, Q6_K 1.46 GB, Q8_0 1.89 GB, Q4_0 1.07 GB [P] | Card makes no tool-calling claim [P] |
| Qwen2.5-Coder-0.5B-Instruct | not fetched | not fetched | not fetched | not found |
| LFM2.5-1.2B-Instruct | "LFM Open License v1.0" [P] | 1.17B; 32,768 ctx (earlier notes) | GGUF: Q4_K_M 731 MB, Q5_K_M 843 MB, Q6_K 963 MB, Q8_0 1.25 GB, BF16 2.34 GB, plus a QAD-Q4_0 file 696 MB (quantization-aware distillation, same size as Q4_0) [P] | BFCLv3 49.12 vendor-reported (earlier notes) |
| MiniCPM4-0.5B | Apache-2.0 per HF README (search snippet) [S] | not read | not checked | Card says training data includes tool-calling data; no 0.5B tool numbers found [S] |
| SmolLM3-3B, Gemma 3 1B / 3n, Llama 3.2 1B (files, context, tool-calling) | see licenses below | not checked | not checked | not found |

License clauses that matter for publishing fine-tuned weights:
- LFM Open License v1.0: Section 1 defines threshold as "annual revenue of 10 million United States dollars ($10,000,000) or more"; Section 5(b): Commercial Use above it "is not licensed under this Agreement"; 5(c) exempts Qualified Non-Profit Organizations for non-commercial/research use. Section 4: "You may reproduce and distribute copies of the Work or Derivative Works thereof in any medium", must give recipients a copy of the License (4a), mark modified files (4b), retain notices (4c). No restriction on use of outputs. Weights are not named explicitly, only "Derivative Works". [P, summarizer; read the LICENSE on HF before relying: https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct/blob/main/LICENSE]
- Llama 3.2 Community License Agreement (25 Sep 2024): distributors must display "Built with Llama" and ship a Notice file; any model "built or improved using Llama Materials" that is distributed must begin its name with "Llama"; Section 1.b.i extends this to models trained on outputs; >700M MAU needs a Meta license; no EU use restriction in the text read. [P] — [LICENSE.txt](https://huggingface.co/meta-llama/Llama-3.2-1B/blob/main/LICENSE.txt)
- Gemma Terms of Use (current page says last modified 2026-04-01; Gemma 4 has a separate license): per search excerpts of the 2024 text, Model Derivatives include models trained on Gemma weights or Outputs (incl. synthetic-data distillation) but Outputs themselves are not Model Derivatives; distribution requires a notice, a copy of the Agreement, change notices, and passing down the Prohibited Use Policy restrictions (current version: enforceable in the governing agreement). [S, 2024 text; current Gemma 3 text not read] — [Gemma terms](https://ai.google.dev/gemma/terms). Warning: fetching ai.google.dev/gemma/terms returned a 301 to gemma.ai, which I did not follow (unverified, probably not Google's official host).
- Apache-2.0 models: no naming, revenue or propagation restriction beyond standard Apache notices (standard knowledge, license text not re-read).

### Inferences
- For open publication with least friction: Qwen (Apache-2.0) > LFM (fine under $10M revenue, license must travel) > Gemma/Llama (naming/AUP propagation).
- At about 1.5 GB total RAM, Qwen3-1.7B Q8_0 (1.83 GB) does not fit; MLX 4-bit (968 MB) leaves roughly 0.5 GB for KV cache and runtime. LFM2.5 up to Q6_K (963 MB) or Q8_0 (1.25 GB) is tight but possible with short context.

### Gaps
- Not found/read: Qwen3-0.6B card, Qwen2.5-Coder-0.5B, SmolLM3, Gemma 3 1B/3n, Llama 3.2 1B sizes/context/BFCL, MiniCPM 1B-4B (and any MiniCPM5), MLX sizes for Qwen3.5 and others, Qwen3.5-2B GGUF sizes, KV-cache size per token.

## 2. Bases actually used in 2025-2026 localization / agentic search work

### Takeaway
Only Qwen3-1.7B is confirmed as a <=2B localization base (CodeScout). No Qwen3.5, LFM, Gemma, MiniCPM or Llama 1B localization use was found (not exhaustively searched).

### Cited Findings
- CodeScout-1.7B-RFT = Qwen3-1.7B fine-tuned on 4K successful trajectories from CodeScout-14B, then RL; 1.7B reward curves "have mostly plateaued" while 4B/14B did not. [P, partial] — [arXiv 2603.17829](https://arxiv.org/html/2603.17829v1)
- Reported Verified file/function F1: 4B 68.52/36.78, 14B 68.57/40.32; the 1.7B row was not in the portion I could read. [P, partial] — same
- LocAgent used Qwen2.5-Coder 7B/32B, not <=2B (earlier notes).

### Inferences
- The scarcity of <=2B localization evidence means the best-trained small model so far is not known from my reading; the 1.7B score needs a direct read of the CodeScout results tables.

### Gaps
- CodeScout-1.7B scores; any Qwen3.5-0.8B/2B localization fine-tunes.

## 3. Quantization effects and practical guidance

### Takeaway
Primary evidence agrees with earlier notes: Q4_K_M hurts Qwen3-1.7B multi-turn tool calling, and the loss shows up as silent wrong-argument failures. Guidance on QAT, QLoRA vs bf16 and unsloth dynamic quants was not found in primary sources.

### Cited Findings
- Multi-turn BFCL v4, six small models, GGUF F16/Q8_0/Q5_K_M/Q4_K_M: Qwen3-1.7B 14.50% -> 8.75% at Q4_K_M (paired McNemar, Bonferroni), wrong-argument rate 20.8% -> 26.9%, degradation increasingly error-free but wrong; xLAM-2-3B 58.00% -> 51.75%; Gemma-3-4B-it significant on 9/400 tasks but floor-adjacent; other models at floor or format-limited. No explicit recommendations; paper stresses tracking per-call, per-trajectory and silent-failure rates. Project page: OpenReview HPLUJbOfnC (no arXiv link on the NeurIPS page). [P] — [NeurIPS 2026](https://neurips.cc/virtual/2026/171271)
- Qwen3-1.7B is already near the floor (14.5%) on this benchmark even at F16, so absolute multi-turn numbers are low; the relevant lesson is relative degradation.
- Liquid ships a QAD (quantization-aware distillation) Q4_0 GGUF at 696 MB beside post-training Q4_0/Q4_K_M, i.e. a vendor-supported QAT-style route exists for LFM2.5. [P] — [LFM2.5 GGUF](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct-GGUF/tree/main)
- Earlier notes (secondary): Llama-3.2-1B schema validity 0.572 -> 0.338 at Q4_K_M; Qwen3-0.6B no significant change.

### Inferences
- Practical (unverified by me): fine-tune in bf16 (full or LoRA), then quantize and re-run your own tool-call eval at Q8_0 / Q5_K_M / Q4_K_M; if Q4 degrades, move to Q5_K_M/Q6_K or (for LFM) the QAD file. Match the eval to the deployed quant, since the failure is silent.
- Sizes suggest Q5_K_M of a ~1.2-1.5B model (843-1290 MB) is the practical ceiling under 1.5 GB RAM with a small KV cache.

### Gaps
- Not found: papers or docs comparing QLoRA vs bf16-then-quantize vs QAT for 0.6-2B tool calling; unsloth dynamic quant evidence; MLX group-size results; MLX 8-bit sizes; KV-cache measurements.

## 4. Teacher licenses

### Takeaway
Qwen3-30B-A3B-Instruct-2507 and Qwen3-Coder-30B-A3B-Instruct are labelled Apache-2.0; DeepSeek-V3 weights are under the DeepSeek License Agreement v1.0 (claims no rights in Output, distillation allowed, use-based restrictions must propagate), DeepSeek-R1 under MIT with distillation explicitly allowed.

### Cited Findings
- Qwen3-30B-A3B-Instruct-2507: HF metadata "License: apache-2.0"; no clause on training with outputs on the card; LICENSE text not read. [P] — [HF](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507)
- Qwen3-Coder-30B-A3B-Instruct: Apache-2.0, 30.5B total / 3.3B active, 262,144 ctx native (1M with YaRN), has a dedicated function-call format. [P] — [HF](https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct)
- DeepSeek-V3 LICENSE-MODEL: "DeepSeek License Agreement, Version 1.0 (23 October 2023)"; Section 6 "claims no rights in the Output"; "Derivatives of the Model" explicitly include models made with "distillation methods", which may be distributed if recipients get the license and "Use-based restrictions ... MUST be included as an enforceable provision"; Attachment A bans military use, harm to minors, disinformation, defamation, fully automated adverse decisions, discrimination; PRC law, Hangzhou courts. [P, summarizer] — [LICENSE-MODEL](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/LICENSE-MODEL)
- DeepSeek-R1: code and weights MIT; allows "distillation for training other LLMs"; distilled Qwen variants keep Apache-2.0 base terms, Llama variants keep Llama licenses. [P] — [HF](https://huggingface.co/deepseek-ai/DeepSeek-R1)

### Inferences
- None of these open licenses forbids training a small model on teacher outputs; the DeepSeek V3-era agreement adds use-restriction propagation to a student you publish.

### Gaps
- Qwen LICENSE file text and DeepSeek V3.x/V4 licensing (later checkpoints may differ) not read; not legal advice.
