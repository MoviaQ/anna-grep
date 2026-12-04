# Training data sources and base-model choice for a <=2B code-localization agent

Confidence tags: [PRIMARY] = fetched/read the page itself via a fetch tool (note: WebFetch returns a small-model summary of the page, not raw text, so quotes are as returned); [SECONDARY] = search-result snippet or third-party page; [NOT VERIFIED] = not checked. Research budget (~15 tool calls) was exhausted before several items were reached; these are listed under Gaps rather than filled from memory.

## 1. Datasets for repository-level localization training tasks and trajectories

### Takeaway
SWE-smith (MIT, 128 repos) is the dominant task source in 2026 localization work; CodeScout (Mar 2026) trained a Qwen3-1.7B localizer from it and claims zero repo overlap with SWE-bench Verified/Lite/Pro. SWE-Gym is small (11 repos) and SWE-rebench is CC-BY-4.0 but broad (3,400+ repos), so overlap checking is on you. No dedicated public localization-trajectory dataset was found.

### Cited Findings
- SWE-smith HF dataset: card says "50137 task instances from 128 GitHub repositories"; viewer shows 59,136 rows and 222 distinct `repo` values (card and viewer disagree); license MIT; columns instance_id, patch, FAIL_TO_PASS, PASS_TO_PASS, image_name, repo, problem_statement; no overlap note on card. [PRIMARY] — [HF SWE-smith](https://huggingface.co/datasets/SWE-bench/SWE-smith)
- SWE-smith paper: ~50k instances over 128 repos; 5,016 expert trajectories generated with Claude 3.7 Sonnet; trained SWE-agent-LM-32B (Qwen2.5-Coder-32B) to 40.2% on SWE-bench Verified. [SECONDARY, search summary] — [arXiv 2504.21798](https://arxiv.org/html/2504.21798v2)
- SWE-Gym: 2,438 rows, 11 Python repos, "following SWE-Bench data collection procedure", MIT; card gives no overlap statement. [PRIMARY] — [HF SWE-Gym](https://huggingface.co/datasets/SWE-Gym/SWE-Gym)
- SWE-rebench: default config 27.9k rows (test 21.3k, filtered 6.54k); "3,400+ Python repositories", 21,000+ issue-PR pairs; license cc-by-4.0, card says to respect each repository's license (per-instance license field); card gives no decontamination method details. [PRIMARY] — [HF SWE-rebench](https://huggingface.co/datasets/nebius/SWE-rebench)
- SWE-bench Multilingual: 300 test instances, 41 repos, 9 languages (Ruby 44, Rust 43, PHP 43, Java 43, Go 42, C 30, JS 26, TS 17, C++ 12), MIT. Eval-only size. [PRIMARY] — [HF](https://huggingface.co/datasets/SWE-bench/SWE-bench_Multilingual)
- CodeScout (arXiv 2603.17829, Mar 2026): RL recipe for localization with a plain bash-terminal agent; base models Qwen3-1.7B (non-thinking), Qwen3-4B-Instruct-2507, Qwen3-14B. Data from SWE-smith filtered to ~39K instances/128 repos; 4B RL on 1.6K instances (200 steps), 14B RL on 9.6K (300 steps); 1.7B: RFT on ~4K perfect-F1 trajectories (all three granularities F1=1.0) sampled from CodeScout-14B on a 7.7K subset, then 100 RL steps on 800 unseen instances. No proprietary teacher. Eval: SWE-Bench Verified (500), Lite (300), Pro Python subset (266). Paper states none of the 128 training repos overlap with eval benchmark repos. Reported F1 file/function on Verified: 14B 68.57/40.32, 4B 68.52/36.78. The 1.7B result was not in the portion read. Only first 100k of 160k chars read. [PRIMARY, partial] — [arXiv 2603.17829](https://arxiv.org/html/2603.17829v1)
- LocAgent (ACL 2025): fine-tuned Qwen2.5-Coder-Instruct 7B and 32B; introduces Loc-Bench (post-cutoff Python repos; bug fixes, feature requests, security patches, performance); 7B competitive with SWE-agent on strong model; training data skewed toward bug reports. Code: github.com/gersteinlab/LocAgent. A trajectories dataset was not found. [SECONDARY] — [arXiv 2503.09089](https://arxiv.org/html/2503.09089)
- Other 2026 SWE-smith-based work: SWE-Protégé (7B, ~5K trajectories, 42.4% Verified; reports regressions when scaling SWE-smith further), SWE-Spot (argues large trajectory sets work poorly for small models; trains 4B single-repo experts), SERA (cheaper synthetic trajectories), SWE-Swiss (localization as one of three skills; 32B). [SECONDARY, search summary only] — [2602.22124](https://arxiv.org/html/2602.22124v1), [2601.21649](https://arxiv.org/html/2601.21649v1), [2601.20789](https://arxiv.org/html/2601.20789v2)

### Inferences
- Because CodeScout used self-distillation (14B RL teacher -> 1.7B RFT) filtered by F1=1.0, a <=2B agent can be trained without any proprietary-API outputs, avoiding the ToS issue in section 2.
- SWE-smith repos were reported (by CodeScout) as non-overlapping with eval repos; SWE-Gym follows SWE-bench procedure, and SWE-rebench is broad, so repo-level dedup against SWE-bench Verified/Lite/Multilingual/Pro must be run explicitly before training. This is an inference, not a measured overlap.
- The SWE-smith card/viewer count mismatch (50,137 vs 59,136 rows; 128 vs 222 repos) is a quality flag: deduplicate and check the `repo` column yourself.

### Gaps
- Not checked: SWE-Fixer, Multi-SWE-bench, SWE-bench Verified/Lite/Pro license and repo lists, Nemotron/other 2026 agentic-code datasets, any measured overlap numbers of SWE-Gym/SWE-rebench with SWE-bench test repos, quality-issue studies (weak tests, leakage), licenses of the underlying GitHub repositories (SWE-smith card gives none).
- No public localization-trajectory dataset located (only the LocAgent repo suggested for follow-up).
- CodeScout 1.7B results and Loc-Bench use in CodeScout not read (Loc-Bench not mentioned in portion read).

## 2. Teacher models and provider terms

### Takeaway
All three commercial providers contain explicit clauses against using outputs/services to build competing models; open-weight teacher licenses were not checked.

### Cited Findings
- Anthropic Commercial Terms, section D.4(a) (use restrictions): "access the Services to build a competing product or service, including to train competing AI models". [PRIMARY, via summarizer; verify wording against page] — [Anthropic](https://www.anthropic.com/legal/commercial-terms)
- OpenAI Terms of Use, "What you cannot do": "Use Output to develop models that compete with OpenAI." [PRIMARY, via summarizer] — [OpenAI](https://openai.com/policies/terms-of-use/)
- Google Gemini API Additional Terms, "Use Restrictions": "You may not use the Services to develop models that compete with the Services (e.g., Gemini API or Google AI Studio)." (ai.google.dev/gemini-api/terms 301-redirects here.) [PRIMARY, via summarizer] — [Google](https://aistudio.google.com/docs/terms)
- SWE-smith's own trajectories were generated with Claude 3.7 Sonnet; whether re-training on them inherits the Anthropic restriction was not analyzed (dataset itself is MIT-labelled). [SECONDARY] — [arXiv 2504.21798](https://arxiv.org/html/2504.21798v2)

### Inferences
- The "compete" wording is ambiguous for an internal localization model, but a conservative path is to use only open-weight or self-generated teachers (as CodeScout did). Legal review is advised; this note is not legal advice.

### Gaps
- Licenses of Qwen3-30B-A3B, Qwen3-Coder, DeepSeek variants and whether they permit training on outputs: not checked.
- Consumer-terms vs API-terms distinctions for each provider: not checked.

## 3. Base models <=2B

### Takeaway
Qwen3.5-2B (Apache-2.0, 262k native context, BFCL-V4 43.6 thinking mode) and LFM2.5-1.2B-Instruct (lfm1.0 license, 32k context, BFCLv3 49.12) are the best-documented tool-calling candidates; Qwen3-1.7B is the only <=2B model confirmed used in localization work (CodeScout).

### Cited Findings
- Qwen3.5-2B: license Apache-2.0; context 262,144 native; 2B LM (24 layers, hidden 2048) with vision encoder; BFCL-V4 43.6 vs 25.3 for Qwen3.5-0.8B and 39.9 for Qwen3-4B-2507; TAU2 48.8 (0.8B: 11.6); no coding benchmarks on card; default non-thinking; warns thinking mode "more prone to entering thinking loops". [PRIMARY] — [HF Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B)
- Qwen3.5 small series (0.8B, 2B, 4B, 9B) released 2026-03-02, Apache 2.0, tool calling support. [SECONDARY] — [search results](https://huggingface.co/Qwen/Qwen3.5-0.8B)
- LFM2.5-1.2B-Instruct: license identifier `lfm1.0` (full name not shown on page; license text not read); 1.17B params; context 32,768; tool calls default to Pythonic format in `<|tool_call_start|>`/`<|tool_call_end|>` tokens, JSON via system prompt; BFCLv3 49.12 with a custom Liquid handler vs Granite 4.0-1B 52.43, Qwen3-1.7B 46.30, Llama 3.2 1B 21.44, Gemma 3 1B IT 16.64 (vendor-reported); Q4_0 llama.cpp on phone 719MB. [PRIMARY] — [HF LFM2.5](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct)
- Qwen3-1.7B: used as CodeScout base (non-thinking). [PRIMARY, partial] — [arXiv 2603.17829](https://arxiv.org/html/2603.17829v1)
- Qwen2.5-Coder 7B/32B used in LocAgent; no <=2B Qwen2.5-Coder localization use found. [SECONDARY] — [arXiv 2503.09089](https://arxiv.org/html/2503.09089)

### Inferences
- Vendor BFCL numbers use different versions (V3 vs V4) and handlers; not comparable across the two models.
- LFM's "lfm1.0" license may carry revenue-threshold or other conditions: unverified, must read before commercial use.

### Gaps
- Not checked: Qwen3-0.6B/1.7B license and context from cards, Qwen2.5-Coder-0.5B/1.5B, MiniCPM, SmolLM3, Gemma 3/3n, Llama 3.2 1B license, LFM2 (non-2.5). Independent code-ability scores for any model. Qwen3.5-2B is multimodal with a vision encoder, so text-only memory footprint needs measuring.

## 4. Quantization effects, order of training, sizes and RAM

### Takeaway
Evidence says 4-bit hurts the smallest models' tool calling in a checkpoint-dependent way (Qwen3-1.7B and Llama-3.2-1B worse; Qwen3-0.6B not significantly), so 8-bit or QAT plus evaluating on your own tool schema is safer. File sizes, RAM and QAT/ordering recommendations were not researched.

### Cited Findings
- NeurIPS 2026 paper, multi-turn BFCL v4, six small models at F16/Q8_0/Q5_K_M/Q4_K_M: Q4_K_M reduced accuracy for xLAM-2-3B (58.00% -> 51.75%) and Qwen3-1.7B (14.50% -> 8.75%), significant under paired McNemar. [SECONDARY, search snippet] — [NeurIPS](https://neurips.cc/virtual/2026/171271)
- Companion paper: quantization increases missed tool calls in small models (Qwen3-1.7B at NF4) but not Qwen3-4B. [SECONDARY] — [NeurIPS](https://neurips.cc/virtual/2026/171153)
- Community blog (3 seeds, BFCL, 4GB GPU): Llama-3.2-1B schema-validity 0.572 (fp16) -> 0.338 (Q4_K_M); Qwen3-0.6B no significant change. Not peer reviewed. [SECONDARY] — [DEV](https://dev.to/happynood/does-quantization-break-tool-calling-i-measured-it-on-a-4gb-laptop-gpu-bfcl-3-seeds-bootstrap-185l)
- Docker evaluation of 21 models reported no significant quantized vs non-quantized difference in its scenarios. [SECONDARY] — [Docker](https://www.docker.com/blog/local-llm-tool-calling-a-practical-evaluation/)
- Disagreement: Docker (no difference) vs NeurIPS/blog (drops for 1-3B). Likely differing model sizes, tasks and metrics; not reconciled.

### Inferences
- Rough parameter math (not sourced): 1.7B at 4-bit about 1 GB weights, 8-bit about 1.8 GB, so 8-bit of a 1.7B likely exceeds the 1-1.5 GB budget while Q4 fits; this must be measured.

### Gaps
- Per-model GGUF/MLX file sizes, KV-cache RAM at realistic context, QAT options, bf16-then-quantize vs QLoRA ordering, AWQ/GPTQ results: not researched (budget).
