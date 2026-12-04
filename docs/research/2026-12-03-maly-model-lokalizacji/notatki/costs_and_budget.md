# Costs and feasible compute plan: 0.5B-2B code-localization agent on ~300 USD GCP credits + <=100 USD personal (notes dated 2026-12-03)

Method note: ~17 tool calls. Web pages were read through a summarizing fetch tool; the arXiv PDFs were read as extracted text (pdftotext) for 2610.05099 and 2608.29831. NOT read: GCP GPU pricing tables (page returned truncated), vast.ai live prices, TensorDock, Together, Hugging Face programs, vLLM/SGLang benchmarks, mlx-lm benchmarks, provider ToS on training with outputs. These are listed as Gaps rather than guessed.

## 1. Current GPU prices (GCP and alternatives) and GCP free-trial rules

### Takeaway
Marketplace prices are well below GCP: Runpod community A100 80GB 1.19-1.39 USD/h and H100 1.99-2.69 USD/h vs GCP Spot A100 80GB ~1.81 and H100 ~2.59-2.74 (GCP on-demand not found). Critical GCP rule: a free trial cannot add GPUs or request quota increases; you must upgrade to a paid account, after which the remaining credit carries over but still expires at the original 90 days.

### Cited Findings
- GCP Spot (snapshot from search excerpts of Google's Spot VM pricing pages; region NOT confirmed): H100 80GB ~2.591 USD/GPU-h (A3-High) and 2.736 (A3-Mega); A100 80GB 1.8069; A100 40GB 1.3193; L4 ~0.22 (appears in same table, figure not shown exactly); H200 4.2834. Spot prices change dynamically, at most once a day — [Google Spot VM pricing (via search results)](https://cloud.google.com/spot-vms/pricing) ; search summary at 2026-12-03, second-hand
- GCP on-demand per-GPU prices for L4/A100/H100: NOT FOUND (pages https://cloud.google.com/compute/gpus-pricing and https://cloud.google.com/products/compute/gpus-pricing fetched but returned only the title). The Cloud Billing Catalog API (service 6F81-5844-456A) can list SKUs with `gcloud auth print-access-token`; not run (no GCP auth here) — [fetch tool suggestion](https://cloud.google.com/compute/gpus-pricing)
- Runpod (fetched 2026-12-03) Community / Secure per hour: L4 0.44/0.69; A100 PCIe 80GB 1.19/2.09; A100 SXM 80GB 1.39/2.19; H100 PCIe 1.99/2.89; H100 SXM 2.69/4.39; RTX 4090 0.34/0.89; L40S 0.79/1.09. No spot; per-second billing — [Runpod pricing](https://www.runpod.io/pricing) (community prices taken from page structured data per the fetch tool)
- Lambda (fetched 2026-12-03, ex-tax) per GPU-h: A100 40GB 1.99; A100 80GB 8x HGX 3.19; H100 SXM 1x 4.89 / 2x 4.79 / 4x 4.69 / 8x 4.59; H100 PCIe 3.79; A10 24GB 1.29; GH200 96GB 2.59; B200 1x 7.99. The page does not say "on-demand"; config labels inferred by fetch tool — [Lambda pricing](https://lambda.com/pricing) (lambda.ai redirects here)
- Modal (fetched 2026-12-03) per second -> hour: L4 0.000206 (~0.74); L40S 0.000553 (~1.99); A100 40GB 0.000608 (~2.19); A100 80GB 0.000747 (~2.69); H100 0.001192 (~4.29). Free credits: Starter 30 USD/month; Team 100 USD/month (250 USD/month base). Academic program: graduate students/labs/researchers can apply for up to 10k USD compute credits; startup program exists — [Modal pricing](https://modal.com/pricing)
- Vast.ai: page describes on-demand (guaranteed) vs interruptible ("50%+ cheaper", preemptible, for checkpointed batch training) but live GPU prices were not in the fetched text — [Vast.ai pricing](https://vast.ai/pricing)
- GCP free trial: 300 USD credit expiring 90 days after signup; needs payment method; eligible only if never a paying GCP customer. During the trial you CANNOT add GPUs to VMs and CANNOT request quota increases. Upgrading to a paid account ends the trial and unlocks restricted features; remaining credit carries over but must still be used within the original 90 days; usage beyond credit is billed. Trial cannot be paused or extended. At closure (300 spent or 90 days with no upgrade) resources stop, 30-day grace to upgrade — [Google Cloud free-trial docs](https://docs.cloud.google.com/free/docs/free-cloud-features)
- From 16 Nov 2026 the credit cannot pay for Vertex AI (Gemini platform) services for new signups/upgrades, nor Gemini API in AI Studio or partner-model managed APIs — same source.

### Inferences
- GPU quota default 0 and the quota-request process were not verified on a GCP page; per the docs above, quota requests need a paid (upgraded) account, so plan: upgrade on day 1, request a small quota (1x L4 or 1x A100/H100, Spot and on-demand are separate quotas in practice — unverified), allow days for approval. The 90-day clock then runs from original signup, not upgrade.
- Because GPU access on GCP only starts after upgrade + quota approval, the usable credit window is shorter than 90 days; start the clock only when ready to run.
- Spot-vs-marketplace: GCP Spot H100 (~2.6) roughly equals Runpod community H100 SXM (2.69) and exceeds A100 community (1.19-1.39). GCP credits are only valuable on GCP, so the sensible split is: spend credits on GCP Spot, use personal 100 USD on Runpod/Vast if GCP quota is delayed.

### Gaps
- GCP on-demand L4/A100/H100 hourly prices and the region for the Spot snapshot; G2/A2/A3 machine-type totals (include vCPU/RAM).
- Vast.ai, TensorDock, Together live prices; Runpod secure-vs-community reliability.
- Whether Spot GPU quota exists for trial-converted accounts and approval times.

## 2. Compute used by comparable work, converted to USD

### Takeaway
Comparable papers train 1.7B-4B models with RL on 4-8 GPUs, but none of the three reports wall-clock hours or cost in the text I could read. Converting requires assumed hours; at 8xH100 for 24h, cost is ~380-520 USD (assumption), so full replication does not fit; 1.7B RL on 2-4 GPUs for shorter runs does.

### Cited Findings
- Small Agents with Semantic Search (arXiv 2610.05099; Qwen3-1.7B policy): teacher DeepSeek-V4-Flash-0731, temperature 0.3, <=10 turns, 5 parallel tool calls/turn, 2,048 completion tokens/turn; SFT = full fine-tune with TRL, lr 2e-5, bf16, FlashAttention-3, packing, grad checkpointing, 1 epoch; RL = Prime-RL GRPO (Dr.GRPO + DAPO changes), 8 groups x 16 rollouts = 128 rollouts/batch, <=1,024 completion tokens/turn, 500 steps, lr 1e-6, full-parameter, 2 H100 for training + 6 for inference (8 H100 total). Wall-clock hours not reported in the text read. Mean trajectory length fell from 7,857 to ~5,570 tokens (29.1% reduction); RL rollouts converged to ~2 colgrep calls and 3 turns — [arXiv 2610.05099 PDF](https://arxiv.org/pdf/2610.05099)
- CodeScout (arXiv 2603.17829): all experiments on 8x H100; RL with SkyRL (async rollouts, vLLM), RFT with veRL. Data: SWE-Smith filtered to 39K instances/128 repos. 1.7B-RFT: 4K perfect-localization trajectories from CodeScout-14B rollouts on 7.7K instances, 1 epoch, lr 5e-5, batch 8. RL 1.7B: 100 steps, 800 instances, batch 8, 8 rollouts, 32K context, 4 turns. 4B: 200 steps, 1.6K instances, 40K context, 6 turns. 14B: 300 steps, 9.6K instances, batch 32, 4 rollouts. LR 1e-6, staleness 4. Wall-clock/GPU-hours/cost not reported (first 100K of 160K chars read; remainder only searched for compute, none found) — [CodeScout HTML](https://arxiv.org/html/2603.17829v1)
- A2Agent (arXiv 2608.29831): 4x NVIDIA RTX Pro 6000 (96GB), HF Transformers + DeepSpeed ZeRO-3, vLLM rollouts, LoRA used; teacher SFT warm-up on 1,410 filtered trajectories, lr 2e-4, seq length 36K; rollouts N=8, temp 1.0, max 20 tool calls. Hours not found in text read — [arXiv 2608.29831 PDF](https://arxiv.org/pdf/2608.29831)
- CodeScout models are open (CodeScout-1.7B, 4B, and 1.7B-RFT on Hugging Face under OpenHands; code github.com/OpenHands/codescout) — [CodeScout-1.7B card](https://huggingface.co/OpenHands/CodeScout-1.7B/blob/main/README.md)
- SWE-grep: not researched. Not found.

### Inferences (estimates, assumptions stated)
- Small Agents RL footprint of 8 H100 at Runpod community SXM 2.69 USD = 21.5 USD/h; at GCP Spot ~2.6 = ~21 USD/h. 500 steps x 128 rollouts x ~5-8K tokens = ~320-510M sampled/processed tokens; at an assumed 10-20 h wall-clock this is ~215-430 USD. Hours are my assumption, not reported.
- CodeScout-1.7B RL (100 steps x 8 x 8 = 6,400 rollouts, 32K context, 4 turns) is the smallest documented recipe: likely a few hours on 8 H100 (assumption) ~ 50-130 USD at 21.5 USD/h for 2.5-6h. Shrinking to 4 GPUs (2 train+2 infer) is plausible for 1.7B but untested here.
- A100 80GB (1.2-1.8 USD/h) has less throughput than H100 but better price/perf for 1.7B LoRA/SFT; a 4xA100 node costs ~5-7 USD/h.

### Gaps
- Actual wall-clock/GPU-hours for any paper (appendix tables may exist; PDF text search showed none). SWE-grep details. Verify by emailing authors or reading config files in the repos.

## 3. Which stages fit in 300-400 USD

### Takeaway
Cheapest high-value path: reuse public trajectories/models (CodeScout data/checkpoints), generate teacher trajectories with a cheap API (~tens of USD), SFT 1-2B on one A100/L4 (<~20 USD), a short RL run (~50-150 USD), evals (~10-30 USD).

### Cited Findings
- DeepSeek API prices per 1M tokens (page read 2026-12-03; off-peak = half of peak; peak 01-04 and 06-10 UTC Mon-Fri): deepseek-flash input cache-hit 0.003/0.006, miss 0.15/0.30, output 0.6/1.2 (off-peak/peak); deepseek-v4-pro hit 0.022/0.044, miss 0.66/1.32, output 1.98/3.96 — [DeepSeek pricing](https://api-docs.deepseek.com/quick_start/pricing)
- Small Agents paper itself used DeepSeek-V4-Flash-0731 as teacher, with trajectories <=10 turns, mean ~5.6-7.9K tokens in the final student — [arXiv 2610.05099](https://arxiv.org/pdf/2610.05099)
- Filtering in the papers: F1>=0.5 and >=1 search action (2610.05099); only perfect-localization trajectories kept — 4K of 7.7K (CodeScout) — i.e. ~50% yield.

### Inferences (estimates)
- Teacher via DeepSeek Flash: assume 10K filtered trajectories need ~20K raw, each ~30K input tokens total across turns (re-read context) + 2K output; = 600M input x 0.15-0.30 = 90-180 USD at cache-miss prices, ~2 USD at cache-hit prices (realistic mix: well under 60 USD) + 40M output x 0.6-1.2 = 24-48 USD. So 1.5-5K filtered trajectories (enough per the papers: 1.4K-4K) cost ~10-40 USD. Estimate only; the cache-hit ratio is the big unknown.
- Self-hosted open teacher (e.g. Qwen3-30B-A3B on 1 H100 with vLLM) needs throughput benchmarks that I did not find; do not assume it beats API at these prices. API is probably cheaper than renting an H100 for the same trajectories.
- SFT: 4K trajectories x ~6K tokens = ~24M tokens/epoch; a 1.7B model on one A100/H100 does this in ~1-3 h (assumed throughput) = ~2-15 USD. LoRA (A2Agent) allows 24GB L4 at 0.44-0.74 USD/h.
- RL: see section 2; budget 60-150 USD for a CodeScout-1.7B-scale run, plus a second attempt reserve.

### Gaps
- Provider terms on training with outputs (DeepSeek, Qwen, others) NOT checked — verify the DeepSeek terms of service and license before use. Paid-API token prices for OpenAI/Anthropic/Google not read.
- vLLM/SGLang throughput numbers for Qwen3-30B-A3B not found.
- Reports of RL on a single GPU or few-hundred-dollar budgets (TRL, SkyRL, verl, Prime-RL docs) not researched.

## 4. Local MacBook (M2 Pro 16GB) feasibility

### Takeaway
Not researched; no sourced numbers.

### Cited Findings
- None collected.

### Inferences
- Unsourced expectation: mlx-lm LoRA on 0.5B-1.7B in 4-bit/bf16 should fit in 16GB; use it for data-format debugging, tokenizer/chat-template checks, tiny SFT smoke tests, reward-function unit tests and harness tests (colgrep/grep tool loop on CPU — 2610.05099 reports CPU inference via llama.cpp at ~20 s/trajectory for its 1.7B student). Verify before relying.

### Gaps
- mlx-lm memory/speed benchmarks for Qwen3-0.6B/1.7B on M2 Pro; whether RL smoke tests are feasible locally.

## 5. Cost-saving techniques and credit programs

### Takeaway
Biggest verifiable savings: reuse CodeScout public models/data, cheap off-peak API teacher, LoRA, Spot with checkpoints, short context/few turns (CodeScout 1.7B uses 32K/4 turns; Small Agents converge to 3 turns).

### Cited Findings
- Modal academic credits up to 10k USD for graduate students/labs/researchers; startup program; 30 USD/month free Starter — [Modal pricing](https://modal.com/pricing)
- GCP Spot prices ~50-85% below Runpod secure and similar to community; Vast.ai interruptible marketed 50%+ cheaper — [Vast.ai](https://vast.ai/pricing)
- DeepSeek off-peak is half price — [DeepSeek pricing](https://api-docs.deepseek.com/quick_start/pricing)
- Small Agents' RL uses zero-advantage filtering/dynamic sampling and a turn penalty producing shorter trajectories (29.1% shorter) — [arXiv 2610.05099](https://arxiv.org/pdf/2610.05099)
- CodeScout ablation/RL runs of just 100-200 steps already produced published models — [CodeScout](https://arxiv.org/html/2603.17829v1)

### Inferences
- Do not rely on any program until eligibility is checked; Hugging Face and other academic programs were not verified, so not listed.

### Gaps
- Hugging Face, Google for Startups/academic (GCP research credits), Lambda/Runpod grants: not verified.

## 6. Budget scenarios (ESTIMATES; hours are assumptions, not reported)

### Takeaway
Conservative ~60-110 USD, balanced ~180-260 USD, ambitious ~330-450 USD; ambitious likely exceeds the 400 USD envelope if one rerun is needed.

### Cited Findings
- Price inputs: Runpod community A100 PCIe 1.19, H100 SXM 2.69, L4 0.44; GCP Spot H100 ~2.6, A100 80GB ~1.81, L4 ~0.22; DeepSeek flash 0.15/0.6 per M tokens — sources in sections 1 and 3.

### Inferences
- Conservative (Qwen3-1.7B, LoRA SFT only, reuse CodeScout public data/checkpoints): teacher data 1.5K trajectories via DeepSeek Flash 10-20 USD; LoRA SFT 3 runs x 2h on 1 A100 (1.2-1.8) ~ 10-15 USD; evals (SWE-Bench-style localization, ~500 instances x a few models, vLLM on A100/L4) ~15-30 USD; setup/debug/idle ~20-30 USD; total ~55-95 USD. Risk: no RL gain.
- Balanced: teacher 4K filtered trajectories ~30-60 USD; full-FT or LoRA SFT 1.7B 3-5 runs ~15-30 USD; RL 1.7B at CodeScout scale (100-200 steps) on 4-8 GPU Spot, 4-8 h x 11-21 USD/h = ~45-170 USD; evals ~25-40 USD; reserve 30-50 USD; total ~180-260 USD (could slip toward 350 if RL repeated).
- Ambitious: Small-Agents-scale RL (500 steps, 8 H100) assume 12-16 h x ~21 USD = 250-340 USD + teacher 60-80 + SFT 30 + evals 40 = ~380-490 USD; does not fit with any failed run. A single attempt only fits if the personal 100 USD is spent and hours land at the low end.
- Risks: GCP trial cannot add GPUs until upgrade + quota approval (days), 90-day credit clock keeps running; Spot preemption (checkpoint every ~10-20 steps; RL async with vLLM is hard to resume, likely restart from checkpoint); Spot price changes daily; failed first RL run (reward hacking, collapse) needs a 2nd attempt; GCP credits cannot be spent on Runpod/Modal; DeepSeek API terms unverified.

### Gaps
- All hour figures are assumptions pending a smoke test: run 5-10 RL steps first and extrapolate cost per step.
