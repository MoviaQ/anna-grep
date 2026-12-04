# Follow-up: GCP prices and quota, teacher serving cost, small-model RL and memory, mlx-lm (2026-12-03)

Method: ~17 tool calls. Pages read via a summarizing fetch tool. The official GCP pricing pages could not be read: gpus-pricing returned only the title, and spot-vms/pricing exceeded the 10 MB fetch limit. Machine-type prices come from an aggregator (gcloud-compute.com), also read through the summarizing tool. Gaps below say "not found" rather than guessing.

## 1. GCP GPU prices (us-central1) and quota rules

### Takeaway
The aggregator gives whole-VM hourly prices in us-central1: L4 0.71 on-demand / 0.42 Spot, A100 40GB 3.67 / 2.20, A100 80GB 5.07 / 3.04, H100 80GB 11.06 / 6.59. These are machine totals (vCPU and RAM included), so they are much higher than the per-GPU Spot figures in the earlier note. Free-trial accounts cannot add GPUs or request quota. After upgrading, the leftover credit carries over, but it still expires 90 days after signup.

### Cited Findings
- us-central1 (Iowa), on-demand / Spot per hour for the whole VM, read 2026-12-03, SECOND-HAND (aggregator, official page not read directly; the first three pages gave no currency symbol, the L4 page gave "$"):
  - g2-standard-4 (1x L4): 0.7068 / 0.423 — [gcloud-compute.com g2-standard-4](https://gcloud-compute.com/g2-standard-4.html)
  - a2-highgpu-1g (1x A100 40GB): 3.6734 / 2.204 — [a2-highgpu-1g](https://gcloud-compute.com/a2-highgpu-1g.html)
  - a2-ultragpu-1g (1x A100 80GB, 12 vCPU, 170 GB RAM): 5.0688 / 3.0411 — [a2-ultragpu-1g](https://gcloud-compute.com/a2-ultragpu-1g.html)
  - a3-highgpu-1g (1x H100 80GB): 11.0612 / 6.5876 — [a3-highgpu-1g](https://gcloud-compute.com/a3-highgpu-1g.html)
- Trial credit: "$300 in free Welcome credit which is valid for 90 days" (confirms the earlier note). It applies to products covered by the Free Trial program; it cannot pay for Gemini platform (Vertex AI) services for signups on or after 16 Nov 2026, Gemini API in AI Studio, or partner-model managed APIs. While on a Free Trial billing account you cannot add GPUs to VMs. After upgrading to Paid, GPUs are available and "always charged"; the remaining credit carries over and "must be consumed within the original 90 days period from your sign-up date" — [Google Cloud free features](https://docs.cloud.google.com/free/docs/free-cloud-features)
- Credit and GPUs: the docs say credit covers products in the Free Trial program and that GPU usage after upgrade is billed. They do not explicitly state "credit pays for GPU VMs". I did not find an explicit statement, and I could not read the exclusion list in full.
- Quota: "New accounts and projects have a global GPU quota that applies to all regions." Request quota per GPU model per region, and also the global "GPUs (all regions)" quota. On a Free Trial billing account "you can't request a change to your quota". Default numeric values are not given on the page — [Compute Engine resource usage](https://docs.cloud.google.com/compute/resource-usage)
- Request process: Quota Administrator role, then IAM & Admin > Quotas & System Limits, then Edit, then Submit. Requests are "subject to review" with an acknowledgement email and an approval/denial email. Batching requests by product can lengthen review — [Quotas view/manage](https://docs.cloud.google.com/docs/quotas/view-manage)

### Inferences
- The earlier note's Spot figures (A100 80GB 1.81, H100 2.59-2.74) look like per-GPU SKU prices, whereas the figures above are whole-VM totals. A 1-GPU VM adds vCPU and RAM cost; the aggregator values may also be stale. The two sets are not reconciled. Budget with the VM totals above until the Billing Catalog API is queried.
- Budgeting rule: A100 80GB Spot at ~3.04 per hour and H100 Spot at ~6.59 per hour. Compared with Runpod community prices in the earlier note (A100 1.19-1.39, H100 1.99-2.69), GCP is roughly 2x-3x more expensive per hour. The credit is only useful on GCP.

### Gaps
- Official on-demand and Spot per-GPU prices (page unreadable); other regions; default GPU quota numbers (docs say it is not stated; likely 0 but not verified); typical approval time (not found; docs give none); whether Spot GPUs have their own quota (not verified).

## 2. Teacher serving throughput and trajectory cost

### Takeaway
No reliable, official vLLM/SGLang throughput benchmark for Qwen3-30B-A3B on L4/A100/H100 was found. The only batch figure is one ambiguous community result for H100 NVL FP8 (about 2.4k-3.8k output tok/s). The cost estimate below depends mainly on my assumed prefill speed, so treat it as an order of magnitude: roughly 10-25 USD of H100 time for 5,000 trajectories, if the assumptions hold.

### Cited Findings
- Official Qwen speed page: SGLang, one H20 96GB GPU, batch size 1, 2048 output tokens: BF16 137 tok/s at input length 1 and 1,539 tok/s at 63,488 input; FP8 156 and 1,648 tok/s. Note that tok/s here rises with input length, which the page does not explain, and the page has no vLLM or batch-load results. Transformers GPU memory: BF16 about 58.5 GB, FP8 about 30.3 GB (at input length 1) — [Qwen speed benchmark](https://qwen.readthedocs.io/en/stable/getting_started/speed_benchmark.html)
- A personal write-up for Qwen3-30B-A3B-Instruct-2507-FP8 on H100 NVL with vLLM, 256 max output tokens: about 3,776 tok/s at concurrency 64 and about 2,385 tok/s at a lower level; concurrency labels were not confirmed because the table extracted garbled. SECOND-HAND from a search summary, I did not open the page — see search result list (zhujun98.github.io/projects/llm-deployment.html appeared in results; not verified as the source)
- NVIDIA TensorRT-LLM perf page: Qwen3 30B A3B only on B200/GB200 (about 26,971 output tok/s per GPU at 1000/1000, FP4), none for H100 — [TensorRT-LLM perf overview](https://nvidia.github.io/TensorRT-LLM/developer-guide/perf-overview.html)
- A100 PCIe, vLLM, Qwen3-VL-30B-A3B-FP8 (a different multimodal model): about 681-689 output tok/s, and about 1,187 tok/s at higher load; the poster saw a gap versus a published PR — [vLLM forum](https://discuss.vllm.ai/t/unexpected-performance-gap-when-reproducing-pr-25337-benchmark-results-on-a100-pcie-using-qwen3-vl-30b-a3b-fp8/1727)
- The vLLM recipe page for Qwen3-30B-A3B has serve flags but no throughput numbers — [vLLM recipes](https://recipes.vllm.ai/Qwen/Qwen3-30B-A3B.md)
- markaicode.com benchmark pages: one search flagged them as unreliable (numbers inconsistent with their titles); I excluded them.

### Inferences (assumptions stated)
- Workload: 5,000 trajectories x 20k input = 100M input tokens; x 1.5k output = 7.5M output tokens.
- Fit: BF16 weights need about 58-61 GB (above), so L4 (24 GB) cannot host it. A100 40GB cannot either, and has no FP8 hardware, so it would need 4-bit. A100 80GB (BF16, tight KV cache) or H100 80GB (FP8) are the realistic single GPUs.
- Decode: assume about 2,400 output tok/s at high concurrency on one H100 (low end of the community figure). Then 7.5M / 2,400 = about 3,100 s = 0.9 h.
- Prefill: ASSUMED 20,000-40,000 input tok/s for a 3B-active MoE on H100 (not sourced). Then 100M tokens takes 0.7-1.4 h with no caching. In a 4-turn agent, each turn re-reads earlier turns, so prefix caching in vLLM/SGLang could remove a large share of that prefill (the cached share is unmeasured; 50-75% is an assumption). That would cut prefill to about 0.2-0.7 h.
- Total: about 1.1-2.3 h on one H100. At GCP Spot 6.59 per hour: about 7-15 USD; on-demand 11.06 per hour: about 12-25 USD. Add 15-30 min for model load and warm-up. A100 80GB at 3.04-5.07 per hour with probably ~40-60% of H100 speed would give a similar total (about 8-25 USD). All are rough; one measured 5-minute `vllm bench serve` run at the real prompt lengths would replace these assumptions.
- Comparison: the earlier note estimated DeepSeek Flash API for the same task at roughly 10-40 USD for 1.5-5K trajectories. Self-hosting is therefore comparable, not clearly cheaper, and carries setup risk.

### Gaps
- Official vLLM/SGLang batch throughput for Qwen3-30B-A3B on A100/H100/L4: not found. Prefix-cache hit rates for multi-turn agents: not found. The H100 NVL source was not opened.

## 3. RL for 1-2B agents on 1-2 GPUs; memory for LoRA and full fine-tuning

### Takeaway
I found no report of multi-turn agent GRPO on a 1.7B model for a few hundred USD on 1-2 GPUs. The nearest reports are a TRL run of Qwen3-1.7B on one RTX PRO 6000 (a 96 GB card; no cost) and Unsloth's claim of 5 GB for FP8 GRPO on Qwen3-1.7B (short-context, not multi-turn). For 16k-length full fine-tuning, an 80 GB GPU is the safe choice; measured data at that length is missing.

### Cited Findings
- Unsloth: Qwen3-1.7B FP8 GRPO "works on just 5GB of VRAM" (aimed at RTX 40/50 consumer GPUs; free Colab T4 lacks FP8) — [Unsloth FP8 RL docs](https://docs.unsloth.ai/new/fp8-reinforcement-learning) (from search summary; page not opened)
- Unsloth memory-efficient RL page has no 1.7B figure; for Qwen3 4B on a T4: about 13 GiB (mostly 10-11 GB) with standby, about 15.1 GiB without — [Unsloth memory-efficient RL](https://unsloth.ai/docs/get-started/reinforcement-learning-rl-guide/memory-efficient-rl)
- Unsloth long context: Qwen3-8B GRPO reaching 110K context on one 80GB H100 with vLLM and QLoRA — [Unsloth GRPO long context](https://unsloth.ai/docs/new/grpo-long-context) (search summary only)
- A tool-use paper (arXiv 2607.01465, Atlassian workflows) trains Qwen3-1.7B with GRPO via TRL; the 1.7B runs fit on one RTX PRO 6000 Blackwell; no GPU-hours or cost in the snippet — [arXiv 2607.01465](https://arxiv.org/pdf/2607.01465) (search snippet only, not opened)
- An ALFWorld paper (arXiv 2609.39436) reports Qwen3-1.7B pure GRPO, 100 steps = 22.2 GPU-hours (computed as 8 GPUs x recorded time; hardware not stated) — [arXiv 2609.39436](https://arxiv.org/pdf/2609.39436) (search snippet only; the arXiv IDs 2607/2609 were not checked beyond the snippet)
- A text-to-SQL paper uses verl GRPO with Qwen3-1.7B on one node of 8 A100 — [arXiv 2510.12831](https://arxiv.org/pdf/2510.12831) (snippet only)
- Full-FT memory: a ~16 bytes/parameter rule for mixed-precision Adam (about 27 GB of model states for 1.7B) — [arXiv 2608.05944](https://arxiv.org/pdf/2608.05944) (snippet only). The FORGE paper lists peak memory for Qwen3-1.7B on an 80GB H100 at batch 1 of about 31.9-48.5 GB (columns by sequence length not visible; checkpointing state unknown) — [arXiv 2606.22932](https://arxiv.org/pdf/2606.22932) (snippet only). Other rough claims: about 32 GB, about 50 GB (no sequence length given).

### Inferences
- My arithmetic: 1.7B bf16 weights about 3.4 GB; bf16 gradients 3.4 GB; fp32 Adam states 13.6 GB (plus fp32 master weights 6.8 GB if used), i.e. about 21-27 GB before activations. With gradient checkpointing and FlashAttention, activations at 8-16k tokens batch 1 are probably a few GB to ~15 GB (not sourced), and the logits tensor (vocab about 152k x 16k tokens x fp32 about 10 GB) can dominate unless chunked. So full FT at 16k plausibly needs 40-50 GB: fits on A100 80GB or H100 80GB, not on L4 24GB or A100 40GB without 8-bit optimizers or offload.
- LoRA: weights 3.4 GB plus small adapter and optimizer states; at 16k with checkpointing, plausibly 10-20 GB, so an L4 (24 GB) may work at 8k and is tight at 16k. Not verified; test first.
- Multi-turn agent RL needs a rollout engine (vLLM) plus a trainer; the cost rows in the earlier note (8 H100) are still the best anchors. Single-GPU 1.7B RL is feasible in memory terms (Unsloth, TRL reports) but I found no report with an agentic, 4-turn, tool-using workload.

### Gaps
- Dollar or hour cost of 1.7B multi-turn agent RL on 1-2 GPUs: not found. Measured memory at 8k-16k for 1.7B full FT or LoRA: not found. Several of these sources were seen only as search snippets.

## 4. mlx-lm LoRA on a 16 GB Apple Silicon Mac

### Takeaway
No memory or speed numbers for 0.5B-2B models in mlx-lm were found. The only official figure is about 250 tok/s for the README example on an M1 Max 32 GB (model not stated in the text read).

### Cited Findings
- mlx-lm LORA.md: example runs "at about 250 tokens-per-second" on an M1 Max with 32 GB (wikisql); no peak-memory figures; memory-saving options: quantized base (QLoRA), `--batch-size` (default 4) to 2 or 1 with `--grad-accumulation-steps`, `--num-layers` (default 16) to 8 or 4, shorter sequences, `--grad-checkpoint` — [mlx-lm LORA.md](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LORA.md)
- Community: Mistral 7B LoRA on an M1 16 GB peaked at about 13-14 GB (15-20 min run); a Qwen3-4B 4-bit LoRA estimated at about 5-6 GB; a 4-bit 7B fine-tune "fits in roughly 8 GB". A 0.8B 4-bit model generated 181 tok/s on a 24 GB M4 mini (inference, not training) — [Towards Data Science](https://towardsdatascience.com/local-llm-fine-tuning-on-mac-m1-16gb-f59f4f598be7), [DagsHub](https://dagshub.com/blog/apple-mlx-integration/), [markaicode](https://www.markaicode.com/run-fine-tune-llms-mac-mlx-lm/); search summaries only, SEO-style sources of mixed quality.

### Inferences
- If a 4B model fits in about 5-6 GB, a 0.5B-1.7B model should fit in 16 GB with margin at short sequences (not at 8-16k with batch 4). Long agent trajectories would need `--grad-checkpoint`, batch 1 and probably fewer layers. Training speed for these sizes on M2 Pro: not found.

### Gaps
- Any measured mlx-lm LoRA tok/s or peak GB for Qwen3-0.6B/1.7B: not found; GitHub issues not searched.
