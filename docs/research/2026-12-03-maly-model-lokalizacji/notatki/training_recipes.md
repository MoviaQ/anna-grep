# Training recipes for small (<=2B) code-localization / repository-exploration agents

Date of research: 2026-12-03. Scope note: roughly 15 tool calls were used. SweRank/SweRank+ and the HF model-card READMEs were NOT read. CodeGrep (arXiv 2608.05886) was found but its PDF body could not be extracted.

Confidence legend:
- [V-html] = numbers taken from the full arXiv HTML text, as returned by a fetch tool that summarises pages with a small model. Treat as high but not byte-verified, and spot-check against tables before publishing.
- [A] = from the abstract or landing page only.
- [S] = secondary source (search-result summary, blog).

All arXiv items below are preprints unless stated. A²Agent is reported as accepted to EMNLP 2026 Main [A]. CodeScout appears in the ACL Anthology as "2026.emnlp main.1363" in a search result [S], which I did not open. ToolTrain is listed at ICSE 2026 [S]. The rest (Small Agents with Semantic Search, RepoNavigator, CodeGrep, LocAgent) are not confirmed peer reviewed by me.

## 1. What recipes exist? Side-by-side comparison

### Takeaway
Only two sources train models actually <=2B: CodeScout-1.7B (SFT-on-filtered-rollouts, then GSPO) and "Small Agents with Semantic Search" (Qwen3-1.7B, MiniCPM5-1B, LFM2.5-1.2B; weighted SFT, then GRPO/Dr.GRPO via Prime-RL). Everything else is 4B+ (A²Agent 4B/8B, CodeScout 4B/14B, RepoNavigator 7B+, ToolTrain 7B/32B, LocAgent 7B/32B). SWE-grep's recipe is public but its base model and sizes are not. All the strong recipes are two-stage (SFT/RFT warm start, then RL) except RepoNavigator, which does RL only.

### Cited Findings

**Comparison table (all numbers [V-html] unless marked; metrics and harnesses differ, so cross-row score comparison is NOT valid):**

| Work | Size(s) | SFT stage | RL stage | Compute | Headline score |
|---|---|---|---|---|---|
| Small Agents w/ Semantic Search (2610.05099, Oct 2026) | Qwen3-1.7B, MiniCPM5-1B, LFM2.5-1.2B-Instruct | 13,452 teacher trajectories, weighted CE, full FT, LR 2e-5, 1 epoch | GRPO in Prime-RL (Dr.GRPO + DAPO dynamic sampling), 500 steps, LR 1e-6, 8 groups x 16 rollouts, ~11k instances | 2 H100 train + 6 H100 inference; hours not reported | Qwen3-1.7B colgrep file F1: 67.29 SWE-Lite / 54.00 Multi-SWE Flash (10-turn budget) |
| CodeScout (2603.17829, Mar 2026) | 1.7B (RFT then RL), 4B, 14B (RL only) | 1.7B only: 4K F1=1.0 trajectories from CodeScout-14B, LR 5e-5, 1 epoch, veRL | GSPO (Dr.GRPO-style), SkyRL, 1.7B: 100 steps, 800 instances, batch 8 x 8 rollouts, max 4 turns | 8 H100; hours not reported | 1.7B file F1: 55.46 Verified / 40.96 Pro / 56.57 Lite |
| A²Agent (2608.29831, EMNLP 2026 Main per abstract) | Qwen3-4B-Instruct, Qwen3-8B | LoRA r16, 1,410 filtered SWE-Gym trajectories from Qwen3-30B-A3B-Instruct-2507, LR 2e-4, 3 epochs | advantage-weighted MLE with per-turn discovery/commit rewards, up to 3 iterations, 8 rollouts/issue | 4x RTX Pro 6000 96GB; 4B: SFT 2.1 h + RL 2 d 6 h | 4B file F1 72.64 Verified; 8B 73.31 |
| SWE-grep / SWE-grep-mini (Cognition blog, 2025) [S] | not disclosed | n/a (mini is distilled from SWE-grep, then given more RL) | modified policy gradient, per-sequence importance sampling, leave-one-out baseline | not disclosed | speed only in text: >2,800 tok/s (mini), >650 tok/s (full) on Cerebras |
| RepoNavigator (2512.20957) | 7B, 14B, 32B (Qwen2.5-Instruct) | none (RFT compared, worse) | GRPO with KL, from pretrained, ~4k SWE-smith samples, 1 epoch, batch 128, 8 rollouts | 7B: 8x A100-80G; 14B/32B: 16x A100-80G | 7B Verified file sample-F1 51.63, function 27.49 |
| ToolTrain (2508.03012; ICSE 2026 per listing [S]) | Qwen2.5-Coder 7B, 32B | 5k rejection-sampled Claude-3.7-Sonnet trajectories (from 10k attempted), batch 128, 3 epochs | RL via verl (algorithm not stated in the text read), nDCG@k reward, 18k examples, 1 epoch | GPUs, LR not stated | 7B function Recall@5 62.38, file Recall@5 83.11 |
| LocAgent (2503.09089) | Qwen2.5-Coder 7B, 32B | 768 successful trajectories, LoRA, LR 2e-4, 5 epochs | none | GPUs not stated | 7B ft file Acc@5 88.32 on SWE-Bench-Lite; cost $0.05/example vs $0.66 for Claude-3.5 |

Sources: [Small Agents with Semantic Search](https://arxiv.org/html/2610.05099) (also [abstract](https://arxiv.org/abs/2610.05099)); [CodeScout](https://arxiv.org/html/2603.17829); [A²Agent](https://arxiv.org/html/2608.29831); [Cognition SWE-grep](https://cognition.com/blog/swe-grep); [RepoNavigator](https://arxiv.org/html/2512.20957v3); [ToolTrain](https://arxiv.org/html/2508.03012v2); [LocAgent](https://arxiv.org/html/2503.09089).

**SWE-grep recipe details (blog text, [S]):**
- Up to 4 serial turns (3 exploration turns plus 1 answer turn) and up to 8 parallel tool calls per turn, versus 10-20 serial turns in common agentic search. In an ablation, going from 4 to 8 parallel searches cut search turns from 6 to 4 with similar performance — [Cognition](https://cognition.com/blog/swe-grep)
- Reward is the average of weighted F1 over file retrieval and line retrieval, with F-beta beta=0.5 (precision favoured) — [Cognition](https://cognition.com/blog/swe-grep)
- Stability: mask overlong trajectories and trajectories with extreme importance-sampling ratios; remove the format reward and instead zero the reward for malformed tool calls or answers; scale advantages by the average number of tool calls per turn — [Cognition](https://cognition.com/blog/swe-grep)
- Tools are restricted to grep, glob, read and similar, for safety and cross-platform use. Tool execution was optimised with indexing and multithreading — [Cognition](https://cognition.com/blog/swe-grep)
- Base model, dataset size, steps and GPUs: not disclosed in the blog text. Weights: no public model card found in my search.

**Sub-2B results in detail (same-paper comparisons only):**
- Qwen3-1.7B, file F1 SWE-bench Lite / Multi-SWE Flash, with colgrep: base 34.51 / 29.39, weighted SFT 55.09 / 44.58, SFT+RL (file F1) 67.29 / 54.00. With grep: base 18.75 / 12.38, SFT 50.13 / 32.84, RL 63.75 / 50.16. For reference the teacher DeepSeek-V4-Flash gets 63.96 / 59.12 and Qwen3-32B gets 63.50 / 54.02 — [Small Agents](https://arxiv.org/html/2610.05099)
- CodeScout-1.7B: file/function F1 55.46 / 28.22 (Verified), 40.96 / 18.24 (Pro), 56.57 / 27.07 (Lite). RFT-only 1.7B on Verified: 46.60 / 29.79 / 23.04 (file/module/function). Qwen3-32B (thinking) on Verified: 62.91 / 34.69 / 23.99 — [CodeScout](https://arxiv.org/html/2603.17829)
- Fit-for-target note: the colgrep paper evaluated on CPU using llama.cpp with BF16 GGUF; the other numbers above come from GPU vLLM. No quantized (Q4/Q8) accuracy numbers were found in any source — [Small Agents](https://arxiv.org/html/2610.05099)

### Inferences
- A Qwen3-1.7B-class model at Q4/Q5 would plausibly fit 1-1.5 GB. This is my estimate from parameter count, not a sourced figure. Models with 0.5B-1.2B parameters (MiniCPM5-1B, LFM2.5-1.2B) are safer fits. Quantization degradation for tool-calling agents is untested in these sources.
- The 4-turn / 8-parallel-call budget of the target matches SWE-grep's exact design and CodeScout-14B's k=4 turn reward. CodeScout-1.7B also used max 4 turns, so there is direct precedent for a 1.7B model at 4 turns.

### Gaps
- SweRank / SweRank+ (retrieval/re-ranking, not agentic): not researched.
- CodeGrep (2608.05886, 14B RL-trained retrieval agent): body text not extractable; only metadata and a search-snippet claim that artifacts will be released [S].
- Hugging Face model cards (CodeScout-1.7B README, etc.): not read.
- Other 2026 sub-2B work: a single search found none beyond the two above; coverage is not exhaustive.
- SWE-grep reproduction at <=2B: none found.

## 2. SFT: data size, filtering, teacher, FT vs LoRA, SFT alone vs SFT+RL

### Takeaway
SFT on a few thousand filtered or weighted teacher trajectories gives the largest single jump for a <=2B model (about +15 to +31 file-F1 points in the colgrep paper), and RL adds a further ~8-14 points. Filtering strictness is contested: weighting beat hard F1 filtering in the colgrep paper, while CodeScout used a very strict F1=1.0 filter yielding only 4K examples.

### Cited Findings
- **Data size across recipes:** 13,452 teacher trajectories (9,124 after F1>=0.5 filter) for the 1-1.7B models; 4K (strict) for CodeScout-1.7B; 1,410 for A²Agent; 5k for ToolTrain; 768 for LocAgent — sources as in section 1. The SFT-vs-quantity ablation (e.g. 1K vs 4K vs 13K) was NOT found in any source read.
- **Teachers (all open-weight in the small-model works):** DeepSeek-V4-Flash-0731 (temp 0.3, max 10 turns, 5 parallel calls/turn, 2,048 completion tokens/turn) [V-html, [Small Agents](https://arxiv.org/html/2610.05099)]; CodeScout-14B, itself RL-trained [V-html, [CodeScout](https://arxiv.org/html/2603.17829)]; Qwen3-30B-A3B-Instruct-2507 [V-html, [A²Agent](https://arxiv.org/html/2608.29831)]. Closed teachers in older work: Claude-3.5 (LocAgent), Claude-3.7-Sonnet (ToolTrain).
- **Filtering rules:**
  - Colgrep paper: F1 filter = submitted-item F1>=0.5, at least one search, finish within budget — [Small Agents](https://arxiv.org/html/2610.05099)
  - CodeScout-1.7B: keep only F1=1.0 at file, module and function level (from 7.7K sampled instances, 4K kept) — [CodeScout](https://arxiv.org/html/2603.17829)
  - A²Agent: keep trajectories matching at least one gold location at each granularity (2,438 to 1,410) — [A²Agent](https://arxiv.org/html/2608.29831)
  - ToolTrain: discard trajectories that miss ground truth entirely (10k to 5k) — [ToolTrain](https://arxiv.org/html/2508.03012v2)
- **Turn-level weighting (colgrep paper):** new gold file 1.0; re-inspecting a found gold file 0.6; only non-relevant files 0.3; empty results, errors or repeated commands 0.05; final submission weighted by gold recall. Loss is weighted token CE normalised by sum of w_i*|T_i|, with prompt and tool-observation tokens masked — [Small Agents](https://arxiv.org/html/2610.05099)
- **Weighting ablation (SWE file F1, colgrep):** Qwen3-1.7B unfiltered 54.87 / F1 filter 53.50 / weighted 55.09; MiniCPM5-1B 45.23 / 43.85 / 47.10; LFM2.5-1.2B 45.71 / 43.98 / 46.87. So hard filtering was worse than no filtering, and weighting won by ~0.2-1.9 points (small, single-run-scale differences; seed variance not reported in the text I read) — [Small Agents](https://arxiv.org/html/2610.05099)
- **Full FT vs LoRA:** the <=2B colgrep paper used full fine-tuning (TRL, AdamW, LR 2e-5, cosine, 3% warmup, grad clip 1.0, bf16, packing, 1 epoch). CodeScout-1.7B used veRL at LR 5e-5, warmup 0.1, global batch 8, 1 epoch (full vs LoRA not stated in the text I read). A²Agent (4B/8B) and LocAgent (7B/32B) used LoRA (r16, LR 2e-4 / LR 2e-4). No source ran a controlled LoRA vs full comparison — verified as absent in the texts read.
- **SFT alone vs SFT+RL:**
  - ToolTrain 7B, file Recall@5: base 57.73, RL only 73.18, SFT only 79.31, SFT+RL 83.11 — [ToolTrain](https://arxiv.org/html/2508.03012v2)
  - A²Agent 8B Verified file F1: SFT only 66.20, GRPO 67.47, full method 73.31 — [A²Agent](https://arxiv.org/html/2608.29831)
  - CodeScout-1.7B Verified file F1: RFT only 46.60, RFT+RL 55.46 (+8.9) — [CodeScout](https://arxiv.org/html/2603.17829)
  - Qwen3-1.7B colgrep Lite file F1: SFT 55.09, SFT+RL 67.29 (+12.2) — [Small Agents](https://arxiv.org/html/2610.05099)
- **Warm start needed at 1.7B:** base Qwen3-1.7B scores near-zero F1 in CodeScout's harness, so RL from the base was not used; larger CodeScout models (4B, 14B) were trained with RL directly — [CodeScout](https://arxiv.org/html/2603.17829)
- **Disagreement on warm start:** RepoNavigator (7B+) found GRPO from the pretrained model beats RFT-only and RFT+GRPO, and that more RFT steps reduce later GRPO gains — [RepoNavigator](https://arxiv.org/html/2512.20957v3). This conflicts with ToolTrain (SFT+RL best) and the sub-2B results. Possible reconciling factors: model size, tool complexity (one jump tool vs shell), data source; I found no direct test.
- **Python-only SFT transfer (colgrep paper):** training only on Python data cost 2.13 points on average with colgrep vs 14.90 with grep across 7 languages — [Small Agents](https://arxiv.org/html/2610.05099)

### Inferences
- For a 1-1.5 GB target, the best-supported SFT recipe is: distill from an open-weight 30B-class or stronger teacher, mix up-to ~10k+ trajectories with turn-level weights rather than a hard F1 cutoff, full fine-tune at LR ~2e-5 for 1 epoch. Caveat: the "weights beat filters" claim rests on one paper with small margins.
- Strict filtering (CodeScout F1=1.0) and soft weighting could be combined, but no source tested the combination.

### Gaps
- Data-quantity scaling curve for SFT: not found.
- Teacher comparison (which open teacher is best): not found.
- LoRA vs full FT at <=2B: not found.
- LocAgent SFT trajectory counts differ between sections (see discrepancies).

## 3. RL: algorithm, reward, curriculum, stability, steps, frameworks, budget

### Takeaway
Group-relative policy gradient with Dr.GRPO-style fixes (no KL, no std normalization) is the common core at <=2B, run for only 100-500 steps at LR 1e-6. File-level F1 is the main reward, and a gentle turn penalty or a termination reward fixes non-submission. RL for a 1.7B model appears feasible on one 8-GPU node over a modest number of steps, but no source reports dollar cost or GPU-hours for it.

### Cited Findings
- **Algorithms:** GSPO with Dr.GRPO modifications — no KL, no std in advantage (A=r-mean(r)), entropy loss off, loss masked for rollouts that exhaust max steps without finishing; constant LR 1e-6, clip_ratio_low 3e-4, clip_ratio_high 4e-4, temp 1.0 — [CodeScout](https://arxiv.org/html/2603.17829). GRPO via Prime-RL with KL and std normalization removed plus DAPO zero-advantage filtering/dynamic sampling; rollouts more than 4 updates stale discarded — [Small Agents](https://arxiv.org/html/2610.05099). Advantage-weighted MLE (not clipped PPO) — [A²Agent](https://arxiv.org/html/2608.29831). Vanilla GRPO with KL — [RepoNavigator](https://arxiv.org/html/2512.20957v3). Policy gradient with per-sequence importance sampling, leave-one-out baseline, T_max token cap — [Cognition](https://cognition.com/blog/swe-grep).
- **Algorithm ablation:** A²Agent (8B, Verified file F1): its method 73.31 vs plain GRPO 67.47, i.e. +5.8, but this confounds algorithm with the per-turn reward and history grouping — [A²Agent](https://arxiv.org/html/2608.29831). CodeScout Appendix E compares GSPO, GRPO, DAPO-style variants and SAPO, but I could not read the numbers (page truncated).
- **Step counts, rollouts, instances:** colgrep 500 steps, 128 rollouts per step (8 groups x 16), ~11k instances, 33 repos, 8 languages, LR 1e-6, max 1,024 completion tokens/turn; CodeScout-1.7B 100 steps, batch 8 x 8 rollouts, 800 instances, 32K context; CodeScout-4B 200 steps (1.6K instances, 6 turns, 40K); CodeScout-14B 300 steps (9.6K instances, batch 32 x 4 rollouts, 4 turns, 50K YaRN). A²Agent up to 3 iterations x 2 epochs, 8 rollouts/issue, temp 1.0 — sources as above.
- **Rewards:**
  - Colgrep paper: file F1 main; also tested F2 and File+Class+Function F1; format penalty -0.5 for no search or no finish; turn penalty with first 2 turns free, then -1%/turn capped at -8% — [Small Agents](https://arxiv.org/html/2610.05099)
  - Reward ablation (SWE file F1 / Multi file F1): file F1 67.29 / 54.00; F2 55.47 / 48.34; File+Class+Function 65.22 / 53.10; file F1 + turn penalty 67.34 / 53.37. So recall-weighted F2 hurt by ~12 points on SWE-Lite; the turn penalty cost <0.63 points while shortening trajectories — [Small Agents](https://arxiv.org/html/2610.05099)
  - CodeScout: sum of file + module + function F1 (range 0-3); 14B adds a binary reward equal to 1 only if the agent terminates in exactly k=4 turns; auxiliary rewards for parallel tool calling hurt and were dropped (parallelism encouraged via the prompt instead) — [CodeScout](https://arxiv.org/html/2603.17829)
  - A²Agent: terminal reward = F1 sum + discovery-commit ratio; turn reward = fraction of gold locations newly discovered. Ablation Verified file F1: full 73.31, no history grouping 71.73, no r_DC 72.19, neither 71.01. Uncommitted discovery accounts for >40% of failures across baselines. History depth H=2 is best — [A²Agent](https://arxiv.org/html/2608.29831)
  - RepoNavigator: DICE + tool-call success rate beat pure outcome reward — [RepoNavigator](https://arxiv.org/html/2512.20957v3)
  - SWE-grep: weighted F1 (files, lines) with beta=0.5 — [Cognition](https://cognition.com/blog/swe-grep)
- **Multi-turn / parallel-call stability tricks seen:** mask rollouts that never finish (CodeScout); zero reward for malformed calls and no separate format reward (Cognition) versus an explicit -0.5 format penalty (colgrep) — a disagreement; mask overlong and extreme-IS-ratio trajectories and scale advantage by tool calls per turn (Cognition); discard stale rollouts >4 updates (colgrep) and max staleness 4 with async rollouts (CodeScout/SkyRL); responses over max length clipped and scored zero (RepoNavigator).
- **Collapse observed:** CodeScout-14B training collapsed with near-zero reward in later stages because the agent exhausted its step budget without submitting; the exactly-4-turns reward was added as the fix — [CodeScout](https://arxiv.org/html/2603.17829)
- **Frameworks:** SkyRL (CodeScout), Prime-RL (colgrep), verl (ToolTrain; CodeScout SFT), DeepSpeed ZeRO-3 + vLLM custom loop (A²Agent). TRL was used for SFT only (colgrep). No source I read used TRL for RL.
- **Compute actually reported:**
  - Colgrep: 500 RL steps on 2 H100 (train) + 6 H100 (inference); hours not reported
  - CodeScout: 8 H100; hours not reported
  - A²Agent: 4B on 4x RTX Pro 6000, SFT 2.1 h + RL 2 d 6 h; 8B SFT 2.6 h + RL 3 d
  - RepoNavigator: 7B on 8x A100-80G; one epoch over ~4k samples at batch 128 (~31 optimizer steps by my arithmetic; the paper does not state a step count)
- **Data selection / curriculum:** CodeScout used SWE-Smith filtered to 39K instances / 128 repos, with RL subsets of 0.8K-9.6K; colgrep used ~11k instances across 33 repos and 8 languages with DAPO-style zero-advantage filtering. No explicit difficulty curriculum was reported in the texts read. Not found: a data-size scaling ablation for RL.
- **Cost evidence:** no source states dollars. A²Agent's 2 d 6 h on 4 workstation GPUs and CodeScout-1.7B's 100 steps x 64 rollouts on 8 H100 are the only compute anchors.

### Inferences
- Rough budget reasoning (my arithmetic, not sourced): CodeScout-1.7B RL is only 6,400 rollouts of <=4 turns, so a rented 8-GPU node for a few hours is plausible, which would put it in the low hundreds of USD. Colgrep's 500 steps x 128 rollouts = 64,000 rollouts is ~10x more and likely costs more. GPU-hour counts are not reported, so this cannot be confirmed.
- With a hard 4-turn/8-call budget, adding an explicit termination signal (CodeScout's k=4 reward or colgrep's -0.5 no-finish penalty or Cognition's zero-reward-on-malformed) is the best-supported guard against the observed collapse.
- Precision-weighted F-beta (beta=0.5, Cognition) vs recall-weighted F2 (colgrep, which hurt by ~12 points): this supports file-F1 or F0.5-type rewards, but the two were not compared head to head, and the colgrep F2 result concerns files only.

### Gaps
- GPU-hours or dollar cost of any RL run: not found.
- ToolTrain's RL algorithm and learning rate: not stated in the text read.
- CodeScout Appendix E algorithm ablation numbers: not read.
- Whether discovery rewards or turn-level credit help at <=2B (A²Agent tested 4B+ only): not found.

## 4. Biggest levers according to ablations, and where sources disagree

### Takeaway
Ranked by measured effect: (1) RL after a warm start (+8 to +14 file F1 at 1.7B), (2) SFT warm start itself (+15 to +31 vs base for 1.7B), (3) tool design (semantic search +16 points over grep at base, shrinking to ~4 after RL; single-tool vs multi-tool for RepoNavigator), (4) reward choice (F2 -12 points; discovery/commit +1 to +2), (5) SFT data weighting/filtering (about 0.2-1.9 points).

### Cited Findings
- **Tool design:** colgrep vs grep at Qwen3-1.7B on Multi-SWE: advantage 17.01 (base) to 11.74 (SFT) to 3.84 (RL); averaged over seven languages colgrep beats grep by 28.82 points when SFT is Python-only. But grep-trained models get higher class/function F1 on SWE-bench Lite (grep 45.05 / 25.05 vs colgrep 33.09 / 9.53) because the student rarely uses colgrep's pattern filter — [Small Agents](https://arxiv.org/html/2610.05099)
- **Single tool:** RepoNavigator 7B function-level IoU 24.28 with the single Jump tool vs 13.71 with Jump plus GetClass/GetFunc/GetStruc (outcome-reward training) — [RepoNavigator](https://arxiv.org/html/2512.20957v3). In LocAgent, removing SearchEntity dropped file Acc@5 from 88.32 to 68.98 and removing the BM25 index to 75.18 — [LocAgent](https://arxiv.org/html/2503.09089)
- **History depth:** A²Agent peaks at H=2; larger H reduces turn coverage and adds noise — [A²Agent](https://arxiv.org/html/2608.29831)
- **Parallel calls:** 4 to 8 parallel searches cuts search turns from 6 to 4 at similar performance (SWE-grep [S]); but explicit parallel-call rewards hurt (CodeScout). Colgrep multi-turn RL average was 3.7 turns / 2.06 calls per trajectory (single-turn RL: 2.00 calls) — [Small Agents](https://arxiv.org/html/2610.05099). So in practice the 8-call allowance was not heavily used by the sub-2B colgrep model.
- **Turn penalty:** cheap and compatible with accuracy (-0.63 at most) — [Small Agents](https://arxiv.org/html/2610.05099)
- **Efficiency numbers (colgrep vs grep):** CPU latency 36.08 s to 20.18 s (-44.1%), GPU 2.15 s to 1.92 s (-10.6%), tokens per trajectory 7,857 to 5,574 (-29.1%) — [Small Agents](https://arxiv.org/html/2610.05099). A²Agent: 18.08 s per instance vs 77.57 s (CoSIL) and 86.23 s (LocAgent) — [A²Agent](https://arxiv.org/html/2608.29831)

**Discrepancies between sources (explicit):**
1. LocAgent SFT data: the appendix says 768 samples, 447 from Claude-3.5; Section 3.3 says 433 Claude-3.5 + 335 Qwen2.5-32B (=768). The two splits differ (447 vs 433 Claude) — [LocAgent](https://arxiv.org/html/2503.09089).
2. Warm start: RepoNavigator says RFT before GRPO hurts; ToolTrain, A²Agent, CodeScout-1.7B and the colgrep paper all use SFT/RFT before RL (see section 2).
3. Filtering: hard filter F1>=0.5 hurt vs unfiltered in colgrep; CodeScout used F1=1.0; A²Agent and ToolTrain used lenient success filters. No common benchmark compares them.
4. Format reward: colgrep adds a -0.5 penalty; Cognition removed the format reward and zeroes malformed outputs instead.
5. Parallel-call incentives: Cognition scales advantage by tool calls per turn; CodeScout found parallel-call rewards harmful. Different mechanisms, so not strictly contradictory.
6. Absolute scores are not comparable across papers: CodeScout 1.7B on Lite is 56.57 file F1 (4-turn max, bash) vs colgrep Qwen3-1.7B 67.29 (10-turn budget, colgrep tool, different harness and averaging over 5 seeds). A²Agent module-level F1 for CodeScout-14B (50.88) is higher than A²Agent's own 8B (47.98), though its file-level is lower.
7. Teacher names in the colgrep paper (DeepSeek-V4-Flash-0731, MiniCPM5-1B, LFM2.5-1.2B, vLLM 0.23.0) could not be cross-checked against any second source.

### Inferences
- The single best-supported choice for the target is: pick a localization-friendly tool (semantic or structured search that returns file + line ranges), SFT warm start, then short RL with file/line F1 and a no-finish guard.
- The colgrep-vs-grep gap shrinks with RL, so the tool choice matters less after RL but remains large for the SFT-only model.

### Gaps
- Line-range-level rewards at <=2B (target requires line ranges): only SWE-grep (F-beta over files and lines) mentions line-level reward, and no number is public. Other papers score file/module/function. Not found otherwise.
- Controlled data quality vs quantity ablation: not found.

## 5. Failure modes of small models and mitigations

### Takeaway
The documented failures are non-submission (budget exhaustion), malformed tool calls, repeated/empty commands, and low-precision over-retrieval. Mitigations are reward-side (format/finish penalties, turn rewards, zeroing malformed outputs, masking) and data-side (low SFT weight on errors or repeats). Hallucinated paths and looping are only indirectly documented.

### Cited Findings
- Base Qwen3-1.7B scores near-zero F1 in the CodeScout setting, which is why SFT warm start is needed — [CodeScout](https://arxiv.org/html/2603.17829)
- Frontier models (GPT-5, Claude Sonnet 4.5) also often exhaust steps without submitting; without a submission reminder their scores drop to near zero — [CodeScout](https://arxiv.org/html/2603.17829)
- CodeScout-14B collapsed in RL due to non-submission; fixed by the exactly-4-turns reward and masking unfinished rollouts — [CodeScout](https://arxiv.org/html/2603.17829)
- Tool-call failures (malformed format, nonexistent symbols, tool crashes) are penalised via a tool-success term; over-length responses are clipped and scored zero; more than 12 calls forces an answer — [RepoNavigator](https://arxiv.org/html/2512.20957v3)
- Low-weight (0.05) for empty results, errors and repeated commands in SFT loss directly targets looping and error imitation — [Small Agents](https://arxiv.org/html/2610.05099)
- Failure to commit: models find gold regions but do not include them in the final answer (>40% of failures) — [A²Agent](https://arxiv.org/html/2608.29831)
- Cognition's mitigations: zero reward for malformed calls/answers; mask overlong and extreme-IS-ratio trajectories — [Cognition](https://cognition.com/blog/swe-grep)
- Colgrep student rarely uses the pattern filter option, which lowers class/function F1 — [Small Agents](https://arxiv.org/html/2610.05099)

### Inferences
- Hallucinated paths: no source measured them explicitly. A cheap guard (my suggestion, untested in sources) is to validate returned paths against the file system in the reward, giving zero credit to nonexistent files, which F1 against gold already does implicitly.

### Gaps
- Quantified rates of format errors, hallucinated paths, looping and empty answers for <=2B models: not found.
- Effect of quantization on tool-call reliability: not found.
