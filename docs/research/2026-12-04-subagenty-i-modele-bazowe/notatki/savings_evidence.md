# Does a fast code-search subagent save time or money? Evidence and economics (as of 2026-12-04)

Labels: **[P]** primary source read (full text or the publisher's own page) · **[V]** vendor claim · **[S]** secondary (search snippet or aggregator, not opened) · **[E]** my estimate.

## 1. How much of an agent's budget goes to search and exploration?

### Takeaway
Exploration and localization take about 30–50% of an agent's turns and are the biggest single activity in measured trajectories. In dollars, the cost is driven by input context that keeps accumulating, mostly billed as cache reads, rather than by output.

### Cited Findings
- SHERLOC studied 5 open-weight repair LLMs (Qwen3-Coder 30B/480B, Qwen3-Coder-Next, Qwen3-Next-80B, MiniMax-M2.5) in SWE-Agent and OpenHands on SWE-bench Verified. Agents spend on average **18.5 turns (48% of total interaction) locating faults before their first patch**, consuming **over 320k tokens per instance**. "Localize" (view/ls/cat/grep/find/sed -n) is the largest action category in all 10 model×framework cells. [P] — [SHERLOC, arXiv 2606.24820](https://arxiv.org/pdf/2606.24820)
- The baseline localization phase ranges widely: 32.9k–1,598k tokens depending on model and framework (for example Qwen3-Coder-Next/SWE-Agent 1,598k, Qwen3-Coder-480B/SWE-Agent 188.9k). [P] — [SHERLOC App. L](https://arxiv.org/pdf/2606.24820)
- Bai et al. studied OpenHands on SWE-bench Verified with 8 frontier models. Their phase split for Claude Sonnet 4.5 runs is Setup 9.98%, **Explore 30.37%**, Fix 33.53%, Validate 16.59%, Closeout 9.53% of rounds. Explore and Fix together make up about two thirds of rounds. [P] — [How Do AI Agents Spend Your Money?, arXiv 2604.22750](https://arxiv.org/pdf/2604.22750v2)
- The same study finds the following [P] — [arXiv 2604.22750](https://arxiv.org/pdf/2604.22750v2):
  - An agentic coding task averages about **4.17M tokens and $1.857**, against about $0.016–0.023 for chat or single-turn reasoning.
  - Input tokens dominate cost even with caching. **Cache reads are the largest cost item in every phase**, although output is priced "roughly 80×" higher per token. (My check: for Sonnet 4.5 the official ratio is $15/$0.30 = 50×, so the paper's 80× does not match current list prices.)
  - Per-round cost spikes come from actions that add new content, among them repository exploration.
  - Token use varies up to **30×** between runs of the same task.
  - Kimi-K2 and Sonnet 4.5 use **>1.5M more tokens per task than GPT-5**. In high-cost models (Qwen3-Coder-480B, Sonnet 4, Kimi-K2), **~50% of file actions are repeats on the same file**.
  - Accuracy often peaks at intermediate cost, which the authors attribute to "unproductive exploration".
- Cognition reports that Windsurf/Devin trajectories "were often spending **>60% of their first turn** just retrieving context", and that agentic search "can commonly take **10–20 serial turns**". [V] — [Cognition, SWE-grep](https://cognition.com/blog/swe-grep)
- TRAJEVAL (arXiv 2603.24631) reports read-stage precision of only about 4–5%, meaning agents over-explore. [S, not opened] — [arXiv 2603.24631](https://arxiv.org/pdf/2603.24631)
- Anthropic: agents use about 4× the tokens of chat, and multi-agent systems about 15×. [P] — [Anthropic, multi-agent research system](https://www.anthropic.com/engineering/multi-agent-research-system)

### Inferences
- The two studies use different units (turns before the first edit vs. a labelled phase), so they bracket the exploration share at roughly 30–50% of turns. No source I read gives a wall-clock share for Claude Code or Codex specifically.
- Because cache reads dominate cost, the dollar share of exploration is set mostly by how much context it *adds*, since everything later in the task re-reads that content. Cutting exploration output early therefore lowers the cost of all later turns, not only the search turns.

### Gaps
- I found no measured wall-clock share of search for Claude Code or Codex CLI in real developer sessions. SWE-Explore (2606.07297) reports no token, cost or time figures for its explorers (its compute appendix only says agentic explorers are "the most expensive components").

## 2. Measured benefits of delegating search or injecting retrieved context

### Takeaway
Independent academic evidence (SHERLOC) shows consistent token savings: −37% localization tokens and −23% total. Resolve-rate gains are large for weak or mid-size models and about zero for strong ones. Vendor results (WarpGrep, SWE-grep) claim 15–40% time or cost savings, but their own figures are inconsistent.

### Cited Findings
- **SHERLOC (independent, EMNLP 2026)** [P] — [arXiv 2606.24820](https://arxiv.org/pdf/2606.24820):
  - Injecting a separate localizer's locations and diagnostic findings into repair agents cuts **localization tokens by 9–66% (mean 36.7%)** and **total tokens by 23.1%** on average, across 5 models × 2 frameworks. Localization tokens fall in all 10 cells.
  - Resolve rate improves or holds in 8 of 10 cells. The mean gain is **+5.95 pp** for the quality-filtered variant and **+4.39 pp** for the deployable, unfiltered one.
  - Weak and mid-size models gain most. Qwen3-Coder-30B: SWE-Agent 44.7→54.0% and OpenHands 49.4→53.0%, with localization tokens 101.8k→65.8k and 361.1k→234.1k. Qwen3-Next-80B: +10–12 pp, and full-run tokens fall 48.4% and 33.0% *after adding the localizer's own cost*.
  - Strong models gain only on cost. Qwen3-Coder-480B/SWE-Agent: localization tokens 188.9k→64.6k (−66%) with resolve rate **unchanged at 63.0%**.
  - The localizer itself is a ~30B-class reasoning model with compact tools, and it matches larger agentic methods (84.33% acc@1 on SWE-bench Lite).
- **SWE-Explore (independent)** [P] — [arXiv 2606.07297](https://arxiv.org/html/2606.07297). The setup: each explorer's output is the *only* context given to a fixed patcher (GPT-5.4 + mini-SWE-agent, K=5).
  - Resolve rates: Oracle 59.7%, CoSIL 59.3%, Codex 50.3%, Mini-SWE-Agent 50.0%, Claude Code 48.0%, OpenHands 47.7%, TF-IDF 26.0%, RAG embedding 23.3%, BM25 12.7%.
  - Agentic explorers beat static retrieval by a wide margin. The general agents differ little from one another.
  - A GPT-5.4-mini explorer "surfaces more core regions and ranks useful evidence earlier" than GPT-5.4.
  - Caveat: the table caption and Section 4.2 disagree on which patchers were used.
- **Cognition SWE-grep** [V] — [cognition.com/blog/swe-grep](https://cognition.com/blog/swe-grep):
  - Throughput of 2,800 tok/s (mini) and 650 tok/s, against Haiku 4.5 at about 140 tok/s.
  - 4 serial turns with 8 parallel tool calls each, against 10–20 turns for ordinary agentic search.
  - It "match[es] or outperform[s]" frontier models on weighted F-β (β=0.5).
  - The end-to-end gain is stated only as "significantly lower end-to-end time" on a SWE-bench Verified subset, with no number in the text. The authors call their Claude Code comparison "not meant to be an extremely rigorous benchmark".
- **Morph WarpGrep** [V, via search snippets; the benchmark page returned HTTP 429] — [Morph benchmarks](https://www.morphllm.com/benchmarks), [YC launch v2](https://www.ycombinator.com/launches/PZx-warpgrep-v2-code-search-subagent-1-on-swe-bench-pro):
  - v1 with a Claude main model: input tokens −39% (14K→9K), turns −26%, solve rate 74.4→81.9%, time −19%, cost −15%.
  - v2 claims −15.6% cost and −28% time, with SWE-bench Pro for Opus 4.6 rising 55.4→57.5.
  - The same launch lists Opus 4.6 runtime as **518 s without vs 545 s with** WarpGrep, which is slower and contradicts the 12–28% speed-up claims.
- **Anthropic guidance** [P] — [Effective context engineering](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents): a subagent "might explore extensively, using tens of thousands of tokens or more" but returns "often 1,000–2,000 tokens". Anthropic also notes that "runtime exploration is slower than retrieving pre-computed data".
- **ContextBench** finds that higher recall is consistently favored over precision across models and agents. [S] — [arXiv 2602.05892](https://arxiv.org/html/2602.05892v1)

### Inferences
- The best-supported benefit is **fewer main-model tokens**, a 20–40% reduction. Accuracy gains appear mainly when the main model is weak at localization.
- A *static* retriever, such as embeddings or BM25 injected once, is far worse than an agentic explorer. A useful local subagent needs to be agentic (grep/read loop), not just a vector index.

### Gaps
- I found no independent, peer-reviewed wall-clock measurement of a search subagent attached to Claude Code or Codex. All time claims are vendor claims.

## 3. Negative and neutral evidence

### Takeaway
Wrong or low-quality findings actively hurt, and strong models can lose accuracy when given someone else's diagnosis. Subagents lose context and add serial latency. The context-rot results support "less but better" context only when the subagent's recall is high.

### Cited Findings
- SHERLOC [P] — [arXiv 2606.24820](https://arxiv.org/pdf/2606.24820):
  - On MiniMax-M2.5 (a strong model), injected findings **lowered resolve rate by 4–5 pp** in both frameworks, while still saving tokens.
  - Below a quality-score threshold, findings dropped the resolve rate **from 38.5% to 31.3%**. Above it they raised it from 74.8% to 80.4%.
  - Very-high-quality findings resolve at 75.9% and low-quality ones at 20.0%.
  - A shuffled-findings control degraded resolve rate in 9 of 10 cells.
- Cognition, "Don't build multi-agents" [P/V] — [cognition.com](https://cognition.com/blog/dont-build-multi-agents):
  - Subagents miss nuance of the main task, and parallel agents make conflicting implicit decisions.
  - Claude Code subagents were then "usually only tasked with answering a question, not writing any code".
  - Small "apply" models misreading a large model's instructions was cited as a failure mode.
- Anthropic [P] — [multi-agent research system](https://www.anthropic.com/engineering/multi-agent-research-system): "most coding tasks involve fewer truly parallelizable tasks than research", and multi-agent setups "burn through tokens fast" (about 15× chat).
- Morph's own v2 table shows a slower run with the subagent (545 s vs 518 s). [V/S] — [YC launch](https://www.ycombinator.com/launches/PZx-warpgrep-v2-code-search-subagent-1-on-swe-bench-pro)
- Chroma "Context Rot" [P, independent but vendor-adjacent] — [trychroma.com](https://www.trychroma.com/research/context-rot):
  - Across 18 LLMs, "model performance consistently degrades with increasing input length".
  - "Even a single distractor reduces performance."
  - On LongMemEval, focused prompts (~300 tokens) scored significantly higher than full prompts (~113k tokens) for all models.
  - Exact accuracy values appear only in charts.
- Anthropic: context has "diminishing marginal returns"; recall decreases as context grows. [P] — [context engineering](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)

### Inferences
- A subagent needs high **recall**: a missed file means the main agent searches anyway (wasted time) or edits the wrong place (wasted accuracy). The SHERLOC threshold result suggests gating, meaning the subagent should report a confidence and pass only confident findings.
- A summary that is too short is the main way details get lost. Returning file and line ranges with raw snippets is safer than a prose diagnosis for strong main models, because MiniMax lost accuracy with injected diagnoses.

### Gaps
- I found no study isolating "subagent summary dropped a needed detail" as a measured failure rate.

## 4. Economics and break-even

### Takeaway
At late-2026 prices with caching, the main agent's exploration costs on the order of $0.10–0.40 per task. Re-reading cached context is very cheap (0.05× input on Opus/Sonnet 5.5), so money savings per developer are modest. The main levers are time, rate and usage limits, and accuracy for weaker main models.

### Cited Findings (official prices, USD per million tokens)
- Anthropic [P] — [platform.claude.com/docs/en/about-claude/pricing](https://platform.claude.com/docs/en/about-claude/pricing):

  | Model | Input | 5m cache write | Cache read | Output |
  |---|---|---|---|---|
  | Opus 5.5 | $4 | $5 | $0.20 (0.05×) | $20 |
  | Sonnet 5.5 | $2 | — | $0.10 (0.05×) | $10 |
  | Sonnet 4.6 | $3 | — | $0.30 | $15 |
  | Fable 5.2 | $8 | — | $0.20 (0.025×) | $40 |
  | Haiku 5.5 (≤100k prompt) | $0.10 | — | $0.01 | $0.50 |

  - A 5-minute cache write costs 1.25× input and pays off after one read.
  - Claude 4.7+ tokenizer produces "approximately 30% more tokens" for the same text.
- OpenAI, standard tier, ≤272K context [P] — [developers.openai.com pricing](https://developers.openai.com/api/docs/pricing):

  | Model | Input | Cached input | Output |
  |---|---|---|---|
  | gpt-6.2-astra | $8 | $0.40 | $40 |
  | gpt-6.2-sol | $2 | $0.10 | $10 |
  | gpt-5.4 | $2.50 | $0.25 | $15 |
  | gpt-5.4-mini | $0.75 | $0.075 | $4.50 |
  | gpt-5.3-codex | $1.75 | $0.175 | $14 |

### Break-even model [E — all inputs are assumptions]
**Cost per task (Opus 5.5 main agent).**
- Assume exploration adds N_new = 30k fresh tokens (written to cache), causes R = 300k cumulative cache-read tokens over the exploration turns, and emits O = 5k output tokens. These are roughly consistent with SHERLOC's ">320k tokens" localization.
- Cost = 30k×$5 + 300k×$0.20 + 5k×$20 per 1M = $0.15 + $0.06 + $0.10 = **≈$0.31/task**.
- If a subagent removes 37% of that (SHERLOC mean), the direct saving is about $0.11. If the 23% total-token cut applies to a whole task of about $1–2 (Bai et al. measured $1.86 average), the saving is about **$0.25–0.45/task**.
- At 20 tasks/day × 21 days = 420 tasks/month, that is roughly **$45–190/month**, before the subagent's own cost. A local model costs electricity and hardware; Haiku 5.5 would cost cents.
- On Sonnet 5.5 the savings halve. With heavier caching, exploration is cheaper still.

**Time.**
- Let T_s be the main agent's search time, T_r the main agent's residual verification after receiving results, T_sub the subagent time, and p the probability the subagent misses, forcing a full search.
- Expected time with the subagent is T_sub + (1−p)·T_r + p·(T_sub-wasted + T_s). It saves time iff **T_sub < (1−p)·(T_s − T_r)**, simplifying by treating a miss as the full cost T_s.
- Example: T_s = 120 s (≈15 serial turns × 8 s; turn time assumed), T_r = 30 s, p = 0.2 → **T_sub < 72 s**. With p = 0.4 → T_sub < 54 s.
- A local model doing 4–6 turns must therefore average under ~10–15 s per turn including prefill of tens of thousands of tokens. On consumer hardware, prefill speed, not decode speed, is likely the binding constraint (not measured here).

**Accuracy.**
- SHERLOC suggests findings must clear a quality bar. Below it, the resolve rate fell 7 pp.
- A local subagent whose file-level recall is below the main agent's own (Claude Code/Codex explorers reach 48–50% downstream in SWE-Explore, against Oracle 59.7%) is likely to cost accuracy on a strong main model.

### Inferences
- Cache-read discounts (0.025–0.1×) mean that the main agent *re-reading* already-explored files is cheap. The subagent saves money mainly by keeping **new** exploration tokens and output out of the main context, and by shortening the trajectory.
- On flat-rate subscriptions, the dollar saving is zero. The benefit becomes usage-limit headroom, which is proportional to the token cut (≈20–40%).

### Gaps
- No source gives measured prefill/decode latency of a local 7–30B model running an agentic search loop on typical developer hardware. Any time estimate for a *local* subagent is unverified.
- Subscription usage-limit accounting (how cached tokens count) was not checked.

## 5. Where a local subagent plausibly helps, and where not

### Takeaway
It is most promising for large or unfamiliar repositories, weaker or cheaper main models, privacy/offline use, and rate- or usage-limited plans. It is least promising for small repositories, strong frontier main agents with good caching, and tasks where the main agent must reason about the code it reads anyway.

### Cited Findings
- Gains are largest where main-model localization is weak: +8–12 pp for 30–80B models, about 0 or negative for 480B/MiniMax. [P] — [SHERLOC](https://arxiv.org/pdf/2606.24820)
- Token use and repeated file views are model-specific (about 50% repeats in high-cost models), so verbose explorers benefit more. [P] — [arXiv 2604.22750](https://arxiv.org/pdf/2604.22750v2)
- Agentic explorers beat static retrieval, and differences between strong general agents are minor. [P] — [SWE-Explore](https://arxiv.org/html/2606.07297)
- Embedding retrievers reach only Recall@10 ≈0.31–0.47 on Agent Retrieval Bench (225 samples; Qwen3-Embedding-4B MRR 0.2455). [P] — [Agent Retrieval Bench blog](https://agent-retrieval-bench.github.io/blog.html)

### Inferences [E]
- **Helps:**
  - Monorepos or unfamiliar code where T_s is minutes.
  - Main models on Sonnet/mini/open-weight tiers.
  - Hitting rate or usage limits.
  - Code that must not leave the machine. Only the search phase becomes local; the main model still sees the snippets.
  - Many parallel tasks.
- **Unlikely to help:**
  - Small repositories, where 2–3 grep calls suffice.
  - Strong frontier main agents with caching, where exploration costs about $0.1–0.3 per task.
  - Bug fixes where reading the code *is* the reasoning.
  - Slow local hardware where T_sub exceeds the break-even bound.

### Gaps
- No controlled study compares a *local* small-model search subagent against the same main agent searching itself, measuring wall-clock time, cost and resolve rate together. The right next step is to measure this directly: same tasks, same main model, record T_s, T_sub, p and resolve rate.
