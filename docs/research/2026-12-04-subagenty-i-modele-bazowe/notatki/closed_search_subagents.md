# Specialized code-search subagents in commercial coding agents (state as of 2026-12-04)

Labels: **[P]** = primary source read (page fetched); **[V]** = vendor claim (vendor's own page, sometimes seen only through a search summary); **[S]** = secondary (third-party blog, issue tracker, aggregator); **[NF]** = not found.

## Claude Code: Explore and the other built-in subagents

### Takeaway
Explore is a read-only search subagent. Since v2.1.198 (week of 2026-06-29) it no longer defaults to Haiku. It now inherits the session model, capped at Opus. Anthropic publishes no numbers on token or time savings. The documented complaints are about which model it runs on, context overflow and token use, not about how accurate it is.

### Cited Findings
- **Model** [P]. The week-27 changelog (2026-06-29 to 07-03, v2.1.195 to v2.1.201) says: "The built-in Explore agent now inherits the main session's model (capped at Opus) instead of running on Haiku". — [Claude Code What's New W27](https://code.claude.com/docs/en/whats-new/2026-w27)
- **Model per provider** [P]. The current subagent docs say Explore runs on the Opus model that the `opus` alias resolves to for a subscription, a Console account or an `ANTHROPIC_BASE_URL` gateway. It stays on a different model on Bedrock, Vertex and Foundry. A user subagent named `Explore` with `model: haiku` restores the cheap model. — [Claude Code docs: Subagents](https://code.claude.com/docs/en/sub-agents)
- **Tools and inputs** [P]. Explore has Bash and MCP tools and no Edit, Write or NotebookEdit. Claude passes a thoroughness level: "quick", "medium" or "very thorough". To "keep research fast and inexpensive", Explore starts without CLAUDE.md and without the git status snapshot. — [Subagents docs](https://code.claude.com/docs/en/sub-agents)
- **How results return** [P]. Each subagent runs in its own context window and "returns only the summary". The output is free-text prose, not structured file and line spans. Since v2.1.198, subagents run in the background by default, and their results arrive as a completion notification. Explore and Plan may finish without an agent ID, so they cannot be resumed. — [Subagents docs](https://code.claude.com/docs/en/sub-agents); [W27](https://code.claude.com/docs/en/whats-new/2026-w27)
- **Other built-in subagents** [P]:
  - Plan: read-only, inherits the parent model.
  - general-purpose: all tools, parent model.
  - claude-code-guide and web-fetch: Haiku.
  - statusline-setup: Sonnet.
  - `CLAUDE_CODE_DISABLE_EXPLORE_PLAN_AGENTS=1` removes Explore and Plan.
  - Subagent requests count toward the same usage limits as the main session.
  - Source: [Subagents docs](https://code.claude.com/docs/en/sub-agents)
- **Complaints** [S, GitHub issues]:
  - On Haiku, Explore overflowed with large MCP tool surfaces and failed with "Prompt is too long". — [issue 45357 mirror](https://claudeissues.com/issue/45357-explore-agent-defaults-to-haiku-overflows-with-real-world-mcp-setups); [issue 50284 mirror](https://claudeissues.com/issue/50284-explore-subagent-always-fails-with-prompt-is-too-long-when-many-mcp-servers-are)
  - A report that Explore inherited Opus despite docs saying Haiku. — [issue 29768 mirror](https://claudeissues.com/issue/29768-bug-explore-subagent-inherits-parent-model-opus-instead-of-using-haiku-as-docume)
  - A docs-lag issue after the change. — [GH #72940](https://github.com/anthropics/claude-code/issues/72940)
  - Reports that usage limits drain fast with an Opus orchestrator plus Haiku subagents. — [issue 52502 mirror](https://claudeissues.com/issue/52502-bug-session-weekly-token-limits-deplete-disproportionately-fast-with-opus-orches)
- **Single-project measurement** [S]. In one author's project, 36% of Haiku subagent calls had 1k to 40k input tokens. — [DEV post](https://dev.to/constmirin/36-of-your-claude-code-subagents-are-running-on-haiku-16f6)
- **Latency claim by a competitor** [V, Morph]. "Median WarpGrep codebase search takes 5s end to end compared to 75s for the Claude Code Explore subagent". No method is given. — [Morph comparison](https://www.morphllm.com/comparisons/swe-grep-vs-warpgrep) (seen only through a search summary)

### Inferences
- Explore is not a specialized model. It is a prompt, a tool restriction and a context trim on a general model. That is cheap to replicate locally: run the same harness with an open model and compare.
- Because the default model moved from Haiku to the session model, any 2025 measurement of Explore's cost or speed does not describe Explore as of 2026-12. A benchmark should pin the version and the model explicitly.

### Gaps
- [NF] Any Anthropic-published accuracy, latency or token-savings number for Explore.
- [NF] The internal Explore system prompt and any turn or budget limit, beyond the three thoroughness levels.

## Windsurf / Devin Fast Context: SWE-grep and SWE-grep-mini (Cognition)

### Takeaway
These are RL-trained retrieval models served on Cerebras, with a fixed budget of 4 turns and 8 parallel calls per turn. They return files with line ranges. Cognition reports results on its own private eval, and the exact scores appear only in charts. There is no public API, so a third party cannot benchmark them directly.

### Cited Findings
- **Basics** [P]. Post dated 2025-10-16. SWE-grep is trained with multi-turn RL. SWE-grep-mini is distilled from it and then given more RL. The base models are not named. — [Cognition blog](https://cognition.com/blog/swe-grep)
- **Budget and tools** [P]. At most 4 turns: 3 to explore and 1 to answer. Up to 8 parallel tool calls per turn. Tools are a restricted grep, read and glob, run multi-threaded and with indexing. An ablation found that going from 4 to 8 parallel calls cut turns from 6 to 4 with equal quality. Output is a list of files and line ranges. — [Cognition blog](https://cognition.com/blog/swe-grep)
- **Speed** [V]. SWE-grep-mini runs at more than 2,800 tok/s and SWE-grep at more than 650 tok/s, against 140 tok/s for Haiku 4.5. Cognition calls this "20x" and "4.5x". The models are served on Cerebras. Cognition uses a "5-second flow window" as its latency target. — [Cognition blog](https://cognition.com/blog/swe-grep)
- **Eval** [P/V]. The "Cognition CodeSearch Eval" is built from real repositories, user queries and labelled ground-truth files and line ranges. It is not public. The metric is weighted F1 with β=0.5, which favours precision. The reward is the average of file-level and line-level F1.
  - Cognition claims the models match or beat frontier models and are an order of magnitude faster. The numbers appear only in charts.
  - Downstream: a SWE-bench Verified subset with Sonnet 4.5 as the main agent solved the same number of tasks in "significantly lower" time.
  - The authors call the Claude Code and Cursor CLI latency comparison "a demo, not a rigorous benchmark".
  - Source: [Cognition blog](https://cognition.com/blog/swe-grep)
- **Availability** [P]. Rolled out in Windsurf (Cmd+Enter forces Fast Context), with a playground at playground.cognition.ai. Planned for Devin, DeepWiki and Windsurf Tab. No API is mentioned. — [Cognition blog](https://cognition.com/blog/swe-grep)
- **Third-party measurement** [V, competitor]. Morph lists SWE-grep at about 0.72 F1 on a "SWE-Bench F1" set against WarpGrep at 0.73. — [Morph comparison](https://www.morphllm.com/comparisons/swe-grep-vs-warpgrep) (seen only through a search summary; methodology not seen)

### Gaps
- [NF] An API, pricing, or benchmarking terms for SWE-grep.
- [NF] Exact F1 values in the text, and any independent replication.

## Morph WarpGrep

### Takeaway
WarpGrep is the most benchmarkable closed search subagent. It has a public paid API, a TypeScript SDK, a CLI, skills and an MCP server, and a free tier. Its design copies SWE-grep's 4-turn, 8-parallel-call budget and its F0.5 reward. All published numbers are Morph's own, and they are internally inconsistent across pages.

### Cited Findings
- **v2 design** [P]. Post dated 2026-02-23.
  - An RL-trained subagent with its own context window, using up to 4 turns and 8 parallel calls per turn (up to 32 calls in total).
  - Output is `(file, [start_line, end_line])` spans.
  - Reward is weighted F1 with β=0.5.
  - Speed is "about 2,500 tok/s", and typical searches finish in under 4 s.
  - The base model is not named.
  - Source: [Morph blog: WarpGrep v2](https://www.morphllm.com/blog/warpgrep-v2.md)
- **SWE-Bench Pro, with vs. without WarpGrep** [V]:
  - Opus 4.6: 55.4% to 57.5%.
  - Codex 5.3: 56.0% to 59.1%.
  - MiniMax 2.5: 55.4% to 57.6%. The stated delta of "+3.7" does not match these figures, which differ by 2.2.
  - With Opus 4.6, cost fell from $3.06 to $2.51 per task (-15.6%), and time from 618 s to 445 s (-28%).
  - Source: [Morph blog](https://www.morphllm.com/blog/warpgrep-v2.md)
- **Other Morph figures** [V, seen only through search summaries]:
  - 39% fewer input tokens, 26% fewer turns, and solve rate up from 74.4% to 81.9%. The sources disagree on the main model: one says MiniMax 2.5, another says Claude 4.5 Opus.
  - 73.0% F1 in 3.8 steps.
  - About 900 tok/s on B200, which conflicts with the 2,500 tok/s claim.
  - Sources: [Morph benchmarks](https://morphllm.com/benchmarks/warp-grep); [Morph comparison](https://www.morphllm.com/comparisons/swe-grep-vs-warpgrep); [YC launch](https://www.ycombinator.com/launches/PZx-warpgrep-v2-code-search-subagent-1-on-swe-bench-pro). The benchmarks page returned HTTP 429 to direct fetch.
- **Docs** [P]:
  - Natural-language query in. Output is `{success, contexts:[{file, content}]}`.
  - Uses no embeddings and no index. Needs a local ripgrep.
  - Typically under 6 s and about 3.8 steps per search.
  - Supports GitHub-repo search in the cloud, streaming, and remote sandboxes (E2B, Vercel, Cloudflare).
  - TypeScript SDK `@morphllm/morphsdk`. Python uses the raw API protocol.
  - Source: [Morph docs: WarpGrep](https://docs.morphllm.com/sdk/components/warp-grep/index)
- **Pricing** [P/V]. Docs list $0.80 per 1M input and output tokens. The pricing page lists model `morph-warp-grep-v2.1` at the same rate, plus 200 free requests per month. Another Morph page shows "$0.80/100K", so the unit is uncertain. — [Morph docs](https://docs.morphllm.com/sdk/components/warp-grep/index); [Morph pricing](https://morphllm.com/pricing); [Morph dedicated](https://www.morphllm.com/dedicated)
- **MCP** [V]. The recommended route is the CLI plus skills (`morph install`). An MCP server, described as "legacy", exposes `codebase_search`, `github_codebase_search` and `edit_file`, and is installed with `morph install --mcp`. — [Morph MCP quickstart](https://docs.morphllm.com/mcpquickstart)
- **Independent** [S]. A blog walkthrough wires WarpGrep into Codex CLI through MCP. It is an integration guide, not an evaluation. — [codex.danielvaughan.com](https://codex.danielvaughan.com/2026/05/12/codex-cli-warpgrep-mcp-rl-code-search-subagent-morph/)

### Gaps
- [NF] Terms of service on publishing benchmarks (not read). The base model and the training data.
- [NF] Any third-party accuracy evaluation.

## Relace Fast Agentic Search (FAS / relace-search)

### Takeaway
FAS is a SWE-grep-inspired RL search model. It is the only one here that can be called as a raw model through an OpenAI-compatible endpoint and OpenRouter. That makes it directly benchmarkable, but only inside Relace's exact harness.

### Cited Findings
- **Training and tools** [P]:
  - On-policy RL with verl on one 8xH200 node: 3 epochs on 3.2k examples, about 1.5 days.
  - The reward is F-score plus a parallelism penalty that has no effect up to 4 turns and decays linearly to zero at 24 turns.
  - Tools: `view_file`, `view_directory`, `grep_search`, `bash`, `report_back`.
  - 4 to 12 parallel calls per turn. About 200 tok/s.
  - Source: [Relace blog (reader mirror)](https://hn.jakechampion.name/reader/https://www.relace.ai/blog/fast-agentic-search)
- **Eval** [P/V]:
  - 889 held-out items: 465 from agent traces and 424 from GitHub PRs.
  - About 4x lower latency, with accuracy "close to Claude 4.5 Sonnet". Exact F1 is given only in a figure.
  - Turns fell from 20 to 5 on one set and from 10 to 4 on the other.
  - On SWE-bench Verified with an oracle: 71.4% vs 72.0% solved, 7m01s vs 7m44s median time, 890M vs 1.03B tokens.
  - Source: [Relace blog](https://hn.jakechampion.name/reader/https://www.relace.ai/blog/fast-agentic-search)
- **Access** [V]:
  - Priced at $1 per 1M input and $3 per 1M output tokens.
  - Served as `relace/relace-search` on OpenRouter.
  - The docs warn that quality degrades if you deviate from the exact prompt and tool schemas.
  - Sources: [OpenRouter](https://openrouter.ai/models/relace/relace-search); [Relace docs](https://docs.relace.ai/docs/fast-agentic-search/agent)

### Gaps
- [NF] The publication date of the Relace blog post and the base model.

## Cursor, Codex CLI, Augment, Amp, Copilot, Cline/Roo, Factory

### Takeaway
None of these vendors publishes a dedicated RL search-subagent model with an API, except Augment, which sells its context engine as an MCP service. The published numbers are vendor-only A/B tests or task-quality claims.

### Cited Findings
- **Cursor semantic search** [V, 2025-11-06]:
  - Cursor's own embedding model is trained from agent traces.
  - Codebase-question accuracy rose by an average of 12.5%, ranging from 6.5% to 23.5% by model.
  - Online A/B: +0.3% code retention overall and +2.6% on repos with 1,000 or more files. Dissatisfied follow-ups were 2.2% higher without semantic search.
  - Grep plus semantic search works best.
  - Source: [Cursor blog: semsearch](https://cursor.com/blog/semsearch)
- **Cursor Instant Grep** [V, 2026-03-23]:
  - A local sparse n-gram index for regex search, aimed at removing roughly 15 s ripgrep waits in monorepos. Shipped as a beta in Cursor 2.1.
  - About 13 ms per search, per a secondary report.
  - A forum report from May 2026 says the indexed backend can return empty results without falling back to direct search.
  - Sources: [Cursor blog](https://cursor.com/blog/fast-regex-search); [AIM, secondary](https://analyticsindiamag.com/ai-news/cursor-delivers-99-faster-ai-code-search-with-instant-grep); [Cursor forum](https://forum.cursor.com/t/index-repositories-for-instant-grep-is-broken/162160)
  - [NF] A dedicated Cursor search-subagent model. A forum thread asks for one. — [Cursor forum](https://forum.cursor.com/t/do-we-need-dedicated-fast-and-cheap-model-for-explore-agents/166095)
- **OpenAI Codex CLI** [S]:
  - Search goes through the shell. The docs reportedly steer the model to prefer `rg` and use no embeddings.
  - Subagent delegation has existed since v0.107.0, with summaries returned to the parent.
  - An embedding index was proposed in GitHub issue #5181. Whether it shipped is not confirmed.
  - Sources: [codex.danielvaughan.com](https://codex.danielvaughan.com/2026/08/13/deep-agentic-search-vs-semantic-search-repository-code-qa-codex-cli-subagent-delegation-context-rot/); [GH #5181](https://github.com/openai/codex/issues/5181)
- **Augment Context Engine** [V]:
  - Available as an MCP server, GA in February 2026.
  - Augment claims more than 70% better agent output for Claude Code, Cursor and Codex, measured on 300 Elasticsearch PRs with 900 attempts. It reports +80% for Claude Code with Opus 4.5.
  - On Terminal Bench 2.0 with Opus 4.7: 33% lower spend and 32% fewer tokens.
  - Auggie scored 51.80% on SWE-bench Pro.
  - The scoring method is not fully published.
  - Sources: [Augment changelog](https://www.augmentcode.com/changelog/context-engine-mcp-in-ga); [Augment product page](https://www.augmentcode.com/product/context-engine-mcp); [Augment SWE-bench Pro](https://www.augmentcode.com/blog/auggie-tops-swe-bench-pro)
- **Sourcegraph Amp** [V]. The "Librarian" subagent (October 2025) searches public and private GitHub code. Its model is not named. Sourcegraph separately sells Deep Search and an MCP server. — [Amp news](https://ampcode.com/news/librarian); [Sourcegraph Deep Search](https://sourcegraph.com/docs/deep-search.md)
- **GitHub Copilot** [V]:
  - The coding agent got a semantic code search tool on 2026-03-17. GitHub reports 2% less task time with unchanged quality.
  - GitHub's in-house code embedding model (2025) raised its embedding score from 0.362 to 0.498.
  - Sources: [GitHub changelog](https://github.blog/changelog/2026-03-17-copilot-coding-agent-works-faster-with-semantic-code-search/); [GitHub blog](https://github.blog/news-insights/product-news/copilot-new-embedding-model-vs-code/)
- **Cline and Roo Code** [V]. Cline deliberately does no indexing and reads files directly. Roo offers an opt-in Tree-sitter, embeddings and Qdrant `codebase_search` tool. Neither publishes numbers. — [Cline blog](https://cline.bot/blog/why-cline-doesnt-index-your-codebase-and-why-thats-a-good-thing); [Roo docs](https://docs.roocode.com/features/codebase-indexing)

### Gaps
- [NF] Factory: nothing on its retrieval component. It was not searched because of the tool budget.
- [NF] Cursor's base model for retrieval and any Cursor API for search.
- [NF] Amp's Librarian model.

## Cross-cutting: vendor-only vs. independent; head-to-head benchmarks

### Takeaway
No public, shared, independently run benchmark compares SWE-grep, WarpGrep, Relace FAS, Claude Code Explore and Cursor head to head. Every number found is vendor-reported. The closest thing to a comparison is competitor tables published by Morph.

### Cited Findings
- Cognition's eval is private. Morph's and Relace's evals are self-run. Augment, Cursor and GitHub report internal A/B or task-quality results. — sources above.
- Morph's pages compare WarpGrep with SWE-grep and Explore without a published methodology. — [Morph comparison](https://www.morphllm.com/comparisons/swe-grep-vs-warpgrep)
- **Shared design pattern** [P]. A small RL model, 4 or more turns, about 8 parallel grep/read calls per turn, file and line-span output, and an F0.5 reward. Cognition and Morph both state this pattern, and Relace cites SWE-grep as its inspiration. — [Cognition](https://cognition.com/blog/swe-grep); [Morph](https://www.morphllm.com/blog/warpgrep-v2.md); [Relace](https://hn.jakechampion.name/reader/https://www.relace.ai/blog/fast-agentic-search)

### Inferences
- **Feasible to benchmark against an open local model:** WarpGrep (API, about $0.80 per 1M tokens, 200 free requests per month), Relace FAS (OpenRouter, $1/$3 per 1M tokens), Augment (MCP), and Claude Code Explore (run the CLI and pin the model).
- **Not feasible:** SWE-grep, which is in-product only, and Cursor.
- A fair metric is file and line F0.5 on file-span output plus wall-clock time. Explore returns prose, so its output would need span extraction before it can be scored this way.

### Gaps
- [NF] Benchmarking clauses in Morph's, Relace's and Augment's ToS. These were not read.
