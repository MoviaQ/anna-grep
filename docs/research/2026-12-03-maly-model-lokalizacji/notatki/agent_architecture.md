# Architecture and tool design of fast code-search subagents (small local model, <=4 turns, <=8 parallel read-only calls)

Confidence labels: [P] primary source (vendor doc, paper) fetched; [S] secondary (search snippet or third-party summary); [U] unverified. About 20 tool calls were used; several questions only partly covered (see Gaps).

## 1. How do SWE-grep, WarpGrep, Explore, Cursor, Codex, OpenCode, Aider, and research systems structure tools and loops? Documented budgets, tool sets, output formats

### Takeaway
The two fast-subagent products closest to the target design (SWE-grep and WarpGrep) both use exactly "4 turns, 8 parallel calls, tools = grep/read/glob-or-listDir, output = file + line ranges". The open small-model research (CodeScout, colgrep paper) confirms that tiny RL/SFT-trained models (1.7B-14B) can do this with a terminal/grep-style tool plus a structured `finish` call.

### Cited Findings
- SWE-grep budget: up to 4 serial turns (3 explore + 1 answer), up to 8 parallel tool calls per turn; agentic search normally takes 10-20 serial turns [P] — [Cognition SWE-grep](https://cognition.com/blog/swe-grep)
- SWE-grep tool set: restricted grep, read, glob; chosen for cross-platform support (including Windows) and safety; tool calls optimized with indexing and multi-threading [P] — [Cognition SWE-grep](https://cognition.com/blog/swe-grep)
- SWE-grep output: list of files with line ranges, not a free-form summary (objectively gradable) [P] — [Cognition SWE-grep](https://cognition.com/blog/swe-grep)
- SWE-grep training: multi-turn RL; SWE-grep-mini distilled from SWE-grep then more RL. Reward = mean of weighted F1 for file retrieval and for line retrieval; eval metric F-beta with beta=0.5 (precision over recall). Malformed tool calls/answers get zero reward, format reward dropped, advantages scaled by average calls per turn because small models duplicated calls [P] — [Cognition SWE-grep](https://cognition.com/blog/swe-grep)
- SWE-grep speed: served on Cerebras; mini >2,800 tok/s, full >650 tok/s vs Claude Haiku 4.5 at 140 tok/s; 5-second "flow window" latency target [P, vendor claim] — [Cognition SWE-grep](https://cognition.com/blog/swe-grep)
- SWE-grep context rationale: precision prioritized because polluting the main agent's context is worse than omitting some; missing context can be recovered with a few more searches; >60% of first turn in trajectories was spent on retrieval [P] — [Cognition SWE-grep](https://cognition.com/blog/swe-grep)
- WarpGrep: tools `grep` (ripgrep output `path:line:content`, `-C 1`, requires `rg`), `read` (raw content, SDK adds line numbers), `listDir` (one path per line, from `find`); "multiple turns, 8 parallel tool calls per turn"; fails with "Search did not complete" if `finish` is not called within 4 turns [P] — [Morph WarpGrep docs](https://docs.morphllm.com/sdk/components/warp-grep/tool)
- WarpGrep result object: `success`, `contexts[]` (file + content), `summary`, `error`; default timeout 30000 ms (`MORPH_WARP_GREP_TIMEOUT`); default excludes for deps, build output, caches, VCS, lockfiles, minified files, source maps, binaries [P] — [Morph WarpGrep docs](https://docs.morphllm.com/sdk/components/warp-grep/tool)
- WarpGrep claim: on SWE-Bench Pro, Opus was 15.6% cheaper and 28% faster with WarpGrep [P, vendor claim]; underlying model not named on the page — [Morph WarpGrep docs](https://docs.morphllm.com/sdk/components/warp-grep/tool)
- Claude Code Explore: built-in read-only-ish subagent; own fresh context window, skips CLAUDE.md and git status for fast startup; returns only a summary to the main agent; thoroughness levels quick/medium/very thorough; tools include Bash and MCP tools but exclude Edit/Write/NotebookEdit (docs note Bash can still modify files); no documented per-invocation turn limit; model is Opus alias for subscription/Console/gateway users, overridable by defining a user/project subagent named `Explore` with `model: haiku`; subagents run in parallel (default at least 20 concurrent) [P] — [Claude Code subagents docs](https://code.claude.com/docs/en/sub-agents)
- Aider repo map: files as nodes, dependency edges, graph-ranking to keep the most relevant parts within `--map-tokens` (default 1k); size adjusts dynamically (can grow when no files are in chat); format = file -> key symbols with signatures, `⋮...` for omitted code [P] — [Aider repomap docs](https://aider.chat/docs/repomap.html)
- CodeScout (1.7B/4B/14B Qwen3): single Terminal tool (rg, grep, find, sed...) + `LocalizationFinish` structured output; reward = sum of file, module, function F1 (14B adds a binary finish-within-limit term to fix collapse); 4-turn limit for most models (4B trained with 6); predictions are a variable-length set, not top-K; GSPO in SkyRL, 39K SWE-Smith instances [P] — [CodeScout](https://arxiv.org/html/2603.17829v1)
- Colgrep small-agent paper (arXiv 2610.05099): students Qwen3-1.7B, MiniCPM5-1B, LFM2.5-1.2B; tools = `colgrep` (query + optional path/include/regex pattern), read-only `terminal`, `finish` (file paths, `file:START-END` ranges, or `Class.method`); up to 10 turns and at most 5 parallel calls per turn; malformed calls get corrective feedback and up to 3 retries; budget reminder near the end, rescue prompt if no `finish`, fallback to inspected files [P] — [Small Agents with Semantic Search](https://arxiv.org/html/2610.05099v1)
- RepoNavigator: single `jump(file_path, symbol[, index])` tool over Pyright; tool calls capped at 12; Qwen2.5 7B/14B/32B trained with GRPO [P] — [RepoNavigator](https://arxiv.org/html/2512.20957v5)
- LocAgent: graph of files/classes/functions with dependencies, language-specific parsers, pre-indexing, three tools, fixed top-K (typically 5) output per CodeScout's description; claims ~86% cost reduction with fine-tuned Qwen2.5-Coder-32B [P for CodeScout's characterization; S for cost claim] — [CodeScout](https://arxiv.org/html/2603.17829v1); [LocAgent via search summary](https://arxiv.org/html/2503.09089v1)
- CoSIL: training-free, indexing-free, iterative function-level call-graph search; reports Top-1 43% (Lite) / 44.6% (Verified) with Qwen2.5-Coder-32B [S] — [CoSIL](https://arxiv.org/html/2503.22424v2)
- OrcaLoca: priority scheduling, relevance-scored action decomposition, distance-aware context pruning; 65.33% function match on SWE-bench Lite [S] — [OrcaLoca](https://arxiv.org/html/2502.00350v2)
- SweRank: retrieve-and-rerank (SweRankEmbed 7B bi-encoder + SweRankLLM listwise reranker), SweLoc dataset; SweRank+ (Dec 2025) adds multilingual and an iterative agent variant [S] — [SweRank](https://arxiv.org/html/2505.07849v1); [SweRank+](https://arxiv.org/html/2512.20482v1)

### Inferences
- A 4-turn / 8-parallel-call budget is the de facto industry design point (two independent vendors), so the target budget is well precedented. Turn 1 should be broad parallel grep/glob fan-out, turns 2-3 bounded reads to confirm, turn 4 `finish`.
- Structured `finish` with ranges (SWE-grep, CodeScout, colgrep paper) is the common output contract; it is also exactly what a main agent can consume without re-reading.

### Gaps
- Cursor's and Codex CLI's/OpenCode's own internal search tool designs and budgets: not found (only Cursor's semantic-search blog and MCP config pages surfaced).
- Exact LocAgent, OrcaLoca, CoSIL tool lists and turn budgets: not read beyond search summaries.
- WarpGrep's model identity and size: not found.

## 2. What does each retrieval component add and cost? Ablations (grep-only vs +semantic vs symbol tools); memory/index costs

### Takeaway
For small models, adding a local late-interaction semantic search tool (colgrep) beat grep-only at every training stage in the one direct ablation found (large gain before training, small after RL). A single precise symbol-jump tool beat a larger multi-tool set for RL-trained 7B models, but only in Python. Index memory/build cost numbers are mostly not published.

### Cited Findings
- Direct ablation, Qwen3-1.7B file F1 (SWE-bench Lite, grep / colgrep): base 18.75 / 34.51; weighted SFT 50.13 / 55.09; +RL 63.75 / 67.29. Multi-SWE-bench Flash: base 12.38 / 29.39; SFT 32.84 / 44.58; +RL 50.16 / 54.00 [P] — [arXiv 2610.05099](https://arxiv.org/html/2610.05099v1)
- Same paper, latency: CPU mean end-to-end per trajectory 36.08 s -> 20.18 s (-44.1%); GPU 2.15 s -> 1.92 s (-10.6%); trajectory 7,857 -> 5,574 tokens (-29.1%); LLM share of CPU latency 99.2% (grep) vs 95.7% (colgrep); hardware: llama.cpp BF16 GGUF on Xeon CPU, colgrep on 4 threads [P] — [arXiv 2610.05099](https://arxiv.org/html/2610.05099v1)
- Same paper: reference models DeepSeek-V4-Flash 63.96 / 59.12 and Qwen3-32B 63.50 / 54.02 file F1; RL-trained 1.7B ~ 67 on Lite (so the 1.7B student matches/exceeds 32B on Lite) [P] — [arXiv 2610.05099](https://arxiv.org/html/2610.05099v1)
- Colgrep internals: LateOn-Code-edge 17M params default (full LateOn-Code 149M), ONNX Runtime int8, tree-sitter chunking into functions/methods/types, regex/SQL pre-filter then semantic ranking, memory-mapped index in Next-Plaid + SQLite, incremental updates by content hash; index build time and memory not given [P] — [LightOn blog](https://blog.lighton.ai/blog-posts/lateon-code-colgrep-lighton-unveils-state-of-the-art-code-retrieval-models-and-code-search-tooling)
- MTEB Code average: BM25 44.41; LateOn-Code-edge 66.64 (57.50 pre-trained); LateOn-Code 74.12 [P, vendor] — [LightOn blog](https://blog.lighton.ai/blog-posts/lateon-code-colgrep-lighton-unveils-state-of-the-art-code-retrieval-models-and-code-search-tooling)
- With Claude Code/Opus 4.5 on 135 questions colgrep won 70% of judged comparisons with 56% fewer search operations; weak spot: TRL repo where descriptive identifiers favour grep [P, vendor, LLM-judged] — [LightOn blog](https://blog.lighton.ai/blog-posts/lateon-code-colgrep-lighton-unveils-state-of-the-art-code-retrieval-models-and-code-search-tooling)
- Package docs: default colgrep mode fuses ColBERT results with FTS5 trigram keyword results via Reciprocal Rank Fusion (`--semantic-only` disables) [S] — [colgrep crate docs](https://docs.rs/crate/colgrep/1.5.3)
- Cursor: semantic search gives on average 12.5% higher answer accuracy (6.5-23.5% by model) on its internal benchmark; online A/B: +0.3% code retention, +2.2% dissatisfied follow-ups without it; Cursor recommends combining semantic search and grep [P, vendor] — [Cursor semsearch blog](https://cursor.com/blog/semsearch)
- Symbol tool ablation (RepoNavigator, Qwen2.5-7B, function-level IoU): `jump` only 24.28; adding GetClass/GetFunc/GetStruc dropped it to 13.71; RL-trained 7B 26.43 vs LocAgent 10.31 and CoSIL 8.07 (training-free, same size) [P] — [RepoNavigator](https://arxiv.org/html/2512.20957v5)
- CodeScout (bash-only) vs RepoNavigator, function-level F1 on Verified: CodeScout-14B 40.32 vs RepoNavigator-32B 34.09; on Pro 28.74 vs 20.72, but RepoNavigator-32B has higher file-level F1 on Pro (57.57 vs 53.63); CodeScout-4B beats RepoNavigator-14B, 1.7B slightly beats RepoNavigator-7B [P, cross-paper, authors of CodeScout] — [CodeScout](https://arxiv.org/html/2603.17829v1)
- RepoNavigator language-server cost: no direct cost/latency figure reported; limitations: dynamic imports/monkey patches; Python (Pyright) specific [P] — [RepoNavigator](https://arxiv.org/html/2512.20957v5); [CodeScout](https://arxiv.org/html/2603.17829v1)

### Inferences
- Gains from semantic search shrink with training (colgrep +15.8 F1 base, +5.0 after SFT, +3.5 after RL on Lite), but latency benefit on CPU stays large because fewer/shorter turns are needed. For an untrained or lightly trained small model, a semantic tool is worth more.
- Disagreement: RepoNavigator says "one tool is enough" (jump); CodeScout shows grep/terminal-only generalizes across languages and wins at function level; colgrep paper says semantic > grep. These are different benchmarks/metrics (IoU vs F1) and not directly comparable. Language-agnostic grep+read (+ optional colgrep) is the safest portable choice.
- A symbol/repo-map component (tree-sitter) has no direct small-model ablation found; its role is likely prompt-side orientation (Aider-style ~1k tokens), not a tool.

### Gaps
- Memory and index-build time for ripgrep (none needed), tree-sitter symbol index, BM25, dense embeddings, colgrep on a typical repo: not found in primary sources.
- Direct grep-only vs grep+BM25 vs repo-map ablations for small models: not found.
- SweRank exact numbers and parameter counts of rerankers: not retrieved.

## 3. Context management for small models (<=32k): truncation, caps, history, prompt design, constrained decoding

### Takeaway
Published systems cap tool output and enforce a budget reminder plus a structured finish; no source found documents grammar-constrained decoding for localization, but several systems get the same effect via zero-reward-on-malformed training and retry feedback.

### Cited Findings
- Colgrep paper eval context 32k tokens, up to 2,048 completion tokens per turn (1,024 in RL); colgrep returns top-k default 10, max 25; full multi-turn history kept, no summarization or truncation policy described; tool-output truncation not specified [P] — [arXiv 2610.05099](https://arxiv.org/html/2610.05099v1)
- RepoNavigator: tool responses capped at 10,240 tokens; overlong response is clipped, agent forced to stop and scores zero; cap of 12 calls with a message telling the agent to answer after the cap [P] — [RepoNavigator](https://arxiv.org/html/2512.20957v5)
- Budget reminders: CodeScout added a submission reminder before the last turn for closed models (otherwise often zero); colgrep paper injects a reminder and a rescue prompt [P] — [CodeScout](https://arxiv.org/html/2603.17829v1); [arXiv 2610.05099](https://arxiv.org/html/2610.05099v1)
- WarpGrep grep returns `-C 1` context lines only, with default excludes (lockfiles, minified, binaries) to keep outputs small [P] — [Morph WarpGrep docs](https://docs.morphllm.com/sdk/components/warp-grep/tool)
- SWE-grep: scaled advantages by calls per turn because small models duplicated calls; zero reward for malformed calls [P] — [Cognition SWE-grep](https://cognition.com/blog/swe-grep)
- Aider repo map default budget 1k tokens, ranks files by dependency graph [P] — [Aider repomap docs](https://aider.chat/docs/repomap.html)
- Claude Code MCP output: default cap 25,000 tokens (warning at 10,000; configurable by `MAX_MCP_OUTPUT_TOKENS`), larger results saved to file [S] — [search summary of Claude Code MCP docs](https://code.claude.com/docs/en/mcp?frame=0)

### Inferences
- With 8 parallel calls in a 32k window, each result needs a hard cap (suggest roughly 1-2k tokens per call, so a turn adds <=~10k); this is derived arithmetic, not a sourced number. Precision-first outputs (F-beta 0.5) justify truncating rather than flooding.
- Constrained decoding is a plausible way to remove format errors (single `finish` schema with `file`, `start`, `end`), but no evidence was found comparing it against retry/zero-reward approaches.

### Gaps
- History depth (e.g. H=2 results) policies: not found in any fetched source.
- llama.cpp grammar / outlines / xgrammar for tool calling in localization agents: not searched or not found.

## 4. Parallel tool calling: training, elicitation, effect, actual usage

### Takeaway
Only SWE-grep documents the effect: going from 4 to 8 parallel searches cut search turns from 6 to 4 at equal performance; parallelism emerged under RL without being rewarded directly.

### Cited Findings
- Ablation: 4 -> 8 parallel searches reduced turns 6 -> 4 with same performance [P, vendor, chart-only details] — [Cognition SWE-grep](https://cognition.com/blog/swe-grep)
- Reward does not explicitly reward parallel calls, but models learned to use more; small models duplicated calls, countered by advantage scaling [P] — [Cognition SWE-grep](https://cognition.com/blog/swe-grep)
- Colgrep paper caps at 5 parallel calls per turn within a 10-turn budget [P] — [arXiv 2610.05099](https://arxiv.org/html/2610.05099v1)

### Inferences
- Duplicate-call de-duplication in the harness (cache identical calls within a turn) is a cheap safeguard consistent with the observed duplication problem.

### Gaps
- Distribution of actual calls per turn: not reported in sources read.

## 5. Safety, portability, MCP packaging, how main agents consume results

### Takeaway
MCP gives the needed schema machinery (`inputSchema`, optional `outputSchema` + `structuredContent`, `isError`), but timeout/limits are client-specific and inconsistently documented.

### Cited Findings
- MCP tools spec (2025-06-18): `outputSchema` optional; if given, servers MUST return conforming `structuredContent` and SHOULD also return serialized JSON in a text block; execution errors use `isError: true`, protocol errors JSON-RPC; servers MUST validate inputs, enforce access controls, rate limit, sanitize outputs; clients SHOULD implement timeouts and keep human-in-loop; annotations untrusted unless from trusted servers [P] — [MCP spec: tools](https://modelcontextprotocol.io/specification/2025-06-18/server/tools)
- Codex CLI: per-server `startup_timeout_sec` (default 10) and `tool_timeout_sec` (default 60) in `config.toml` [S] — [Codex MCP docs](https://developers.openai.com/codex/mcp)
- OpenCode (v2 docs): timeouts in ms under `mcp.timeout`, keys startup/catalog/execution; mainstream-docs equivalence not confirmed [S] — [OpenCode MCP docs](https://v2.opencode.ai/docs/mcp-servers)
- Claude Code: sources disagree on MCP_TIMEOUT vs MCP_TOOL_TIMEOUT semantics; a GitHub issue reports values >60 s not honoured [S, conflicting] — [search results](https://github.com/anthropics/claude-code/issues/47076)
- Claude Code Explore returns only a summary to the main agent and is isolated from conversation history; Explore's "read-only" is by tool exclusion, Bash is still present [P] — [Claude Code subagents docs](https://code.claude.com/docs/en/sub-agents)
- SWE-grep's restricted grep/read/glob set is justified by safety and Windows support; WarpGrep requires `rg` in the sandbox and supports a custom filesystem provider [P] — [Cognition](https://cognition.com/blog/swe-grep); [Morph](https://docs.morphllm.com/sdk/components/warp-grep/tool)
- Main agent consumption: WarpGrep `formatResult()` renders contexts to a text block for the parent; SWE-grep returns file+line ranges for the main agent to read [P] — [Morph](https://docs.morphllm.com/sdk/components/warp-grep/tool); [Cognition](https://cognition.com/blog/swe-grep)

### Inferences
- Recommended MCP shape: one tool `find_code(query)` returning both `structuredContent` (list of `{path,start,end}`) and the same JSON in text; keep wall time well under 30-60 s to fit Codex/Morph defaults. Path canonicalization against the repo root and no shell are design requirements of the MCP spec's validate/access-control MUSTs, not sourced specifics.

### Gaps
- Path-sandboxing implementations, ripgrep binary distribution on Windows, Windows-specific issues: not researched.
- Codex/OpenCode structured-output handling of `structuredContent`: not found.

## 6. Precomputed index + small model vs pure agentic search

### Takeaway
Evidence favours a hybrid: Cognition positions SWE-grep as combining RAG speed and agentic flexibility; Cursor finds semantic+grep best; the colgrep paper shows a locally indexed semantic tool plus a 1.7B agent matches 32B grep-agents and cuts CPU latency 44%. No head-to-head of a pure precomputed ranker (SweRank) vs a small agent under equal latency was found.

### Cited Findings
- Embedding search is fast after indexing but can be inaccurate for multi-hop queries; agentic search flexible but slow and context-flooding [P, vendor framing] — [Cognition](https://cognition.com/blog/swe-grep)
- Cursor: combination of semantic search and grep gives best outcomes [P, vendor] — [Cursor](https://cursor.com/blog/semsearch)
- SweRank (index-free ranking after embedding) claims to beat agent systems like LocAgent+Claude-3.5 on SWE-Bench-Lite/LocBench [S] — [SweRank](https://arxiv.org/html/2505.07849v1)
- CodeScout argues language-agnostic bash-only agents avoid pre-indexing and static-analysis dependencies while matching or exceeding graph/jump agents at function-level F1 [P] — [CodeScout](https://arxiv.org/html/2603.17829v1)
- Colgrep indexes once per repository and updates incrementally by hash; in the paper, the index is built before evaluation so build time is excluded from latency [P] — [arXiv 2610.05099](https://arxiv.org/html/2610.05099v1); [LightOn](https://blog.lighton.ai/blog-posts/lateon-code-colgrep-lighton-unveils-state-of-the-art-code-retrieval-models-and-code-search-tooling)

### Inferences
- Cold-start (first query in an unindexed repo) is the main unmeasured cost of the hybrid; a design with an optional lazy index (grep works immediately, semantic tool enabled once the index is ready) hedges it. This is an inference.

### Gaps
- Cold-index time on typical repos and fair latency comparisons including index build: not found.
- Independent (non-vendor) replication of SWE-grep/WarpGrep numbers: not found; both vendor claims are unverified externally.
