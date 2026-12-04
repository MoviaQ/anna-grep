# Open, local code-search tools for coding agents (as of 2026-12-04)

Labels: **[P]** primary source read this session (README / model card / paper page via fetch); **[A]** author/vendor claim (read in primary source, not independently checked); **[S]** secondary (blog, review, search snippet); **[NF]** not found. Star counts are as displayed on GitHub pages fetched on 2026-12-04. Fetches were summarised by a fetch tool, so exact figures should be spot-checked before publication.

## Q1. Which tools exist, and what is each one?

### Takeaway
The field splits into five approaches: (1) LSP/symbol servers (Serena); (2) embedding or hybrid BM25+vector indexes (claude-context, ck, osgrep, mgrep, many small MCP servers); (3) late-interaction multi-vector search (ColGREP / LateOn-Code); (4) graph indexes (codebase-memory-mcp); (5) index-free lexical+AST search (Probe). The newest category is **open, small, RL-trained search subagents**: LightOn **ColGrep-Agent-2B** (Oct 2026) and OpenHands **CodeScout** 1.7B/4B/14B (Mar 2026). ColGrep-Agent-2B already ships as a local "small model that returns files and line ranges" with Claude Code, Codex and OpenCode installers. It is therefore the closest direct competitor.

### Cited Findings
**Serena (oraios/serena)** [P]
- An MCP server with IDE-like tools: find symbol, symbol overview, find referencing symbols, symbolic editing and refactoring. It uses language servers by default (40+ languages); a paid JetBrains plugin is an alternative backend — [GitHub](https://github.com/oraios/serena)
- License: GPL-3.0-or-later for the app, MIT for the SolidLSP part. 31.9k stars. Release date [NF]. Clients listed: Claude Code, Codex, OpenCode, Gemini CLI, Cursor, VS Code, JetBrains, Claude Desktop — [GitHub](https://github.com/oraios/serena)
- Works at symbol level, not line ranges; the README contrasts itself with "line numbers". Install is `uv tool install -p 3.13 serena-agent`. Explicit RAM/disk figures and a platform matrix [NF] — [GitHub](https://github.com/oraios/serena)

**Zilliz claude-context (zilliztech/claude-context)** [P]
- An MCP plugin for semantic code search. It combines BM25 with dense-vector search, uses AST-based chunking with a fallback, and re-indexes incrementally with Merkle trees — [GitHub](https://github.com/zilliztech/claude-context)
- It **requires a vector DB** (Milvus or Zilliz Cloud; the quick start uses a Zilliz Cloud key). Embeddings come from OpenAI, VoyageAI, Gemini or Ollama, and Ollama is the only local option. Results include relative path plus start and end lines — [GitHub](https://github.com/zilliztech/claude-context)
- MIT license, 12.8k stars, last release [NF]. Clients: Claude Code, Codex CLI, Gemini CLI, Qwen Code, Cursor, Cline, Roo and others — [GitHub](https://github.com/zilliztech/claude-context)

**ColGREP / LateOn-Code (lightonai/next-plaid)** [P]
- A single Rust binary that combines regex filtering with semantic ranking. The default model is `lightonai/LateOn-Code-edge` (17M params, ColBERT-style); `LateOn-Code` is optional. The index is multi-vector (one embedding per function, method or class), quantized, memory-mapped and incremental. Embedding runs on CPU — [GitHub](https://github.com/lightonai/next-plaid)
- Apache-2.0, 628 stars. Install via Homebrew (macOS/Linux) or a shell installer; Windows [NF]. Integrations: Claude Code (full hooks), OpenCode, Codex, Hermes ("basic"). An MCP server is not mentioned. Index build time and index size [NF] — [GitHub](https://github.com/lightonai/next-plaid)
- Retrieval quality on the Semble code-search benchmark (1,251 queries, 63 repos, 19 languages), NDCG@10: LateOn-Code 0.859, semble potion-code-16M 0.853, LateOn-Code-edge 0.846 [A] — [GitHub](https://github.com/lightonai/next-plaid)

**ColGrep-Agent-2B (LightOn)** [P]
- Base model: MiniCPM5-2B. Training was a short SFT cold start on traces from a Qwen3.5-27B teacher, then 500 steps of GRPO. The reward favours correct file and line identification and penalises unnecessary exploration. Tools: `colgrep`, a read-only `terminal`, and `finish`, which submits `path:START-END`. Budget: 10 turns — [HF model card](https://huggingface.co/lightonai/colgrep-agent-2B)
- Apache-2.0. Default download is a Q8_0 GGUF of about 2.5 GB. Runs locally on CPU or GPU (example run on an M3 Pro with Metal), with no Python, inference server or API key. Installers: `colgrep --install-claude-code`, `--install-codex`, `--install-opencode` — [HF model card](https://huggingface.co/lightonai/colgrep-agent-2B)
- Paper: "Small Agents with Semantic Search: Efficient Multilingual Code Localization", [arXiv:2610.05099](https://arxiv.org/abs/2610.05099). Paper and blog are dated October 2026 — [HF model card](https://huggingface.co/lightonai/colgrep-agent-2B)

**OpenHands CodeScout (1.7B / 4B / 14B)** [P]
- An RL recipe (GSPO) for code-search agents that use only a bash terminal (`rg`, `find`, `grep`) and a `LocalizationFinish` tool. CodeScout-4B is trained from Qwen3-4B-Instruct-2507 on 1,600 SWE-Smith instances, max 6 turns, 8×H100. The reward is multi-level F1 over files, modules and functions — [HF CodeScout-4B](https://huggingface.co/OpenHands/CodeScout-4B); [arXiv:2603.17829](https://arxiv.org/pdf/2603.17829)
- Output is files, classes and functions; **no line ranges are mentioned**. Apache-2.0. Served via vLLM or SGLang, so a GPU-class runtime is implied (hardware [NF]) — [HF CodeScout-4B](https://huggingface.co/OpenHands/CodeScout-4B)
- No MCP or Claude Code integration found on the card [NF].

**mixedbread mgrep** [P]
- A natural-language search CLI for code, text, PDFs and images, with an `--agentic` sub-query mode. It is **cloud-backed**: files are uploaded to a Mixedbread Store. Results include paths and line ranges. Apache-2.0, 4.4k stars. Installers for Claude Code, OpenCode, Codex and Factory Droid. Limits: 1 MB per file, 1,000 files per directory — [GitHub](https://github.com/mixedbread-ai/mgrep)

**osgrep (ryandonofrio3/osgrep)** [S]
- Local semantic search using onnxruntime-node embeddings and tree-sitter, with call-graph tracing and symbol listing. `osgrep install-claude-code` manages a background `osgrep serve` process. The first search builds the index — [search result / mirror README](https://cdn.jsdelivr.net/gh/ryandonofrio3/osgrep@main/README.md); [deepwiki](https://deepwiki.com/Ryandonofrio3/osgrep)
- Ports and lookalikes: smgrep (a Rust port with GPU support), VecGrep, ogrep — [docs.rs smgrep](https://docs.rs/crate/smgrep/0.5.3/source/README.md). osgrep license, stars and footprint [NF] (repo page not fetched).

**ck (BeaconBay/ck)** [P]
- Local hybrid search: FastEmbed embeddings (bge-small default; mxbai-xsmall, nomic-v1.5 and jina-code optional) plus a Tantivy keyword index, fused with RRF. The index lives in `.ck/` at roughly 2× source size (the FAQ says 1–3×, an internal inconsistency). Claimed speed: about 1M LOC indexed in under 2 minutes, searches under 500 ms [A] — [GitHub](https://github.com/BeaconBay/ck)
- `ck --serve` provides MCP (semantic, regex and hybrid search tools). CI runs on Linux, Windows and macOS. MIT or Apache-2.0, 1.8k stars. Line ranges not stated — [GitHub](https://github.com/BeaconBay/ck)

**Probe (probelabs/probe)** [P]
- **No index** ("Zero Indexing"). Combines ripgrep scanning with tree-sitter and returns whole functions or classes. Ranking is BM25 / TF-IDF / hybrid with optional BERT rerank. `extract` accepts `file:line`, ranges and symbols. `--max-tokens` budget and session dedup. MCP (raw tools or `agent --mcp`). Platforms: macOS, Linux and Windows (PowerShell installer). Apache-2.0, 746 stars — [GitHub](https://github.com/probelabs/probe)

**codebase-memory-mcp (DeusData)** [P]
- A C backend that builds a tree-sitter graph (164 grammars) in SQLite, with FTS5 BM25, bundled Nomic embeddings, Cypher-like queries and hybrid LSP for about 12 languages. Claimed indexing: Linux kernel (28M LOC) in about 3 min, Django in about 6 s, both on an M3 Pro [A] — [GitHub](https://github.com/DeusData/codebase-memory-mcp)
- Platforms: macOS, Linux and Windows. MIT, 49.6k stars displayed. 17 MCP tools, and the installer covers Claude Code, Codex CLI, OpenCode and others. Line ranges in results not stated explicitly — [GitHub](https://github.com/DeusData/codebase-memory-mcp)

**Small or long-tail MCP servers** [S]: vectorgrep (LanceDB), semantic-code-mcp (SQLite FTS5 plus optional MiniLM), codesearch (Rust, BM25 plus vector, offline), code-search-mcp (LanceDB plus ONNX), sumgrep (LLM-written function summaries, returns pointers), grepai (Ollama, call graph) — [search results](https://github.com/belovaf/codesearch), [vectorgrep](https://github.com/Xveyn/vectorgrep), [sumgrep](https://github.com/wlee374/sumgrep), [grepai](https://yoanbernabeu.github.io/grepai/)

**Closed comparators (not local)** [S]
- Morph **WarpGrep** is an RL-trained search subagent offered via MCP and SDK. Morph's X post claims SWE-Bench Pro gains, e.g. Opus 4.6 55.4 → 57.5 and GPT-5.3 Codex 56.0 → 59.1. No open weights found — [Morph on X](https://x.com/morphllm/status/2028558718485541075); [YC launch](https://www.ycombinator.com/launches/PZx-warpgrep-v2-code-search-subagent-1-on-swe-bench-pro). The blog fetch failed (HTTP 429).
- Cognition **SWE-grep**: an RL-trained retrieval agent used in Windsurf. No weights found — [awesome-open-workhorse-models](https://github.com/context-labs/awesome-open-workhorse-models)

**Not verified this session [NF]**: ast-grep MCP (only a [Docker MCP catalog listing](https://hub.docker.com/mcp/server/ast-grep/manual) seen), Sourcegraph zoekt MCP, Aider repo map, Continue indexing. Nothing was fetched for them, so I make no claims about their current state.

### Inferences
- Two open projects, ColGrep-Agent-2B and CodeScout, already occupy the "small trained local search model" slot. A new project must differentiate from them on something measurable rather than claim novelty.
- Most tools are embedding indexes that need a first-run index. Only Probe (and plain grep) are index-free.

### Gaps
- Release dates and versions for most repos (GitHub release sections were empty in the fetches).
- RAM figures for nearly all tools.
- osgrep repo details.

## Q2. Index, footprint, platforms, line ranges

### Takeaway
Published footprints are sparse. The only concrete numbers are author claims: ck at about 1M LOC in under 2 min with an index about 2× source size; codebase-memory at about 3 min for the Linux kernel; ColGrep-Agent-2B at about 2.5 GB of weights. File-plus-line-range output is explicit in claude-context, mgrep, Probe (extract) and ColGrep-Agent-2B. Serena and CodeScout return symbols, not ranges.

### Cited Findings
- Needs an external vector DB: claude-context (Milvus/Zilliz) — [GitHub](https://github.com/zilliztech/claude-context). Needs the cloud: mgrep — [GitHub](https://github.com/mixedbread-ai/mgrep)
- Windows confirmed: ck (CI), Probe (PowerShell installer), codebase-memory-mcp — [ck](https://github.com/BeaconBay/ck), [Probe](https://github.com/probelabs/probe), [cbm](https://github.com/DeusData/codebase-memory-mcp). ColGREP lists only Homebrew and a shell installer — [next-plaid](https://github.com/lightonai/next-plaid)
- ColGrep-Agent-2B output format: `path/to/file:START-END`, with optional `--json` — [HF](https://huggingface.co/lightonai/colgrep-agent-2B)

### Inferences
- A local model that needs no pre-built index (in the style of CodeScout, using only rg and find) avoids the first-index cost, but each query then costs more LLM turns. That trade-off is unmeasured in the sources.

### Gaps
- No source reports index time and RAM on the same "typical repo" across tools. No comparative footprint table exists.

## Q3. Evidence of saved tokens, time or task success

### Takeaway
Almost all evidence is self-reported. The one partly independent signal is a third-party review that calls codebase-memory's 99% headline baseline-inflated. A small project, semantic-code-mcp, reports **no gain** from embedding search in its own with/without agent evals. Open small agents report localization F1, not end-to-end token or time savings in Claude Code or Codex.

### Cited Findings
- claude-context: "~40% token reduction under the condition of equivalent retrieval quality" [A]. Dataset and baselines are not given on the README (see its `evaluation` dir) — [GitHub](https://github.com/zilliztech/claude-context)
- mgrep: about 2× fewer tokens than grep workflows on a 50-task QA benchmark with Claude Code; quality "similar or better" per an LLM judge [A] — [GitHub](https://github.com/mixedbread-ai/mgrep)
- codebase-memory-mcp: its arXiv preprint (31 repos) claims 10× fewer tokens and 2.1× fewer tool calls than file-by-file exploration [A]. An older README figure is 3,400 vs 412,000 tokens for 5 queries [A] — [GitHub](https://github.com/DeusData/codebase-memory-mcp); [arXiv:2603.27277](https://arxiv.org/abs/2603.27277). The same work reports 83% answer quality vs 92% for file reading, so the token savings come with an accuracy drop. A reviewer argues the 99% baseline is "grep + cat everything" and expects 8–12× in practice; that review cites an "independent benchmark" it does not link [S] — [andrew.ooo review](https://andrew.ooo/posts/codebase-memory-mcp-review/)
- Serena: "much more token-efficient", with about 20 agent tasks evaluated but no numbers on the README [A] — [GitHub](https://github.com/oraios/serena)
- Probe: claims one call replaces "10+ agentic loops", with no benchmark [A] — [GitHub](https://github.com/probelabs/probe)
- semantic-code-mcp: "agents measured with and without it found no gain from it", with no numbers on the README (see `evals/`) [A, negative] — [GitHub](https://github.com/vrppaul/semantic-code-mcp)
- ColGrep-Agent-2B, ColGrep harness, average of 5 seeds: SWE-bench Lite File F1 76.18 / Line F1 19.92; Multi-SWE-bench Flash 62.57 / 15.93. It beats its base MiniCPM5-2B (66.72 / 9.62) and, on Line F1, Qwen3.5-27B and Gemma-4-31B; it trails them on File F1 [A] — [HF](https://huggingface.co/lightonai/colgrep-agent-2B)
- CodeScout-4B, File F1 / Function F1: SWE-Bench Verified 68.52 / 36.78; Pro 51.77 / 29.03; Lite 67.03 / 39.87. Claims to beat Qwen3-32B [A] — [HF](https://huggingface.co/OpenHands/CodeScout-4B)
- WarpGrep (closed): +2.1 to +3.7 points on SWE-Bench Pro across three agents [A] — [Morph on X](https://x.com/morphllm/status/2028558718485541075)

### Inferences
- Line-level localization is still weak even for the best open small agent (Line F1 about 16–20%). Precise line ranges are the clearest headroom.
- Neither open agent has a published end-to-end benchmark (Claude Code or Codex task success, tokens, wall time) with and without the tool. The closed WarpGrep is the only one claiming downstream SWE-Bench gains.

### Gaps
- No independent replication found for claude-context's 40%, mgrep's 2×, or codebase-memory's 10×.
- No head-to-head of ColGrep-Agent-2B vs CodeScout vs WarpGrep or SWE-grep on one harness.

## Q4. Gaps where a new small local model could add value (inferences)

### Takeaway
All points here are inferences from the findings above. The remaining space is in (a) precise line ranges, (b) proven end-to-end savings inside real agents, (c) zero-index or low-footprint, cross-platform operation (including Windows), and (d) combining an LLM planner with structural tools (LSP or graph) rather than only grep or embeddings.

### Cited Findings
- Current open agents: ColGrep-Agent-2B uses embeddings plus terminal, 10 turns, Line F1 ≤ 20% — [HF](https://huggingface.co/lightonai/colgrep-agent-2B). CodeScout uses bash only, outputs functions and no lines, and is served through vLLM/SGLang — [HF](https://huggingface.co/OpenHands/CodeScout-4B)
- The index-based tools trade accuracy for tokens (codebase-memory 83% vs 92%) — [andrew.ooo](https://andrew.ooo/posts/codebase-memory-mcp-review/)

### Inferences
- Differentiation options: a model that calls Serena/LSP or graph tools, not just grep; RL rewarded on line-range F1 and on downstream agent tokens; a GGUF under 2.5 GB that runs on Windows; and a published with/without benchmark in Claude Code, Codex and OpenCode. The last would address the evidence gap that every tool in this note shares.
- Risk: the semantic-code-mcp negative result suggests frontier agents with grep are a strong baseline. Any claim of benefit needs a controlled A/B.

### Gaps
- No user measurements found for ColGrep-Agent-2B inside Claude Code. It was released about 7 weeks before this note's date.
