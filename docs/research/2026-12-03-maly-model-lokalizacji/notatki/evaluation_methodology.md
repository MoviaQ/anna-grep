# Evaluation methodology for code-localization / context-retrieval subagents

Confidence tags: [P] primary text read (arXiv HTML, partial), [A] abstract/metadata only, [S] secondary (search snippet). Coverage is partial: ~12 tool calls, several papers read only up to ~100k chars; many listed benchmarks were not opened.

## 1. Benchmarks and their construction

### Takeaway
Most recent localization benchmarks derive gold from patches or from successful agent trajectories; all admit gold is incomplete. Only SWE-Explore, ARB and SHERLOC were read in some depth. SWE-PolyBench, Multi-SWE-bench, SWE-bench Verified/Lite/Multilingual details, the SWE-rebench leaderboard and the SWE-grep beta=0.5 definition were not verified.

### Cited Findings
- SWE-Explore (2606.07297): 848 issues, 203 repos, 10 languages; sources SWE-bench Verified, SWE-bench-Pro, SWE-bench Multilingual; instances kept only if >=2 successful trajectories from strong LLMs exist; ~4.3 files, 4.7 regions, 1,578 core lines per instance; license CC BY-NC-ND 4.0 (page link). [P] — [arXiv HTML](https://arxiv.org/html/2606.07297), [abs](https://arxiv.org/abs/2606.07297)
- Agent Retrieval Bench (2607.24882): 427 samples / 25 repos (13 Python, 3 Go, 3 Rust, 3 TS, 2 Java, 1 JS); 345 positive, 50 natural no-gold, 32 counterfactual wrong-repo controls; 308 base-commit snapshots (~392k files); four tasks (code2test, comment2context, trace2code, edit2ripple); Gin supplies 88 positives (uneven coverage); CC BY 4.0 on paper page, dataset/code license not stated in text read. [P] — [arXiv HTML](https://arxiv.org/html/2607.24882)
- SHERLOC (2606.24820): evaluates on SWE-bench Lite (300; 26 lack function/class target), Verified (500; predictions for 499), SWE-Gym dev subset (100); 3 seeds for localization. Gold files/spans appear to come from resolving PRs (stated as implication, no formal definition seen). [P, partial] — [arXiv HTML](https://arxiv.org/html/2606.24820)
- CORE-Bench (2606.11864, EMNLP 2026 Main): >180K queries, 106K broader-context relevance labels; three levels (code understanding, issue-to-edit localization, broader context); built from code-search tasks and SWE-bench-series instances; gold construction, languages, metrics not seen. [A] — [abs](https://arxiv.org/abs/2606.11864)
- SWE-rebench: automated pipeline, >21,000 Python interactive tasks; continuously refreshed decontaminated evaluation and live leaderboard; HF nebius/SWE-rebench. Localization gold not provided by it (it is a resolve benchmark). [S] — [arXiv](https://arxiv.org/abs/2505.20411), search summary
- SWE-bench Pro: 1,865 tasks / 41 repos; public (11 GPL repos), held-out (12 GPL repos), commercial (18 proprietary repos); split sizes reported as 731 public / 858 held-out / 276 commercial; held-out kept private to detect overfitting. [S] — [arXiv 2509.16941](https://arxiv.org/html/2509.16941v2); [Scale leaderboard](https://scale.com/leaderboard/swe_bench_pro_public)
- Loc-Bench (LocAgent): paper text says 660 examples; other sources say 560 across 5 Python repos — disagreement unresolved. MULocBench: 1,100 issues from 46 Python projects, includes non-code localization. [S] — [LocAgent](https://arxiv.org/pdf/2503.09089), [MULocBench/Loc-Bench search results](https://arxiv.org/abs/2509.25242v1)
- DeepSWE (2607.07946) and a "Construct Validity of Coding Benchmarks" paper (2611.05665) surfaced in search as relevant 2026 reliability sources; not read. [S]

### Inferences
- For a small localization model, SWE-Explore is the closest fit (line-budgeted, multilingual), but its NC-ND license likely forbids redistribution of derived/modified sets; check before building on it.
- SWE-bench Pro held-out/commercial splits are the only contamination-resistant option found, but access to held-out is private.

### Gaps
- Sizes/languages/licenses for SWE-bench Verified/Lite/Multilingual, Multi-SWE-bench, SWE-PolyBench: not found (not fetched).
- No 2026 rolling localization-specific benchmark found beyond SWE-rebench (resolve-oriented).
- ARB repo eyuansu62/agent-retrieval-bench and dataset cards not opened.

## 2. Gold definitions and weaknesses

### Takeaway
Patch-based gold misses relevant read-only context; trajectory-based gold is an empirical approximation limited to solved issues; "next-need" gold is evidence-linked but still incomplete. Quantified incompleteness evidence exists only indirectly.

### Cited Findings
- SWE-Explore gold: line-level intersection of reads (editor views, cat/head/tail/sed -n, grep -n hits) across >=2 trajectories = "core"; model-specific reads outside intersection = optional; LLM promotes load-bearing optional reads; authors manually audit every region. Paper does not state handling of added/deleted files or test files and does not compare with patch-based gold. Limitations: only issues solved by some agent; other valid evidence paths exist. [P] — [arXiv HTML](https://arxiv.org/html/2606.07297)
- ARB gold: code2test = related tests linked by PR evidence; comment2context = other base-existing files changed by first valid post-comment commit; trace2code = root-cause source files supported by resolving change (stack frames/visible tests auxiliary); edit2ripple = other evidence-linked changed files. Only base-existing files count by construction (new files cannot be retrieved). Median labeled evidence ~4.7% of its containing file (file-level eval cannot judge within-file). Authors state gold may omit alternative useful files. [P] — [arXiv HTML](https://arxiv.org/html/2607.24882)
- ARB: logged agent trajectories miss every gold file on 27-35% of samples (GPT-5.4-mini strict Any-gold 0.648 -> 35.2% miss; Codex CLI Any-gold 0.707-0.728 -> 27.2-29.3% miss; over 287 samples; Codex figures from recovered path events). Interpretation either way: agents solve without reading gold, or gold is not necessary — this directly measures that patch/PR-derived gold is not what agents need. [P]
- SHERLOC chunk-level gold = (start,end) line spans touched by patch; metrics: coverage recall (strict containment), precision (prediction contains >=1 gold chunk), tightness. Keeps the 26 Lite instances lacking function/class targets. [P, partial] — [arXiv HTML](https://arxiv.org/html/2606.24820)
- Pure insertions, renames, multi-file patches in patch-based gold: no source read addressed these explicitly.

### Inferences
- Precision computed against patch gold penalizes useful context; report recall-oriented metrics as primary and treat precision as lower bound. Evaluate with a gold definition that includes core-trajectory regions, and keep the patch-based file set as a separate stratum.
- For a subagent, define handling of added files (gold = enclosing directory/file where inserted, or drop), insertion-only hunks (use anchor line +-k), deleted/renamed files (map via git rename detection) explicitly and publish it; none of the sources did.

### Gaps
- No quantified estimate of precision bias from gold incompleteness for patch-based gold specifically (ARB's 27-35% is the closest). Handling of renames/deletes: not found.

## 3. Metrics, aggregation, statistics

### Takeaway
SWE-Explore's explorer-level correlations favor efficiency/early-hit/coverage-at-small-budget metrics over F1; but n is small (explorers) and no CIs were reported. Anthropic's eval-statistics guidance supplies the CI/paired/clustered recipe.

### Cited Findings
- SWE-Explore explorer-level Pearson r / Spearman rho vs downstream resolve rate: CtxEff 0.950/0.739; FUH 0.928/0.675; Rec@100 0.926/0.845; HitFile 0.925/0.695; nDCG@500 0.921/0.460; HitRegion 0.901/0.695; Precision 0.890/0.671; line Recall 0.617/0.796; F1 0.673/0.810; NoiseReg -0.812/-0.562. Authors name CtxEff, Rec@100, HitFile, FUH as strongest. Line budgets B in {100,300,500}, B=500 primary, K=5 regions. [P] — [arXiv HTML](https://arxiv.org/html/2606.07297)
- Same paper downstream check: n=150, Mini-SWE-Agent patchers (GPT-5.4, Gemini-3-Pro averaged; table shows GPT-5.4 only, so averaging unclear). Resolve rates (GPT-5.4): Oracle 59.7%, CoSIL 59.3%, Codex 50.3%, Mini-SWE-Agent 50.0%, BM25 12.7%, Random 4.7%. No CIs, seeds or variance reported. A controlled-degradation figure "77-99 pp" looked like a possible typo (unconfirmed). [P]
- Rank metrics disagree with each other (e.g. Pearson vs Spearman rankings differ: F1 low Pearson 0.673 but Spearman 0.810; nDCG@500 Spearman 0.460), so correlation over a handful of explorers is unstable. [P] (inference from table)
- ARB metrics: sample-weighted MRR, Recall@20, context yield at 8K tokens, selective success on no-gold cases, file F1. Winners differ by metric (Qwen3-Embedding-4B MRR, -8B Recall@20, RepoMap 8K yield). Seed pilot (45 samples, one trajectory each) has no CIs and rankings between retrieval arms are explicitly descriptive only. [P]
- SHERLOC reports accuracy@1 84.33% ± 0.72 (Lite) and recall@1 81.27% ± 1.16 (Verified) over 3 seeds; metric definitions: accuracy@1 (top file is gold), recall@1, file P/R/F1, exact match, Jaccard, chunk coverage/precision/tightness. [P, partial]
- Anthropic "Adding error bars to evals": report SEM, 95% CI = mean ± 1.96·SEM; cluster SEs on randomization unit (clustered SE can exceed naive by >3x); resample answers per question and average; use paired-difference analysis (question-score correlations of 0.3-0.7 among frontier models shrink SE); report mean difference, SE, CI and correlation; use power analysis to choose number of questions. Exact formulas are in the paper, not on the page read. [P] — [Anthropic](https://www.anthropic.com/research/statistical-approach-to-model-evals)

### Inferences
- Recommended (my synthesis, not from a single source): macro-average over instances; empty/failed answer = 0 recall; report file, region and line-budget metrics (Rec@B with B in {100,300,500}); cluster bootstrap by repository (many instances per repo, e.g. ARB's Gin 88 of 345); paired bootstrap on per-instance differences between systems; Holm/Bonferroni across the metric family or declare one primary metric in advance; >=3 seeds if sampling.
- Minimum sample sizes: not derived from sources. A rough power rule: with paired per-instance SD of difference sigma_d, n ≈ ((1.96+0.84)·sigma_d/delta)^2; for binary file-hit differences with sigma_d≈0.5, detecting delta=0.05 needs ~ 300 instances (my arithmetic, unverified against a source). Compute sigma_d from a pilot.
- F-beta (SWE-grep beta=0.5): could not verify; F_beta definition is standard F_beta = (1+b^2)PR/(b^2P+R).

### Gaps
- Other validation studies of localization metrics vs resolve rate: not found. SWE-Explore correlation uses very few explorers (count not extracted) — flag when citing.
- MRR/nDCG under token budget beyond SWE-Explore/ARB: not found.

## 4. Contamination and leakage

### Takeaway
SHERLOC's masking ablations give a practical template; SWE-bench repos are likely familiar from pretraining; fresh/held-out data is the strong fix.

### Cited Findings
- SHERLOC: masking issue paths but keeping tools: Recall@1 79.96% vs 81.27% (gap 1.3 pp); text-only (tools, repo tree and paths masked): 57.86%; gap ~22 pp is read by authors as the estimate of active exploration beyond memorized familiarity, explicitly a bound, not elimination. Per-repo masked recall varies from ~85-87.5% (scikit-learn, requests) to 33.3% (pylint, seaborn). Manual review of 50 text-only successes: reliance on well-known APIs and distinctive error messages. Authors state public SWE-Bench repos may be familiar from pretraining and full isolation requires unseen repositories. [P, partial] — [arXiv HTML](https://arxiv.org/html/2606.24820)
- SWE-rebench argues static benchmarks go stale through contamination and reports some models' scores may be inflated; uses continuously fresh tasks. [S] — [arXiv](https://arxiv.org/abs/2505.20411)
- SWE-bench Pro: GPL public/held-out repos plus private commercial repos chosen to reduce contamination; top models ~23% on public set (as reported by search summary, version-dependent). [S]
- Loc-Bench (LocAgent) built from issues postdating known LLM training cutoffs. [S] — [LocAgent](https://arxiv.org/pdf/2503.09089)

### Inferences
- Protocol: (a) temporal split after the small model's and teacher's cutoff; (b) repo-level split between any fine-tuning data and test; (c) report text-only and masked-path variants and the gap; (d) check the model's memorization by asking for paths with no repo access; (e) evaluate at the base commit, before the fix, and keep fixing commits unreachable (git history/ future refs removed) — ARB uses frozen base-commit snapshots.

### Gaps
- Direct evidence of git-history leakage in localization harnesses: not found. Repo-level train/test split practice in papers: not read.

## 5. Fair comparison under budget; reproducibility

### Takeaway
Budget definitions are inconsistent across papers; sources read give only fragments.

### Cited Findings
- SWE-Explore fixes output budget (K=5 regions, B=500 lines primary) rather than turn budget; ARB uses 8K-token yield and a closed-tool policy in the seed pilot. SHERLOC reports ~5.0 turns average and up to 20 turns for best configuration, notes best config (235B) is not cost-comparable to 32B baselines and that one backbone shortcuts with zero tool calls ~10% under same prompt. Tokens: localization tokens -36.7%, total -23.1%. [P]
- ARB Codex figures are cost proxies from recovered path events, not wall-clock. [P]

### Inferences
- Report: output budget (lines/tokens), max turns and tool calls, tool-output truncation rule, same tool set and prompt, latency median/p95 cold vs warm, peak memory; pin repo commits, decoding temperature, seeds, harness version. None of this was found stated as a community standard.

### Gaps
- Truncation rules and latency/memory reporting practice in papers: not found.

## 6. Downstream validation on small samples

### Takeaway
Cheapest validated designs are injection with arms (no seed / random / system / oracle) and resolve-rate with paired comparisons; sample sizes in the literature are small and unpowered.

### Cited Findings
- SHERLOC injects locations into repair agents: avg +5.95 pp resolve gain (best per setting), +4.39 pp unfiltered, on Verified with five backbones; masked and shuffled-findings controls stay close to baseline. [P, partial]
- SWE-Explore: n=150 subsets with oracle/random/real contexts; spread between random 4.7% and oracle 59.7% gives dynamic range. [P]
- ARB pilot: 45 samples, one trajectory per arm; random non-gold seed already raises Any-gold 0.51 -> 0.73 and F1 0.322 -> 0.344, so random context is a necessary control; oracle F1 0.634. Differences among retrieval arms not statistically resolved. [P]

### Inferences
- Use random-context and oracle-context arms to bracket effect, paired per-instance outcomes, McNemar or paired bootstrap, and report tokens/time alongside resolve rate. With n≈150 a ~5 pp resolve difference is unlikely to be resolved (my estimate, unverified; compute from discordant pairs).

### Gaps
- No source found on minimum n for downstream resolve-rate differences; no study with CIs on downstream effects of localization subagents.
