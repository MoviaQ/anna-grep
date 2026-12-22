---
name: anna-grep
description: Use when locating relevant files and line ranges in a repository from a task or bug description before reading files yourself, especially when wanting to offload multi-turn code search to a local small model or deterministic ripgrep baseline.
---

# anna-grep

## Overview

`anna-grep locate` finds the files and 1-based inclusive line ranges most relevant to a task description in a local repository and prints a single JSON object to `stdout`. Use it to narrow down where to look instead of running many exploratory searches yourself.

## When to Use

- You need to find which files and functions in a repository relate to a bug report, feature request, or error description.
- A local `llama-server` is already running and you want the small model (`--mode agent`) to do the search.
- No `llama-server` is running and you want fast, deterministic keyword-based localization over `.py` files (`--mode rg`).

**When NOT to use:**
- You already know the exact file path or symbol — read or grep it directly.
- You need non-Python matches with `--mode rg` (`rg` baseline only scans `.py` files and excludes tests/docs).

## Quick Reference

To start one, run `anna-grep serve --model minicpm5-2b-q4_k_s --llama-server /path/to/llama-server --llama-quantize /path/to/llama-quantize` in a separate terminal (`--llama-quantize` is only used on the first download; see README; blocks until Ctrl+C).

With a running local `llama-server` (loopback only: `http://127.0.0.1` or `http://localhost`):

```bash
anna-grep locate \
  --workspace /abs/path/to/repo \
  --query "Bug description or traceback" \
  --mode agent \
  --llama-url http://127.0.0.1:8080 \
  --model minicpm5-2b-q4_k_s \
  --include-snippets
```

Without a model (deterministic ripgrep baseline):

```bash
anna-grep locate \
  --workspace /abs/path/to/repo \
  --query "Bug in \`validate_answer\`" \
  --mode rg \
  --include-snippets
```

For multi-line prompts or descriptions with quotes/backticks, pass `--query -` and pipe text on `stdin`.

If `anna-grep` is not installed globally, invoke it from the `anna-grep` repo with:

```bash
uv run --offline --no-sync --directory /abs/path/to/anna-grep anna-grep locate \
  --workspace /abs/path/to/repo \
  --query "Bug description" \
  --mode rg
```

## Interpreting Output and Exit Codes

- Exit `0`: valid JSON with `"status": "ok"` (use `"items"`) or `"status": "abstained"` (`"reason": "no_matches"` or `"snippet_budget_exceeded"` — fall back to searching yourself).
- Exit `1`: `"status": "failed"` (JSON still printed to `stdout`; check `"reason"` — e.g. unreachable `llama-server` or timeout — and fall back).
- Exit `2`: invalid CLI arguments or config (error printed to `stderr`, no JSON on `stdout`).

Each item in `"items"` has:
- `"kind"`: `"file_path"` (`"content": ""`) or `"file_slice"` (numbered lines when `--include-snippets` is set).
- `"source"`: `"anna-grep"`.
- `"path"`, `"start_line"`, `"end_line"`, `"content"`.

Check `"truncated"` / `"omitted_lines"` and `"truncated_snippets"` / `"omitted_chars"` — truncation is explicit, never silent. When `--fallback rg` is passed with `--mode agent`, a `failed` or `abstained` agent run retries with `rg` and sets `"fallback_used": true` plus `"fallback"` (`from_mode`, `to_mode`, `trigger_status`, `trigger_reason`, `trigger_model_version`).

## Common Options

- `--fallback rg` (opt-in fallback from `--mode agent` to `rg` on failure, timeout, or `abstained`)

- `--max-files` (default `5`), `--max-lines` (default `200`), `--no-line-limit`
- `--include-snippets` (attach code from disk), `--max-snippet-chars` (default `12000`)
- `--timeout` (default `120.0` seconds per `llama-server` call)
- `--model`: pinned keys (`minicpm5-1b-q4_k_m`, `minicpm5-2b-q4_k_s`, `qwen3-1.7b-q4_k_m`, `qwen3.5-0.8b-q4_k_m`, `qwen3.5-2b-q4_k_m`), or a custom name paired with `--answer-prefill`.

## Common Mistakes

- **Passing a non-loopback `--llama-url`:** Rejected with exit `2`. Only `http://127.0.0.1` or `http://localhost` (no HTTPS, credentials, query, or fragment) is allowed.
- **Omitting `--answer-prefill` for a custom model:** Rejected with exit `2`. Use a pinned `--model` key or pass `--answer-prefill` explicitly.
- **Conflicting `--answer-prefill` with a pinned model:** Rejected with exit `2`. Drop `--answer-prefill` when using a pinned key.
- **Treating `abstained` as an error:** It means no valid locations fit (or snippet budget was too small); fall back cleanly to normal search.
- **Using a 2–5 s timeout with `--mode agent`:** A 4-turn local LLM episode takes seconds to tens of seconds (median `73.91 s` in `eval/results/agent-minicpm5-2b-q4_k_s-dev-select.md`); keep `--timeout` realistic or use `--mode rg`.
