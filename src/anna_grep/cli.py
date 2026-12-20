"""CLI pakietu `anna-grep`: czysty JSON na `stdout`, błędy konfiguracji na `stderr`.

Kody wyjścia dla `locate`:
- `0`: poprawny wynik JSON (`status` to `ok` albo `abstained`),
- `1`: awaria wykonania (`status` to `failed`, JSON nadal na `stdout`),
- `2`: błędne argumenty lub konfiguracja (komunikat na `stderr`).
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from anna_grep.agent.llama import MODELS
from anna_grep.agent.loop import D020, Budget
from anna_grep.locate import (
    DEFAULT_MAX_FILES,
    DEFAULT_MAX_LINES,
    DEFAULT_MAX_SNIPPET_CHARS,
    DEFAULT_MAX_TOKENS,
    DEFAULT_REQUEST_TIMEOUT_S,
    locate,
)
from anna_grep.tools import ToolError


def _read_query(args: argparse.Namespace) -> str:
    if args.query == "-":
        return sys.stdin.read()
    return args.query


def _cmd_locate(args: argparse.Namespace) -> int:
    query = _read_query(args)
    budget = Budget(max_tool_turns=args.max_tool_turns, max_calls_per_turn=args.max_calls_per_turn)
    result = locate(
        args.workspace,
        query,
        mode=args.mode,
        llama_url=args.llama_url,
        model=args.model,
        answer_prefill=args.answer_prefill,
        budget=budget,
        max_files=args.max_files,
        max_lines=None if args.no_line_limit else args.max_lines,
        include_snippets=args.include_snippets,
        max_snippet_chars=args.max_snippet_chars,
        max_tokens=args.max_tokens,
        timeout_s=args.timeout,
    )
    print(result.to_json(), flush=True)
    return 1 if result.status == "failed" else 0


def build_parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="anna-grep")
    commands = root.add_subparsers(dest="command", required=True)

    loc = commands.add_parser(
        "locate", help="Znajdź pliki i zakresy linii dla jednego zapytania (JSON na stdout)"
    )
    loc.add_argument("--workspace", type=Path, required=True, help="Ścieżka do repozytorium")
    loc.add_argument("--query", required=True, help="Opis zadania albo `-` aby wczytać ze stdin")
    loc.add_argument("--mode", choices=("agent", "rg"), default="agent")
    loc.add_argument(
        "--llama-url",
        default=None,
        help="Adres lokalnego llama-server (tylko http://127.0.0.1 lub http://localhost)",
    )
    loc.add_argument(
        "--model",
        default=None,
        help=f"Klucz przypiętego modelu ({', '.join(sorted(MODELS))}) albo własna nazwa",
    )
    loc.add_argument(
        "--answer-prefill",
        default=None,
        help="Prefill znacznika wywołania narzędzia dla własnego modelu (D-038)",
    )
    loc.add_argument("--max-files", type=int, default=DEFAULT_MAX_FILES)
    loc.add_argument("--max-lines", type=int, default=DEFAULT_MAX_LINES)
    loc.add_argument("--no-line-limit", action="store_true", help="Wyłącza limit linii (D-029)")
    loc.add_argument(
        "--include-snippets",
        action="store_true",
        help="Dokleja kod z dysku jako `kind=file_slice` (D-013)",
    )
    loc.add_argument("--max-snippet-chars", type=int, default=DEFAULT_MAX_SNIPPET_CHARS)
    loc.add_argument("--max-tool-turns", type=int, default=D020.max_tool_turns)
    loc.add_argument("--max-calls-per-turn", type=int, default=D020.max_calls_per_turn)
    loc.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    loc.add_argument("--timeout", type=float, default=DEFAULT_REQUEST_TIMEOUT_S)
    return root


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "locate":
            return _cmd_locate(args)
        parser.error(f"Nieznana komenda: {args.command}")
    except (ValueError, ToolError) as exc:
        print(f"anna-grep error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
