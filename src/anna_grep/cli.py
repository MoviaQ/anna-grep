"""CLI pakietu `anna-grep`: czysty JSON na `stdout`, błędy konfiguracji na `stderr`.

`serve` wystawia przypięty model na lokalnym `llama-server` (moduł `serve`).
`mcp` uruchamia serwer MCP po `stdio` wystawiający narzędzie `locate` (tylko do odczytu).

Kody wyjścia dla `serve`: `0` po zatrzymaniu sygnałem, `1` po awarii pobierania albo serwera,
`2` przy błędnych argumentach.

Kody wyjścia dla `mcp`: `0` po zamknięciu `stdin` albo sygnale przerwania,
`2` przy błędnych argumentach lub konfiguracji (komunikat na `stderr`).

Kody wyjścia dla `locate`:
- `0`: poprawny wynik JSON (`status` to `ok` albo `abstained`),
- `1`: awaria wykonania (`status` to `failed`, JSON nadal na `stdout`),
- `2`: błędne argumenty lub konfiguracja (komunikat na `stderr`).
"""

from __future__ import annotations

import argparse
import sys
import urllib.parse
from collections.abc import Sequence
from pathlib import Path

from anna_grep.agent.llama import D033_CONTEXT, DEFAULT_MODEL, PRODUCT_MODELS, validate_loopback_url
from anna_grep.agent.loop import D020, Budget
from anna_grep.autostart import DEFAULT_SLEEP_IDLE_S, AutoServe
from anna_grep.limits import DEFAULT_MAX_LINES, MAX_FILES
from anna_grep.locate import (
    DEFAULT_MAX_SNIPPET_CHARS,
    DEFAULT_MAX_TOKENS,
    DEFAULT_REQUEST_TIMEOUT_S,
    LocateOptions,
    locate,
    resolve_model,
)
from anna_grep.mcp import McpConfig, run_stdio
from anna_grep.serve import DEFAULT_MODELS_DIR, DEFAULT_PORT, serve
from anna_grep.tools import ToolError


def _read_query(args: argparse.Namespace) -> str:
    if args.query == "-":
        return sys.stdin.read()
    return args.query


def _options_from_args(args: argparse.Namespace) -> LocateOptions:
    return LocateOptions(
        max_files=args.max_files,
        max_lines=None if args.no_line_limit else args.max_lines,
        include_snippets=args.include_snippets,
        max_snippet_chars=args.max_snippet_chars,
        budget=Budget(
            max_tool_turns=args.max_tool_turns, max_calls_per_turn=args.max_calls_per_turn
        ),
        max_tokens=args.max_tokens,
        tool_turn_tokens=args.tool_turn_tokens,
        timeout_s=args.timeout,
    )


def _cmd_locate(args: argparse.Namespace) -> int:
    query = _read_query(args)
    options = _options_from_args(args)
    result = locate(
        args.workspace,
        query,
        mode=args.mode,
        fallback=args.fallback,
        llama_url=args.llama_url,
        model=args.model,
        answer_prefill=args.answer_prefill,
        options=options,
    )
    print(result.to_json(), flush=True)
    return 1 if result.status == "failed" else 0


def _auto_serve_from_args(args: argparse.Namespace) -> AutoServe | None:
    settings = {
        "lora": args.lora,
        "llama_server": args.llama_server,
        "models_dir": args.models_dir,
        "sleep_idle_seconds": args.sleep_idle_seconds,
    }
    given = {name: value for name, value in settings.items() if value is not None}
    if not args.auto_serve:
        if given:
            flags = ", ".join("--" + name.replace("_", "-") for name in given)
            raise ValueError(f"{flags}: tylko razem z --auto-serve")
        return None
    if args.llama_url is None:
        raise ValueError("--auto-serve wymaga --llama-url")
    if args.answer_prefill is not None:
        raise ValueError("--auto-serve nie obsługuje --answer-prefill")
    url = urllib.parse.urlparse(validate_loopback_url(args.llama_url))
    if url.path or url.port is None:
        raise ValueError("--auto-serve wymaga --llama-url bez ścieżki")
    resolved = resolve_model(args.model, None)
    if resolved.key is None:
        raise ValueError("--auto-serve wymaga --model z listy przypiętych modeli")
    return AutoServe(model=resolved.key, port=url.port, **given)


def _cmd_mcp(args: argparse.Namespace) -> int:
    config = McpConfig(
        workspace=args.workspace,
        mode=args.mode,
        fallback=args.fallback,
        llama_url=args.llama_url,
        model=args.model,
        answer_prefill=args.answer_prefill,
        options=_options_from_args(args),
        auto_serve=_auto_serve_from_args(args),
    )
    return run_stdio(config)


def _add_locate_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--mode", choices=("agent", "rg"), default="agent")
    parser.add_argument(
        "--fallback",
        choices=("rg",),
        default=None,
        help="Jawny tryb zapasowy dla --mode agent przy awarii, timeoucie lub abstained",
    )
    parser.add_argument(
        "--llama-url",
        default=None,
        help="Adres lokalnego llama-server (tylko http://127.0.0.1 lub http://localhost)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=(
            f"Klucz przypiętego modelu (domyślnie {DEFAULT_MODEL}; "
            f"dostępne: {', '.join(PRODUCT_MODELS)}) albo własna nazwa"
        ),
    )
    parser.add_argument(
        "--answer-prefill",
        default=None,
        help="Prefill znacznika wywołania narzędzia dla własnego modelu (D-038)",
    )
    parser.add_argument("--max-files", type=int, default=MAX_FILES)
    parser.add_argument("--max-lines", type=int, default=DEFAULT_MAX_LINES)
    parser.add_argument("--no-line-limit", action="store_true", help="Wyłącza limit linii (D-029)")
    parser.add_argument(
        "--include-snippets",
        action="store_true",
        help="Dokleja kod z dysku jako `kind=file_slice` (D-013)",
    )
    parser.add_argument("--max-snippet-chars", type=int, default=DEFAULT_MAX_SNIPPET_CHARS)
    parser.add_argument("--max-tool-turns", type=int, default=D020.max_tool_turns)
    parser.add_argument("--max-calls-per-turn", type=int, default=D020.max_calls_per_turn)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument(
        "--tool-turn-tokens",
        type=int,
        default=None,
        help="Limit tokenów na turę z narzędziami (domyślnie z konfiguracji modelu)",
    )
    parser.add_argument("--timeout", type=float, default=DEFAULT_REQUEST_TIMEOUT_S)


def _cmd_serve(args: argparse.Namespace) -> int:
    return serve(
        args.model,
        lora=args.lora,
        lora_scale=args.lora_scale,
        port=args.port,
        llama_server=args.llama_server,
        llama_quantize=args.llama_quantize,
        models_dir=args.models_dir,
        context=args.context,
        threads=args.threads,
        log_path=args.log,
        sleep_idle_seconds=args.sleep_idle_seconds,
    )


def build_parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="anna-grep")
    commands = root.add_subparsers(dest="command", required=True)

    loc = commands.add_parser(
        "locate", help="Znajdź pliki i zakresy linii dla jednego zapytania (JSON na stdout)"
    )
    loc.set_defaults(run=_cmd_locate)
    loc.add_argument("--workspace", type=Path, required=True, help="Ścieżka do repozytorium")
    loc.add_argument("--query", required=True, help="Opis zadania albo `-` aby wczytać ze stdin")
    _add_locate_args(loc)

    mcp = commands.add_parser(
        "mcp", help="Uruchom serwer MCP po stdio z narzędziem locate (tylko do odczytu)"
    )
    mcp.set_defaults(run=_cmd_mcp)
    mcp.add_argument(
        "--workspace",
        type=Path,
        default=None,
        help="Opcjonalny katalog repozytorium przypinający wywołania narzędzia",
    )
    _add_locate_args(mcp)
    mcp.add_argument(
        "--auto-serve",
        action="store_true",
        help="Przy pierwszym pytaniu uruchom `anna-grep serve` na porcie z --llama-url",
    )
    mcp.add_argument("--lora", type=Path, default=None, help="Adapter GGUF (z --auto-serve)")
    mcp.add_argument("--llama-server", default=None, help="Program llama-server (z --auto-serve)")
    mcp.add_argument(
        "--models-dir", type=Path, default=None, help="Katalog na pliki GGUF (z --auto-serve)"
    )
    mcp.add_argument(
        "--sleep-idle-seconds",
        type=int,
        default=None,
        help=f"Po ilu sekundach bez pytań zwolnić pamięć (domyślnie {DEFAULT_SLEEP_IDLE_S})",
    )

    srv = commands.add_parser(
        "serve", help="Uruchom llama-server z przypiętym modelem na 127.0.0.1 (do Ctrl+C)"
    )
    srv.set_defaults(run=_cmd_serve)
    srv.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        choices=PRODUCT_MODELS,
        help=f"Przypięty model (domyślnie {DEFAULT_MODEL})",
    )
    srv.add_argument("--lora", type=Path, default=None, help="Adapter LoRA w GGUF")
    srv.add_argument("--lora-scale", type=float, default=1.0, help="Skala adaptera (z --lora)")
    srv.add_argument("--port", type=int, default=DEFAULT_PORT)
    srv.add_argument(
        "--llama-server", default="llama-server", help="Program llama-server (ścieżka albo nazwa)"
    )
    srv.add_argument(
        "--llama-quantize",
        default=None,
        help="Program llama-quantize; potrzebny tylko przy pierwszym pobraniu niektórych modeli",
    )
    srv.add_argument(
        "--models-dir", type=Path, default=DEFAULT_MODELS_DIR, help="Katalog na pliki GGUF"
    )
    srv.add_argument("--context", type=int, default=D033_CONTEXT)
    srv.add_argument("--threads", type=int, default=None, help="Domyślnie wszystkie rdzenie")
    srv.add_argument(
        "--sleep-idle-seconds",
        type=int,
        default=None,
        help="Po ilu sekundach bez pytań zwolnić pamięć (domyślnie nigdy)",
    )
    srv.add_argument("--log", type=Path, default=None, help="Plik logu llama-server")
    return root


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.run(args)
    except (ValueError, ToolError) as exc:
        print(f"anna-grep error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
