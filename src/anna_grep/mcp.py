from __future__ import annotations

import json
import sys
import traceback
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, BinaryIO, Protocol, TextIO

import anna_grep
from anna_grep.agent.llama import ModelError, validate_loopback_url
from anna_grep.autostart import AutoServe
from anna_grep.locate import (
    FallbackInfo,
    FallbackMode,
    LocateMode,
    LocateOptions,
    LocateResult,
    locate,
    resolve_model_config,
)
from anna_grep.tools import ToolError

LATEST_PROTOCOL_VERSION = "2025-11-25"
SUPPORTED_PROTOCOL_VERSIONS = (
    "2025-11-25",
    "2025-06-18",
    "2025-03-26",
    "2024-11-05",
)
MAX_MESSAGE_BYTES = 1_048_576

PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
SERVER_NOT_INITIALIZED = -32002
INTERNAL_ERROR = -32603

WHEN_TO_USE = (
    "Use it when you do not know which files implement a behaviour or cause a bug, instead of "
    "a series of exploratory searches. If you already know a symbol, string or path, use grep "
    "or read the file directly: that is faster."
)

_ALLOWED_TOOL_ARGS = frozenset(
    {
        "query",
        "workspace",
        "include_snippets",
        "max_files",
        "max_lines",
        "max_snippet_chars",
    }
)


def _contains_git_dir(path: Path) -> bool:
    return any(part.casefold() == ".git" for part in path.parts)


class LocateFn(Protocol):
    def __call__(
        self,
        workspace: Path,
        query: str,
        *,
        mode: LocateMode = ...,
        fallback: FallbackMode | None = ...,
        llama_url: str | None = ...,
        model: str | None = ...,
        answer_prefill: str | None = ...,
        options: LocateOptions | None = ...,
    ) -> LocateResult: ...


@dataclass(frozen=True)
class McpConfig:
    workspace: Path | None = None
    mode: LocateMode = "agent"
    fallback: FallbackMode | None = None
    llama_url: str | None = None
    model: str | None = None
    answer_prefill: str | None = None
    options: LocateOptions = field(default_factory=LocateOptions)
    auto_serve: AutoServe | None = None

    def __post_init__(self) -> None:
        if self.mode not in ("agent", "rg"):
            raise ValueError(f"nieznany tryb {self.mode!r}; dozwolone: 'agent', 'rg'")
        if self.fallback is not None and self.fallback != "rg":
            raise ValueError(f"nieznany fallback {self.fallback!r}; dozwolone: 'rg' albo None")
        if self.mode == "rg" and self.fallback is not None:
            raise ValueError("fallback='rg' jest dozwolony tylko dla mode='agent'")
        if not isinstance(self.options, LocateOptions):
            raise ValueError("options musi być instancją LocateOptions")
        if self.workspace is not None:
            resolved = Path(self.workspace).expanduser().resolve(strict=False)
            if _contains_git_dir(resolved):
                raise ValueError("workspace nie może wskazywać katalogu .git")
            if not resolved.is_dir():
                raise ValueError(f"katalog repozytorium nie istnieje: {self.workspace}")
            object.__setattr__(self, "workspace", resolved)
        if self.mode == "agent":
            if self.llama_url is None:
                raise ValueError("tryb 'agent' wymaga llama_url (adres lokalnego llama-server)")
            safe_url = validate_loopback_url(self.llama_url)
            resolve_model_config(self.model, self.answer_prefill)
            object.__setattr__(self, "llama_url", safe_url)
        elif (
            self.llama_url is not None or self.model is not None or self.answer_prefill is not None
        ):
            raise ValueError("llama_url, model i answer_prefill są używane tylko dla mode='agent'")
        if self.auto_serve is not None and self.mode != "agent":
            raise ValueError("--auto-serve jest używane tylko dla mode='agent'")


def _result_response(msg_id: str | int | None, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": msg_id, "result": result}


def _error_response(msg_id: str | int | None, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": code, "message": message}}


def _tool_error_result(message: str) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": message}], "isError": True}


def _is_valid_id(value: object) -> bool:
    return (
        value is None
        or isinstance(value, str)
        or (isinstance(value, int) and not isinstance(value, bool))
    )


def _require_positive_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} musi być liczbą całkowitą >= 1")
    return value


class McpServer:
    def __init__(
        self,
        config: McpConfig,
        *,
        locate_fn: LocateFn = locate,
        stderr: TextIO | None = None,
    ) -> None:
        self.config = config
        self._locate_fn = locate_fn
        self._stderr = stderr if stderr is not None else sys.stderr
        self.initialized = False

    def _tool_definition(self) -> dict[str, Any]:
        opts = self.config.options
        workspace_desc = (
            f"Optional subdirectory inside pinned workspace ({self.config.workspace})."
            if self.config.workspace is not None
            else "Absolute path to the target repository directory."
        )
        max_lines_schema: dict[str, Any] = {"type": "integer", "minimum": 1}
        if opts.max_lines is not None:
            max_lines_schema["default"] = opts.max_lines
        return {
            "name": "locate",
            "title": "Locate files and line ranges",
            "description": (
                "Find repository files and 1-based inclusive line ranges relevant to a task "
                f"or bug description. {WHEN_TO_USE} Read-only. Returns paths and "
                "line ranges by default; set include_snippets=true only when code slices are "
                "needed."
            ),
            "inputSchema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "query": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Task, bug report, or error description to locate.",
                    },
                    "workspace": {
                        "type": "string",
                        "minLength": 1,
                        "description": workspace_desc,
                    },
                    "include_snippets": {
                        "type": "boolean",
                        "default": opts.include_snippets,
                        "description": "Attach code slices from disk (increases token usage).",
                    },
                    "max_files": {
                        "type": "integer",
                        "minimum": 1,
                        "default": opts.max_files,
                    },
                    "max_lines": max_lines_schema,
                    "max_snippet_chars": {
                        "type": "integer",
                        "minimum": 1,
                        "default": opts.max_snippet_chars,
                    },
                },
                "required": (
                    ["query"] if self.config.workspace is not None else ["query", "workspace"]
                ),
            },
            "annotations": {
                "readOnlyHint": True,
                "destructiveHint": False,
                "idempotentHint": True,
                "openWorldHint": False,
            },
        }

    def _resolve_workspace(self, raw: object) -> Path:
        if self.config.workspace is not None:
            if raw is None:
                return self.config.workspace
            if not isinstance(raw, str) or not raw.strip():
                raise ValueError("workspace musi być niepustym napisem")
            candidate = Path(raw).expanduser()
            if not candidate.is_absolute():
                candidate = self.config.workspace / candidate
            resolved = candidate.resolve(strict=False)
            if not resolved.is_relative_to(self.config.workspace):
                raise ValueError("workspace wykracza poza przypięty katalog serwera")
            if _contains_git_dir(resolved.relative_to(self.config.workspace)):
                raise ValueError("workspace nie może wskazywać katalogu .git")
            if not resolved.is_dir():
                raise ValueError(f"katalog repozytorium nie istnieje: {raw}")
            return resolved

        if raw is None:
            raise ValueError("workspace jest wymagany, gdy serwer nie ma ustawionego --workspace")
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError("workspace musi być niepustym napisem")
        candidate = Path(raw).expanduser()
        if not candidate.is_absolute():
            raise ValueError("workspace musi być ścieżką bezwzględną")
        resolved = candidate.resolve(strict=False)
        if _contains_git_dir(resolved):
            raise ValueError("workspace nie może wskazywać katalogu .git")
        if not resolved.is_dir():
            raise ValueError(f"katalog repozytorium nie istnieje: {raw}")
        return resolved

    def _parse_locate_args(self, arguments: dict[str, Any]) -> tuple[Path, str, LocateOptions]:
        unknown = sorted(set(arguments) - _ALLOWED_TOOL_ARGS)
        if unknown:
            raise ValueError(f"nieznane argumenty: {', '.join(unknown)}")
        query = arguments.get("query")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query musi być niepustym napisem")
        workspace = self._resolve_workspace(arguments.get("workspace"))
        overrides: dict[str, Any] = {}
        if "include_snippets" in arguments:
            include_snippets = arguments["include_snippets"]
            if not isinstance(include_snippets, bool):
                raise ValueError("include_snippets musi być bool")
            overrides["include_snippets"] = include_snippets
        for key in ("max_files", "max_lines", "max_snippet_chars"):
            if key in arguments:
                overrides[key] = _require_positive_int(key, arguments[key])
        options = replace(self.config.options, **overrides) if overrides else self.config.options
        return workspace, query, options

    def _handle_initialize(
        self, msg_id: str | int | None, params: dict[str, Any]
    ) -> dict[str, Any]:
        requested = params.get("protocolVersion")
        if requested is not None and not isinstance(requested, str):
            return _error_response(msg_id, INVALID_PARAMS, "protocolVersion must be a string")
        version = requested if requested in SUPPORTED_PROTOCOL_VERSIONS else LATEST_PROTOCOL_VERSION
        self.initialized = True
        return _result_response(
            msg_id,
            {
                "protocolVersion": version,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "anna-grep", "version": anna_grep.__version__},
                "instructions": (
                    "locate finds repository files and line ranges from a task description. "
                    f"{WHEN_TO_USE} It is read-only and omits code snippets by default to save "
                    "tokens."
                ),
            },
        )

    def _locate(self, workspace: Path, query: str, options: LocateOptions) -> LocateResult:
        config = self.config
        if config.auto_serve is not None:
            try:
                config.auto_serve.ensure()
            except (ModelError, OSError) as exc:
                self._stderr.write(f"anna-grep mcp: {exc}\n")
                self._stderr.flush()
                if config.fallback != "rg":
                    raise ModelError(str(exc)) from exc
                trigger = FallbackInfo(
                    trigger_status="failed",
                    trigger_reason=str(exc),
                    trigger_model_version=resolve_model_config(config.model, None)[0],
                )
                result = self._locate_fn(workspace, query, mode="rg", options=options)
                return replace(result, fallback=trigger)
        return self._locate_fn(
            workspace,
            query,
            mode=config.mode,
            fallback=config.fallback,
            llama_url=config.llama_url,
            model=config.model,
            answer_prefill=config.answer_prefill,
            options=options,
        )

    def _handle_tool_call(self, msg_id: str | int | None, params: dict[str, Any]) -> dict[str, Any]:
        name = params.get("name")
        if name != "locate":
            return _error_response(msg_id, INVALID_PARAMS, f"unknown tool: {name!r}")
        arguments = params.get("arguments", {})
        if not isinstance(arguments, dict):
            return _error_response(msg_id, INVALID_PARAMS, "arguments must be an object")
        try:
            workspace, query, options = self._parse_locate_args(arguments)
            result = self._locate(workspace, query, options)
        except (ValueError, ToolError, ModelError) as exc:
            return _result_response(msg_id, _tool_error_result(str(exc)))
        except Exception as exc:  # noqa: BLE001
            self._stderr.write(f"anna-grep mcp internal error: {type(exc).__name__}: {exc}\n")
            traceback.print_exc(file=self._stderr)
            self._stderr.flush()
            return _error_response(msg_id, INTERNAL_ERROR, f"internal error: {type(exc).__name__}")
        return _result_response(
            msg_id,
            {
                "content": [{"type": "text", "text": result.to_json()}],
                "isError": result.status == "failed",
            },
        )

    def handle_message(self, raw_line: str) -> dict[str, Any] | None:
        try:
            payload = json.loads(raw_line)
        except (ValueError, RecursionError):
            return _error_response(None, PARSE_ERROR, "Parse error: invalid JSON")
        if not isinstance(payload, dict):
            return _error_response(None, INVALID_REQUEST, "Invalid Request: expected JSON object")

        is_notification = "id" not in payload
        raw_id = payload.get("id")
        if not is_notification and not _is_valid_id(raw_id):
            return _error_response(None, INVALID_REQUEST, "Invalid Request: invalid id")
        msg_id: str | int | None = raw_id if not is_notification else None

        if payload.get("jsonrpc") != "2.0":
            return _error_response(
                msg_id, INVALID_REQUEST, "Invalid Request: jsonrpc must be '2.0'"
            )
        method = payload.get("method")
        if not isinstance(method, str) or not method:
            return _error_response(
                msg_id, INVALID_REQUEST, "Invalid Request: method must be a non-empty string"
            )
        params = payload.get("params", {})
        if not isinstance(params, dict):
            return (
                None
                if is_notification
                else _error_response(msg_id, INVALID_PARAMS, "Invalid params: expected object")
            )
        if is_notification:
            return None

        if method == "initialize":
            return self._handle_initialize(msg_id, params)
        if method == "ping":
            return _result_response(msg_id, {})
        if method in ("tools/list", "tools/call"):
            if not self.initialized:
                return _error_response(msg_id, SERVER_NOT_INITIALIZED, "Server not initialized")
            if method == "tools/list":
                return _result_response(msg_id, {"tools": [self._tool_definition()]})
            return self._handle_tool_call(msg_id, params)
        return _error_response(msg_id, METHOD_NOT_FOUND, f"Method not found: {method}")


def run_stdio(
    config: McpConfig,
    *,
    stdin: BinaryIO | None = None,
    stdout: BinaryIO | None = None,
    stderr: TextIO | None = None,
    locate_fn: LocateFn = locate,
) -> int:
    in_stream = stdin if stdin is not None else sys.stdin.buffer
    out_stream = stdout if stdout is not None else sys.stdout.buffer
    server = McpServer(config, locate_fn=locate_fn, stderr=stderr)
    try:
        while True:
            raw = in_stream.readline(MAX_MESSAGE_BYTES + 1)
            if not raw:
                return 0
            if len(raw) > MAX_MESSAGE_BYTES:
                if not raw.endswith(b"\n"):
                    while True:
                        chunk = in_stream.readline(MAX_MESSAGE_BYTES)
                        if not chunk or chunk.endswith(b"\n"):
                            break
                response: dict[str, Any] | None = _error_response(
                    None, INVALID_REQUEST, "Invalid Request: message too large"
                )
            else:
                stripped = raw.strip()
                if not stripped:
                    continue
                try:
                    decoded = stripped.decode("utf-8")
                except UnicodeDecodeError:
                    response = _error_response(None, PARSE_ERROR, "Parse error: invalid UTF-8")
                else:
                    response = server.handle_message(decoded)
            if response is None:
                continue
            encoded = (json.dumps(response, ensure_ascii=True, allow_nan=False) + "\n").encode(
                "utf-8"
            )
            out_stream.write(encoded)
            out_stream.flush()
    except (BrokenPipeError, KeyboardInterrupt):
        return 0
