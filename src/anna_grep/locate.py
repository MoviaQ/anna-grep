"""Interfejs pojedynczego zapytania (`locate`) dla integracji z `windup-gate` i CLI.

Nie uruchamia własnego serwera HTTP ani wag w procesie: w trybie `agent` łączy się z już
działającym lokalnym `llama-server` (wyłącznie loopback), a w trybie `rg` działa bez modelu.
Pozwala też opcjonalnie dokleić rzeczywisty kod z dysku (D-013) z jawnym budżetem znaków.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

from anna_grep.agent.llama import DEFAULT_MODEL, MODELS, LlamaServerPolicy, validate_loopback_url
from anna_grep.agent.loop import D020, NO_VALID_LOCATIONS, Budget, Policy, run_episode
from anna_grep.answer import Location, truncate
from anna_grep.baselines.rg_baseline import run_rg_baseline
from anna_grep.limits import AGENT_LIMITS, DEFAULT_MAX_LINES, MAX_FILES, RG_LIMITS
from anna_grep.tools import Limits, RepoTools, ToolError

SCHEMA_VERSION = 1
SOURCE_NAME = "anna-grep"

DEFAULT_MAX_SNIPPET_CHARS = 12_000
DEFAULT_MAX_TOKENS = 1024
DEFAULT_REQUEST_TIMEOUT_S = 120.0

LocateMode = Literal["agent", "rg"]
FallbackMode = Literal["rg"]
LocateStatus = Literal["ok", "abstained", "failed"]
ItemKind = Literal["file_path", "file_slice"]


@dataclass(frozen=True)
class LocateOptions:
    """Opcje wyszukiwania i limitowania odpowiedzi dla jednego zapytania."""

    max_files: int = MAX_FILES
    max_lines: int | None = DEFAULT_MAX_LINES
    include_snippets: bool = False
    max_snippet_chars: int = DEFAULT_MAX_SNIPPET_CHARS
    budget: Budget = D020
    limits: Limits | None = None
    max_tokens: int = DEFAULT_MAX_TOKENS
    tool_turn_tokens: int | None = None
    timeout_s: float = DEFAULT_REQUEST_TIMEOUT_S
    path_example: str | None = None

    def __post_init__(self) -> None:
        _validate_positive_int("max_files", self.max_files)
        if self.max_lines is not None:
            _validate_positive_int("max_lines", self.max_lines)
        _validate_positive_int("max_snippet_chars", self.max_snippet_chars)
        _validate_positive_int("max_tokens", self.max_tokens)
        if self.tool_turn_tokens is not None:
            _validate_positive_int("tool_turn_tokens", self.tool_turn_tokens)
        _validate_positive_float("timeout_s", self.timeout_s)
        if not isinstance(self.include_snippets, bool):
            raise ValueError("include_snippets musi być bool")
        if not isinstance(self.budget, Budget):
            raise ValueError("budget musi być instancją Budget")
        if self.limits is not None and not isinstance(self.limits, Limits):
            raise ValueError("limits musi być instancją Limits albo None")
        if self.path_example is not None and not isinstance(self.path_example, str):
            raise ValueError("path_example musi być napisem albo None")


@dataclass(frozen=True)
class LocateItem:
    """Pozycja odpowiedzi zgodna z `windup_gate.types.ContextItem` (bez pola `score`)."""

    kind: ItemKind
    source: str
    path: str
    start_line: int
    end_line: int
    content: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "source": self.source,
            "path": self.path,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "content": self.content,
        }


@dataclass(frozen=True)
class LocateStats:
    turns: int = 0
    tool_turns: int = 0
    budget_violations: int = 0
    answer_lines_seen: int = 0
    answer_lines_total: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "turns": self.turns,
            "tool_turns": self.tool_turns,
            "budget_violations": self.budget_violations,
            "answer_lines_seen": self.answer_lines_seen,
            "answer_lines_total": self.answer_lines_total,
        }


@dataclass(frozen=True)
class FallbackInfo:
    """Jawny ślad przełączenia z trybu głównego na tryb zapasowy."""

    trigger_status: Literal["failed", "abstained"]
    trigger_reason: str | None
    trigger_model_version: str
    from_mode: Literal["agent"] = "agent"
    to_mode: Literal["rg"] = "rg"

    def to_dict(self) -> dict[str, Any]:
        return {
            "from_mode": self.from_mode,
            "to_mode": self.to_mode,
            "trigger_status": self.trigger_status,
            "trigger_reason": self.trigger_reason,
            "trigger_model_version": self.trigger_model_version,
        }


@dataclass(frozen=True)
class LocateResult:
    status: LocateStatus
    reason: str | None
    mode: LocateMode
    model_version: str
    items: list[LocateItem] = field(default_factory=list)
    rejected: list[dict[str, Any]] = field(default_factory=list)
    truncated: bool = False
    omitted_lines: int = 0
    truncated_snippets: bool = False
    omitted_chars: int = 0
    latency_ms: float = 0.0
    stats: LocateStats = field(default_factory=LocateStats)
    fallback: FallbackInfo | None = None
    schema_version: int = SCHEMA_VERSION

    @property
    def fallback_used(self) -> bool:
        return self.fallback is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "status": self.status,
            "reason": self.reason,
            "mode": self.mode,
            "model_version": self.model_version,
            "items": [item.to_dict() for item in self.items],
            "rejected": self.rejected,
            "truncated": self.truncated,
            "omitted_lines": self.omitted_lines,
            "truncated_snippets": self.truncated_snippets,
            "omitted_chars": self.omitted_chars,
            "latency_ms": round(self.latency_ms, 3),
            "stats": self.stats.to_dict(),
            "fallback_used": self.fallback_used,
            "fallback": self.fallback.to_dict() if self.fallback is not None else None,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, allow_nan=False)


@dataclass(frozen=True)
class ResolvedModel:
    """Rozstrzygnięty model wraz z prefillem i domyślnym limitem tury narzędziowej."""

    key: str | None
    version: str
    answer_prefill: str
    default_tool_turn_tokens: int | None


def resolve_model(model: str | None, answer_prefill: str | None) -> ResolvedModel:
    """Rozstrzyga nazwę modelu, jego prefill odpowiedzi oraz domyślny limit tury."""
    known = ", ".join(sorted(MODELS))
    if model is not None:
        if not model.strip():
            raise ValueError("model nie może być pusty")
        if model in MODELS:
            pin = MODELS[model]
            if answer_prefill is not None and answer_prefill != pin.answer_prefill:
                raise ValueError(
                    f"answer_prefill dla {model!r} nie pasuje do przypiętej wartości; "
                    "usuń --answer-prefill albo podaj własną nazwę --model"
                )
            return ResolvedModel(
                key=model,
                version=f"anna-grep:{model}",
                answer_prefill=pin.answer_prefill,
                default_tool_turn_tokens=pin.default_tool_turn_tokens,
            )
        if not answer_prefill:
            raise ValueError(
                f"nieznany model {model!r}; znane: {known} (dla własnego podaj --answer-prefill)"
            )
        return ResolvedModel(
            key=None,
            version=f"custom:{model}",
            answer_prefill=answer_prefill,
            default_tool_turn_tokens=None,
        )
    if answer_prefill is None:
        pin = MODELS[DEFAULT_MODEL]
        return ResolvedModel(
            key=DEFAULT_MODEL,
            version=f"anna-grep:{DEFAULT_MODEL}",
            answer_prefill=pin.answer_prefill,
            default_tool_turn_tokens=pin.default_tool_turn_tokens,
        )
    if not answer_prefill:
        raise ValueError(f"podaj --model ({known}) albo niepusty --answer-prefill")
    return ResolvedModel(
        key=None,
        version="custom:llama-server",
        answer_prefill=answer_prefill,
        default_tool_turn_tokens=None,
    )


def resolve_model_config(model: str | None, answer_prefill: str | None) -> tuple[str, str]:
    """Zwraca `(model_version, answer_prefill)` bez zgadywania szablonu odpowiedzi (D-038)."""
    resolved = resolve_model(model, answer_prefill)
    return resolved.version, resolved.answer_prefill


def _validate_positive_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} musi być liczbą całkowitą >= 1")


def _validate_positive_float(name: str, value: float) -> None:
    valid = not isinstance(value, bool) and isinstance(value, (int, float))
    if valid:
        try:
            valid = math.isfinite(value) and value > 0
        except OverflowError:
            valid = False
    if not valid:
        raise ValueError(f"{name} musi być skończoną liczbą > 0")


def _build_items(
    locations: list[Location],
    tools: RepoTools,
    *,
    include_snippets: bool,
    max_snippet_chars: int,
) -> tuple[list[LocateItem], bool, int]:
    """Buduje listę pozycji; ze snippetami pilnuje twardego limitu znaków na całym wyjściu."""
    if not include_snippets:
        return (
            [
                LocateItem(
                    kind="file_path",
                    source=SOURCE_NAME,
                    path=loc.path,
                    start_line=loc.start_line,
                    end_line=loc.end_line,
                    content="",
                )
                for loc in locations
            ],
            False,
            0,
        )

    cache: dict[str, list[str]] = {}
    items: list[LocateItem] = []
    remaining = max_snippet_chars
    omitted_chars = 0
    truncated = False

    for loc in locations:
        if loc.path not in cache:
            cache[loc.path] = tools.read_lines(loc.path)
        file_lines = cache[loc.path]
        if loc.start_line < 1 or loc.end_line < loc.start_line or loc.end_line > len(file_lines):
            raise ToolError(
                f"zakres {loc.start_line}-{loc.end_line} poza plikiem "
                f"{loc.path} ({len(file_lines)} linii)"
            )
        formatted = [
            tools.format_line(line_no, file_lines[line_no - 1])
            for line_no in range(loc.start_line, loc.end_line + 1)
        ]
        if truncated:
            omitted_chars += len("\n".join(formatted))
            continue

        kept: list[str] = []
        used = 0
        for idx, row in enumerate(formatted):
            cost = len(row) if not kept else len(row) + 1
            if used + cost <= remaining:
                kept.append(row)
                used += cost
            else:
                truncated = True
                omitted_chars += len("\n".join(formatted[idx:]))
                break

        if kept:
            items.append(
                LocateItem(
                    kind="file_slice",
                    source=SOURCE_NAME,
                    path=loc.path,
                    start_line=loc.start_line,
                    end_line=loc.start_line + len(kept) - 1,
                    content="\n".join(kept),
                )
            )
            remaining -= used

    return items, truncated, omitted_chars


def _finalize_result(
    *,
    mode: LocateMode,
    model_version: str,
    locations: list[Location],
    rejected: list[dict[str, Any]],
    tools: RepoTools,
    options: LocateOptions,
    started: float,
    stats: LocateStats,
) -> LocateResult:
    clipped = truncate(locations, max_files=options.max_files, max_lines=options.max_lines)
    try:
        items, truncated_snippets, omitted_chars = _build_items(
            clipped.locations,
            tools,
            include_snippets=options.include_snippets,
            max_snippet_chars=options.max_snippet_chars,
        )
    except ToolError as exc:
        return LocateResult(
            status="failed",
            reason=f"nie udało się odczytać fragmentu kodu: {exc}",
            mode=mode,
            model_version=model_version,
            rejected=rejected,
            truncated=clipped.truncated,
            omitted_lines=clipped.omitted_lines,
            latency_ms=(time.perf_counter() - started) * 1000,
            stats=stats,
        )
    latency_ms = (time.perf_counter() - started) * 1000
    if not items:
        reason = "snippet_budget_exceeded" if truncated_snippets else "no_matches"
        return LocateResult(
            status="abstained",
            reason=reason,
            mode=mode,
            model_version=model_version,
            rejected=rejected,
            truncated=clipped.truncated,
            omitted_lines=clipped.omitted_lines,
            truncated_snippets=truncated_snippets,
            omitted_chars=omitted_chars,
            latency_ms=latency_ms,
            stats=stats,
        )
    return LocateResult(
        status="ok",
        reason=None,
        mode=mode,
        model_version=model_version,
        items=items,
        rejected=rejected,
        truncated=clipped.truncated,
        omitted_lines=clipped.omitted_lines,
        truncated_snippets=truncated_snippets,
        omitted_chars=omitted_chars,
        latency_ms=latency_ms,
        stats=stats,
    )


def _run_agent(
    root: Path,
    query: str,
    policy: Policy,
    model_version: str,
    options: LocateOptions,
    started: float,
) -> LocateResult:
    """Wewnętrzna ścieżka agenta (używana też przez testy jednostkowe z własną `Policy`)."""
    try:
        tools = RepoTools(
            root,
            options.limits or AGENT_LIMITS,
            grep_scope=True,
            grep_rank=True,
        )
        episode = run_episode(
            policy, tools, query, options.budget, path_example=options.path_example
        )
    except ToolError as exc:
        return LocateResult(
            status="failed",
            reason=str(exc),
            mode="agent",
            model_version=model_version,
            latency_ms=(time.perf_counter() - started) * 1000,
        )
    stats = LocateStats(
        turns=len(episode.turns),
        tool_turns=episode.tool_turns,
        budget_violations=episode.budget_violations,
        answer_lines_seen=episode.answer_lines_seen,
        answer_lines_total=episode.answer_lines_total,
    )
    if episode.status != "ok":
        if episode.reason_code == NO_VALID_LOCATIONS:
            return LocateResult(
                status="abstained",
                reason="no_matches",
                mode="agent",
                model_version=model_version,
                rejected=episode.rejected,
                latency_ms=(time.perf_counter() - started) * 1000,
                stats=stats,
            )
        return LocateResult(
            status="failed",
            reason=episode.reason,
            mode="agent",
            model_version=model_version,
            rejected=episode.rejected,
            latency_ms=(time.perf_counter() - started) * 1000,
            stats=stats,
        )
    return _finalize_result(
        mode="agent",
        model_version=model_version,
        locations=episode.locations,
        rejected=episode.rejected,
        tools=tools,
        options=options,
        started=started,
        stats=stats,
    )


def _run_rg(
    root: Path,
    query: str,
    opts: LocateOptions,
    started: float,
) -> LocateResult:
    try:
        tools = RepoTools(root, opts.limits or RG_LIMITS)
        rg_result = run_rg_baseline(tools, query, multilang=True)
    except ToolError as exc:
        return LocateResult(
            status="failed",
            reason=str(exc),
            mode="rg",
            model_version="rg-baseline",
            latency_ms=(time.perf_counter() - started) * 1000,
        )
    return _finalize_result(
        mode="rg",
        model_version="rg-baseline",
        locations=rg_result.locations,
        rejected=[],
        tools=tools,
        options=opts,
        started=started,
        stats=LocateStats(answer_lines_total=sum(loc.n_lines for loc in rg_result.locations)),
    )


def locate(
    workspace: Path,
    query: str,
    *,
    mode: LocateMode = "agent",
    fallback: FallbackMode | None = None,
    llama_url: str | None = None,
    model: str | None = None,
    answer_prefill: str | None = None,
    options: LocateOptions | None = None,
) -> LocateResult:
    """Lokalizuje pliki i zakresy linii dla jednego zapytania w repozytorium `workspace`."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query musi być niepustym napisem")
    if mode not in ("agent", "rg"):
        raise ValueError(f"nieznany tryb {mode!r}; dozwolone: 'agent', 'rg'")
    if fallback is not None and fallback != "rg":
        raise ValueError(f"nieznany fallback {fallback!r}; dozwolone: 'rg' albo None")
    if mode == "rg" and fallback is not None:
        raise ValueError("fallback='rg' jest dozwolony tylko dla mode='agent'")

    root = Path(workspace)
    if not root.is_dir():
        raise ValueError(f"katalog repozytorium nie istnieje: {workspace}")

    opts = options or LocateOptions()
    started = time.perf_counter()

    if mode == "rg":
        return _run_rg(root, query, opts, started)

    if llama_url is None:
        raise ValueError("tryb 'agent' wymaga llama_url (adres lokalnego llama-server)")
    safe_url = validate_loopback_url(llama_url)
    resolved = resolve_model(model, answer_prefill)
    tool_turn_tokens = (
        opts.tool_turn_tokens
        if opts.tool_turn_tokens is not None
        else resolved.default_tool_turn_tokens
    )
    policy = LlamaServerPolicy(
        base_url=safe_url,
        max_tokens=opts.max_tokens,
        tool_turn_tokens=tool_turn_tokens,
        temperature=0.0,
        seed=0,
        enable_thinking=False,
        answer_prefill=resolved.answer_prefill,
        timeout=opts.timeout_s,
    )
    result = _run_agent(root, query, policy, resolved.version, opts, started)
    if fallback == "rg" and result.status in ("failed", "abstained"):
        rg_result = _run_rg(root, query, opts, started)
        return replace(
            rg_result,
            fallback=FallbackInfo(
                trigger_status=result.status,
                trigger_reason=result.reason,
                trigger_model_version=result.model_version,
            ),
        )
    return result
