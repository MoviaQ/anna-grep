"""Interfejs pojedynczego zapytania (`locate`) dla integracji z `windup-gate` i CLI.

Nie uruchamia własnego serwera HTTP ani wag w procesie: w trybie `agent` łączy się z już
działającym lokalnym `llama-server` (wyłącznie loopback), a w trybie `rg` działa bez modelu.
Pozwala też opcjonalnie dokleić rzeczywisty kod z dysku (D-013) z jawnym budżetem znaków.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

from anna_grep.agent.llama import MODELS, LlamaServerPolicy
from anna_grep.agent.loop import D020, Budget, Policy, run_episode
from anna_grep.answer import Location, truncate, validate_answer
from anna_grep.baselines.rg_baseline import MAX_MATCHES, run_rg_baseline
from anna_grep.tools import Limits, RepoTools, ToolError

SCHEMA_VERSION = 1
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost"})
SOURCE_NAME = "anna-grep"

# Domyślne wartości zgodne z D-029 (5 plików, 200 linii) i domyślnym budżetem `windup-gate`
# (`Policy.max_context_chars = 12_000`). Wszystkie można nadpisać argumentami.
DEFAULT_MAX_FILES = 5
DEFAULT_MAX_LINES = 200
DEFAULT_MAX_SNIPPET_CHARS = 12_000
DEFAULT_MAX_TOKENS = 1024  # D-033
DEFAULT_REQUEST_TIMEOUT_S = 120.0

# Limity narzędzi zgodne z D-032 (bez importu `harness.run_baseline`, żeby nie wciągać `pyarrow`).
DEFAULT_AGENT_LIMITS = Limits(
    max_read_lines=200,
    max_grep_matches=50,
    max_glob_results=100,
    max_line_chars=300,
    grep_timeout_s=10.0,
)
DEFAULT_RG_LIMITS = Limits(
    max_read_lines=100_000,
    max_grep_matches=MAX_MATCHES,
    max_glob_results=1_000_000,
    max_line_chars=500,
    grep_timeout_s=60.0,
)

LocateMode = Literal["agent", "rg"]
LocateStatus = Literal["ok", "abstained", "failed"]
ItemKind = Literal["file_path", "file_slice"]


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
    schema_version: int = SCHEMA_VERSION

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
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, allow_nan=False)


def validate_loopback_url(url: str) -> str:
    """Weryfikuje, że adres `llama-server` to lokalny HTTP na loopback (127.0.0.1/localhost)."""
    if not isinstance(url, str) or not url.strip():
        raise ValueError("llama_url musi być niepustym adresem URL")
    parsed = urlparse(url.strip())
    if parsed.scheme != "http":
        raise ValueError(f"llama_url musi używać http:// na loopback, otrzymano: {url!r}")
    if parsed.hostname is None or parsed.hostname.lower() not in LOOPBACK_HOSTS:
        raise ValueError(f"llama_url musi wskazywać 127.0.0.1 lub localhost, otrzymano: {url!r}")
    if parsed.query or parsed.fragment or parsed.username or parsed.password:
        raise ValueError(f"llama_url nie może zawierać poświadczeń, query ani fragmentu: {url!r}")
    port = parsed.port if parsed.port is not None else 80
    if not 1 <= port <= 65535:
        raise ValueError(f"nieprawidłowy port w llama_url: {url!r}")
    base_path = parsed.path.rstrip("/")
    return f"http://127.0.0.1:{port}{base_path}"


def resolve_model_config(model: str | None, answer_prefill: str | None) -> tuple[str, str]:
    """Zwraca `(model_version, answer_prefill)` bez zgadywania szablonu odpowiedzi (D-038)."""
    known = ", ".join(sorted(MODELS))
    if model is not None:
        if not model.strip():
            raise ValueError("model nie może być pusty")
        if model in MODELS:
            pinned = MODELS[model].answer_prefill
            if answer_prefill is not None and answer_prefill != pinned:
                raise ValueError(
                    f"answer_prefill dla {model!r} nie pasuje do przypiętej wartości; "
                    "usuń --answer-prefill albo podaj własną nazwę --model"
                )
            return f"anna-grep:{model}", pinned
        if not answer_prefill:
            raise ValueError(
                f"nieznany model {model!r}; znane: {known} (dla własnego podaj --answer-prefill)"
            )
        return f"custom:{model}", answer_prefill
    if not answer_prefill:
        raise ValueError(f"podaj --model ({known}) albo --answer-prefill")
    return "custom:llama-server", answer_prefill


def _validate_positive_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} musi być liczbą całkowitą >= 1")


def _validate_positive_float(name: str, value: float) -> None:
    if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} musi być skończoną liczbą > 0")


def _clip_line(line: str, max_chars: int) -> str:
    if len(line) <= max_chars:
        return line
    return f"{line[:max_chars]}… [+{len(line) - max_chars} znaków]"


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
        formatted = [
            f"{line_no}: {_clip_line(file_lines[line_no - 1], tools.limits.max_line_chars)}"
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
                rest = formatted[idx:]
                omitted_chars += len("\n".join(rest))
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
    max_files: int,
    max_lines: int | None,
    include_snippets: bool,
    max_snippet_chars: int,
    started: float,
    stats: LocateStats,
) -> LocateResult:
    clipped = truncate(locations, max_files=max_files, max_lines=max_lines)
    items, truncated_snippets, omitted_chars = _build_items(
        clipped.locations,
        tools,
        include_snippets=include_snippets,
        max_snippet_chars=max_snippet_chars,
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


def locate(
    workspace: Path,
    query: str,
    *,
    mode: LocateMode = "agent",
    llama_url: str | None = None,
    model: str | None = None,
    answer_prefill: str | None = None,
    budget: Budget = D020,
    limits: Limits | None = None,
    max_files: int = DEFAULT_MAX_FILES,
    max_lines: int | None = DEFAULT_MAX_LINES,
    include_snippets: bool = False,
    max_snippet_chars: int = DEFAULT_MAX_SNIPPET_CHARS,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    timeout_s: float = DEFAULT_REQUEST_TIMEOUT_S,
    path_example: str | None = None,
    policy: Policy | None = None,
) -> LocateResult:
    """Lokalizuje pliki i zakresy linii dla jednego zapytania w repozytorium `workspace`."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query musi być niepustym napisem")
    if mode not in ("agent", "rg"):
        raise ValueError(f"nieznany tryb {mode!r}; dozwolone: 'agent', 'rg'")
    _validate_positive_int("max_files", max_files)
    if max_lines is not None:
        _validate_positive_int("max_lines", max_lines)
    _validate_positive_int("max_snippet_chars", max_snippet_chars)
    _validate_positive_int("max_tokens", max_tokens)
    _validate_positive_float("timeout_s", timeout_s)

    root = Path(workspace)
    if not root.is_dir():
        raise ValueError(f"katalog repozytorium nie istnieje: {workspace}")

    started = time.perf_counter()

    if mode == "rg":
        tools = RepoTools(root, limits or DEFAULT_RG_LIMITS)
        try:
            rg_result = run_rg_baseline(tools, query)
        except ToolError as exc:
            return LocateResult(
                status="failed",
                reason=str(exc),
                mode="rg",
                model_version="rg-baseline",
                latency_ms=(time.perf_counter() - started) * 1000,
            )
        raw = [
            {"path": loc.path, "start_line": loc.start_line, "end_line": loc.end_line}
            for loc in rg_result.locations
        ]
        checked = validate_answer(raw, tools)
        rejected = [{"index": r.index, "reason": r.reason} for r in checked.rejected]
        return _finalize_result(
            mode="rg",
            model_version="rg-baseline",
            locations=checked.locations,
            rejected=rejected,
            tools=tools,
            max_files=max_files,
            max_lines=max_lines,
            include_snippets=include_snippets,
            max_snippet_chars=max_snippet_chars,
            started=started,
            stats=LocateStats(answer_lines_total=sum(loc.n_lines for loc in checked.locations)),
        )

    if policy is None:
        if llama_url is None:
            raise ValueError("tryb 'agent' wymaga llama_url (adres lokalnego llama-server)")
        safe_url = validate_loopback_url(llama_url)
        model_version, resolved_prefill = resolve_model_config(model, answer_prefill)
        active_policy: Policy = LlamaServerPolicy(
            base_url=safe_url,
            max_tokens=max_tokens,
            temperature=0.0,
            seed=0,
            enable_thinking=False,
            answer_prefill=resolved_prefill,
            timeout=timeout_s,
        )
    else:
        active_policy = policy
        model_version = f"custom:{model}" if model else "custom:policy"

    tools = RepoTools(root, limits or DEFAULT_AGENT_LIMITS)
    episode = run_episode(active_policy, tools, query, budget, path_example=path_example)
    stats = LocateStats(
        turns=len(episode.turns),
        tool_turns=episode.tool_turns,
        budget_violations=episode.budget_violations,
        answer_lines_seen=episode.answer_lines_seen,
        answer_lines_total=episode.answer_lines_total,
    )
    if episode.status != "ok":
        if episode.reason == "odpowiedź bez poprawnych pozycji":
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
        max_files=max_files,
        max_lines=max_lines,
        include_snippets=include_snippets,
        max_snippet_chars=max_snippet_chars,
        started=started,
        stats=stats,
    )
