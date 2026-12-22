"""Pętla agenta: budżet egzekwowany przez program (D-020), logi (D-014), jawna awaria (D-015).

Budżet: najwyżej `max_tool_turns` tur z narzędziami i `max_calls_per_turn` wywołań na turę,
potem jeden krok tylko-odpowiedź, w którym jedynym narzędziem jest `finish`. Nadmiarowe
wywołania nie są wykonywane: model dostaje jawny komunikat o odrzuceniu, a log zapisuje
naruszenie. Prompt nie jest mechanizmem budżetu; tylko informuje model o zasadach.

Model jest wymienny (`Policy`): dostaje historię w formacie czatu OpenAI (ten sam, którego
używa serwer llama.cpp, D-024) i listę narzędzi, a zwraca jedną wypowiedź. Historia jest
tylko dopisywana, więc prefiks promptu zostaje stały między turami: to warunek ponownego
użycia cache prefiksu (synteza 2026-12-07, §1.4).
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

from anna_grep.agent.prompts import (
    MAX_LOCATIONS,
    budget_note,
    system_prompt,
    tool_specs,
    user_prompt,
)
from anna_grep.answer import Location, validate_answer
from anna_grep.tools import RepoTools, ToolError, ToolResult

FINISH = "finish"
# Początki wyników narzędzi, po których rozpoznają je `train.select` i `train.sft`;
# zmiana tu zmienia filtr danych i maskę SFT (wiąże je test w `tests/agent/test_loop.py`).
TOOL_ERROR_PREFIX = "Błąd: "
SAME_CALL_PREFIX = "Same call as in turn"
NO_VALID_LOCATIONS = "no_valid_locations"
# Krok tylko-odpowiedź (D-034, D-035): gramatyka serwera dopuszcza wyłącznie `finish`,
# a lista narzędzi w prompcie zostaje ta sama, więc cache prefiksu nie przepada.
FINISH_CHOICE: dict[str, Any] = {"type": "function", "function": {"name": FINISH}}
ToolChoice = str | dict[str, Any]
_SEARCH_TOOLS = ("grep", "glob", "read")


@dataclass(frozen=True)
class Budget:
    max_tool_turns: int
    max_calls_per_turn: int

    def __post_init__(self) -> None:
        for name in ("max_tool_turns", "max_calls_per_turn"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError("budżet musi być liczbą całkowitą >= 1")


D020 = Budget(max_tool_turns=4, max_calls_per_turn=8)


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str  # surowy JSON od modelu; parsuje program


@dataclass(frozen=True)
class AssistantTurn:
    content: str | None
    tool_calls: list[ToolCall]
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    finish_reason: str | None = None  # np. "length": model ucięty limitem tokenów
    timings: dict[str, Any] | None = None  # surowe `timings` z llama.cpp (prefill, dekodowanie)


class Policy(Protocol):
    def __call__(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        tool_choice: ToolChoice,
    ) -> AssistantTurn:
        """Jedna wypowiedź modelu. Błąd modelu (np. serwer nie odpowiada) zgłasza wyjątek.

        `tool_choice`: "auto" w turach z narzędziami, `FINISH_CHOICE` w kroku tylko-odpowiedź.
        Lista `tools` jest zawsze ta sama (D-034), żeby nie zmieniać prefiksu promptu.
        """
        ...


class PolicyError(Exception):
    """Model nie dał odpowiedzi (awaria serwera, zły format). Epizod kończy się `failed`."""


class MalformedReply(PolicyError):
    """Model odpowiedział, ale wywołania narzędzia nie da się odczytać (np. zły JSON).

    To błąd modelu w jednej turze, a nie awaria serwera: tura przepada (zużywa budżet),
    model dostaje komunikat i gra dalej (D-035). W kroku tylko-odpowiedź kończy epizod.
    """


@dataclass
class CallLog:
    name: str
    arguments: str
    status: str  # ok | error | duplicate | malformed | rejected_budget | ignored_with_finish
    detail: str = ""
    result_chars: int = 0
    truncated: bool = False


@dataclass
class TurnLog:
    index: int  # od 1
    phase: str  # tools | answer
    seconds_model: float
    seconds_tools: float
    calls: list[CallLog] = field(default_factory=list)
    files_seen: list[str] = field(default_factory=list)  # pliki w wynikach narzędzi tej tury
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    finish_reason: str | None = None
    timings: dict[str, Any] | None = None
    content: str | None = None  # tekst modelu poza wywołaniami (np. odpowiedź ucięta limitem)


@dataclass
class Episode:
    status: str  # ok | failed
    reason: str | None
    locations: list[Location]
    rejected: list[dict[str, Any]]
    turns: list[TurnLog]
    answer_lines_seen: int  # linie odpowiedzi, które model widział w wynikach narzędzi (D-015)
    answer_lines_total: int
    messages: list[dict[str, Any]]
    reason_code: str | None = None

    @property
    def tool_turns(self) -> int:
        """Tury, które zużyły budżet narzędzi (także tura bez żadnego wywołania)."""
        return sum(
            t.phase == "tools" and not any(c.name == FINISH for c in t.calls) for t in self.turns
        )

    @property
    def budget_violations(self) -> int:
        return sum(c.status == "rejected_budget" for t in self.turns for c in t.calls)


_READ_ROW = re.compile(r"^(\d+): ", re.MULTILINE)
_GREP_ROW = re.compile(r"^(.+?):(\d+):", re.MULTILINE)


class SeenLines:
    """Co model zobaczył w wynikach narzędzi: pliki (także z glob) i konkretne linie.

    Jedyna definicja tego pojęcia; korzysta z niej też `train.migrate_seen`.
    """

    def __init__(self) -> None:
        self.lines: dict[str, set[int]] = {}

    def record(self, name: str, result: ToolResult) -> set[str]:
        files: set[str] = set()
        if name == "read":
            if result.resolved_path is None:
                raise ToolError("brak rozwiązanej ścieżki dla wyniku read")
            path = result.resolved_path
            numbers = {int(m.group(1)) for m in _READ_ROW.finditer(result.text)}
            self.lines.setdefault(path, set()).update(numbers)
            files.add(path)
        elif name == "grep":
            for m in _GREP_ROW.finditer(result.text):
                self.lines.setdefault(m.group(1), set()).add(int(m.group(2)))
                files.add(m.group(1))
        elif name == "glob":
            files.update(p for p in result.text.split("\n") if p and not p.startswith("["))
        return files

    def count(self, locations: list[Location]) -> tuple[int, int]:
        """(widziane, wszystkie) linie odpowiedzi; powtórzone zakresy liczą się raz."""
        answer = answer_lines(locations)
        return sum(line in self.lines.get(path, ()) for path, line in answer), len(answer)


def answer_lines(locations: list[Location]) -> set[tuple[str, int]]:
    return {
        (loc.path, line) for loc in locations for line in range(loc.start_line, loc.end_line + 1)
    }


_ARGS: dict[str, dict[str, type | tuple[type, ...]]] = {
    "grep": {"pattern": str, "path": str, "ignore_case": bool, "glob": str},
    "glob": {"pattern": str},
    "read": {"path": str, "start_line": int, "end_line": int},
}
REQUIRED_ARGS = {"grep": {"pattern"}, "glob": {"pattern"}, "read": {"path"}}


def _parse_args(name: str, raw: str) -> dict[str, Any]:
    try:
        args = json.loads(raw) if raw.strip() else {}
    except json.JSONDecodeError as exc:
        raise ToolError(f"argumenty nie są poprawnym JSON: {exc.msg}") from None
    if not isinstance(args, dict):
        raise ToolError("argumenty muszą być obiektem JSON")
    spec = _ARGS[name]
    unknown = sorted(set(args) - set(spec))
    missing = sorted(REQUIRED_ARGS[name] - set(args))
    if unknown or missing:
        raise ToolError(f"złe argumenty {name}: brak {missing}, nieznane {unknown}")
    for key, value in args.items():
        expected = spec[key]
        if expected is int and isinstance(value, bool):
            raise ToolError(f"{key} musi być liczbą całkowitą")
        if not isinstance(value, expected):
            raise ToolError(f"{key} ma zły typ")
    return args


def _run_tool(tools: RepoTools, name: str, args: dict[str, Any]) -> ToolResult:
    if name == "grep":
        return tools.grep(
            args["pattern"],
            args.get("path", "."),
            ignore_case=args.get("ignore_case", False),
            file_glob=args.get("glob"),
        )
    if name == "glob":
        return tools.glob(args["pattern"])
    return tools.read(args["path"], args.get("start_line", 1), args.get("end_line"))


def _render(result: ToolResult) -> str:
    text = result.text or "(brak wyników)"
    if result.truncated:
        text += f"\n[ucięto: pominięto {result.omitted} pozycji; zawęź zapytanie]"
    return text


def _finish_answer(raw: str) -> list[Any]:
    try:
        args = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ToolError(f"argumenty finish nie są poprawnym JSON: {exc.msg}") from None
    if not isinstance(args, dict) or set(args) != {"locations"}:
        raise ToolError("finish przyjmuje dokładnie jeden argument: locations")
    if not isinstance(args["locations"], list):
        raise ToolError("locations musi być listą")
    if len(args["locations"]) > MAX_LOCATIONS:
        # D-041: schemat ma maxItems; dłuższa lista znaczy, że gramatyka go nie wymusiła.
        raise ToolError(f"locations ma {len(args['locations'])} pozycji, limit {MAX_LOCATIONS}")
    return args["locations"]


def run_episode(
    policy: Policy,
    tools: RepoTools,
    problem_statement: str,
    budget: Budget,
    path_example: str | None = None,
) -> Episode:
    """`path_example`: przykład ścieżki w prompcie (badanie D-042); domyślnie bez (D-041)."""
    specs = tool_specs(path_example)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt(path_example)},
        {"role": "user", "content": user_prompt(problem_statement, budget, tools.top_level())},
    ]
    turns: list[TurnLog] = []
    seen = SeenLines()
    tool_turns_used = 0
    done_calls: dict[tuple[str, str], int] = {}  # udane wywołanie -> tura, w której było

    def finish(status: str, reason: str | None, raw: list[Any] | None) -> Episode:
        checked = validate_answer(raw or [], tools)
        locations = checked.locations
        reason_code: str | None = None
        if status == "ok" and not locations:
            status, reason, reason_code = (
                "failed",
                "odpowiedź bez poprawnych pozycji",
                NO_VALID_LOCATIONS,
            )
        lines_seen, lines_total = seen.count(locations)
        return Episode(
            status=status,
            reason=reason,
            locations=locations,
            rejected=[{"index": r.index, "reason": r.reason} for r in checked.rejected],
            turns=turns,
            answer_lines_seen=lines_seen,
            answer_lines_total=lines_total,
            messages=messages,
            reason_code=reason_code,
        )

    while True:
        answer_phase = tool_turns_used >= budget.max_tool_turns
        started = time.perf_counter()
        try:
            reply = policy(messages, specs, FINISH_CHOICE if answer_phase else "auto")
        except MalformedReply as exc:
            log = TurnLog(
                len(turns) + 1,
                "answer" if answer_phase else "tools",
                time.perf_counter() - started,
                0.0,
            )
            log.calls.append(CallLog("?", "", "malformed", str(exc)))
            turns.append(log)
            if answer_phase:
                return finish("failed", f"nieczytelne wywołanie finish: {exc}", None)
            tool_turns_used += 1
            note = budget_note(budget.max_tool_turns - tool_turns_used)
            messages.append(
                {
                    "role": "user",
                    "content": "Your previous reply contained a malformed tool call "
                    f"(arguments must be valid JSON). {note}",
                }
            )
            continue
        except PolicyError as exc:
            turns.append(TurnLog(len(turns) + 1, "answer" if answer_phase else "tools", 0.0, 0.0))
            return finish("failed", f"błąd modelu: {exc}", None)
        log = TurnLog(
            index=len(turns) + 1,
            phase="answer" if answer_phase else "tools",
            seconds_model=time.perf_counter() - started,
            seconds_tools=0.0,
            prompt_tokens=reply.prompt_tokens,
            completion_tokens=reply.completion_tokens,
            finish_reason=reply.finish_reason,
            timings=reply.timings,
            content=reply.content,
        )
        turns.append(log)
        messages.append(_assistant_message(reply))

        finish_calls = [c for c in reply.tool_calls if c.name == FINISH]
        if finish_calls:
            for c in reply.tool_calls:
                if c is not finish_calls[0]:
                    log.calls.append(CallLog(c.name, c.arguments, "ignored_with_finish"))
            call = finish_calls[0]
            try:
                raw = _finish_answer(call.arguments)
            except ToolError as exc:
                log.calls.append(CallLog(FINISH, call.arguments, "error", str(exc)))
                return finish("failed", f"zła odpowiedź finish: {exc}", None)
            log.calls.append(CallLog(FINISH, call.arguments, "ok"))
            return finish("ok", None, raw)

        if answer_phase:
            for c in reply.tool_calls:
                log.calls.append(
                    CallLog(c.name, c.arguments, "rejected_budget", "krok tylko-odpowiedź")
                )
            return finish("failed", "brak finish w kroku tylko-odpowiedź", None)

        tool_turns_used += 1
        t0 = time.perf_counter()
        files: set[str] = set()
        for i, call in enumerate(reply.tool_calls):
            if i >= budget.max_calls_per_turn:
                detail = f"limit {budget.max_calls_per_turn} wywołań na turę (D-020)"
                log.calls.append(CallLog(call.name, call.arguments, "rejected_budget", detail))
                content = f"Odrzucone: {detail}."
            elif call.name not in _SEARCH_TOOLS:
                log.calls.append(CallLog(call.name, call.arguments, "error", "nieznane narzędzie"))
                content = f"{TOOL_ERROR_PREFIX}nieznane narzędzie {call.name!r}."
            else:
                try:
                    args = _parse_args(call.name, call.arguments)
                    key = (call.name, json.dumps(args, sort_keys=True))
                    if key in done_calls:
                        # Ten sam wynik już jest w historii: nie powtarzamy go (D-035).
                        earlier = done_calls[key]
                        log.calls.append(CallLog(call.name, call.arguments, "duplicate"))
                        content = (
                            f"{SAME_CALL_PREFIX} {earlier}; the result is unchanged (see above)."
                        )
                        messages.append(
                            {"role": "tool", "tool_call_id": call.id, "content": content}
                        )
                        continue
                    result = _run_tool(tools, call.name, args)
                except ToolError as exc:
                    log.calls.append(CallLog(call.name, call.arguments, "error", str(exc)))
                    content = f"{TOOL_ERROR_PREFIX}{exc}"
                else:
                    done_calls[key] = log.index
                    files |= seen.record(call.name, result)
                    content = _render(result)
                    log.calls.append(
                        CallLog(
                            call.name,
                            call.arguments,
                            "ok",
                            result_chars=len(content),
                            truncated=result.truncated,
                        )
                    )
            messages.append({"role": "tool", "tool_call_id": call.id, "content": content})
        log.seconds_tools = time.perf_counter() - t0
        log.files_seen = sorted(files)
        note = budget_note(budget.max_tool_turns - tool_turns_used)
        if not reply.tool_calls:
            note = "Nie wywołano żadnego narzędzia; tura się liczy. " + note
        messages.append({"role": "user", "content": note})


def _assistant_message(reply: AssistantTurn) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": reply.content or ""}
    if reply.tool_calls:
        message["tool_calls"] = [
            {
                "id": c.id,
                "type": "function",
                "function": {"name": c.name, "arguments": _history_arguments(c.arguments)},
            }
            for c in reply.tool_calls
        ]
    return message


def _history_arguments(raw: str) -> str:
    """Argumenty do historii: tylko poprawny obiekt JSON, inaczej "{}" (D-035).

    Serwer przy każdej turze parsuje argumenty z historii. Ucięty JSON (model przerwany
    limitem tokenów) psułby wszystkie kolejne tury. Surowy tekst zostaje w `CallLog`,
    a model dostaje komunikat o błędzie argumentów w wyniku tego wywołania.
    """
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return "{}"
    return raw if isinstance(parsed, dict) else "{}"


def episode_record(episode: Episode) -> dict[str, Any]:
    """Rekord pliku odpowiedzi (format `harness.score`) z przebiegiem dla miar D-014."""
    return {
        "status": episode.status,
        "reason": episode.reason,
        "locations": [[x.path, x.start_line, x.end_line] for x in episode.locations],
        "rejected": episode.rejected,
        "seconds": round(sum(t.seconds_model + t.seconds_tools for t in episode.turns), 3),
        "trace": {
            "tool_turns": episode.tool_turns,
            "budget_violations": episode.budget_violations,
            "answer_lines_seen": episode.answer_lines_seen,
            "answer_lines_total": episode.answer_lines_total,
            "turns": [
                {
                    "index": t.index,
                    "phase": t.phase,
                    "seconds_model": round(t.seconds_model, 3),
                    "seconds_tools": round(t.seconds_tools, 3),
                    "prompt_tokens": t.prompt_tokens,
                    "completion_tokens": t.completion_tokens,
                    "finish_reason": t.finish_reason,
                    "timings": t.timings,
                    "content": t.content,
                    "files_seen": t.files_seen,
                    "calls": [
                        {
                            "name": c.name,
                            "arguments": c.arguments,
                            "status": c.status,
                            "detail": c.detail,
                            "result_chars": c.result_chars,
                            "truncated": c.truncated,
                        }
                        for c in t.calls
                    ],
                }
                for t in episode.turns
            ],
        },
    }
