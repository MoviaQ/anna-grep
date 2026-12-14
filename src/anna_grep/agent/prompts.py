"""Prompt systemowy i schematy narzędzi agenta.

Po angielsku, bo zgłoszenia w SWE-bench i kod są po angielsku, a małe modele bazowe działają
w nim najlepiej. Opis narzędzi deklaruje skutki ("read-only, idempotent, no side effects"),
bo małe modele źle rozumieją skutki narzędzi (synteza 2026-12-07, §1.5). Ta deklaracja to
informacja dla modelu, a nie zabezpieczenie: zabezpieczeniem jest `RepoTools` (D-016).

Tekst promptu jest stały i nie zależy od zadania; zmienna część (opis zgłoszenia) idzie
w pierwszej wiadomości użytkownika. Dzięki temu prefiks jest wspólny dla wszystkich zadań.
Wyjątek to badanie D-042: wariant `repo` wstawia do promptu i opisów `path` przykład
z danego repozytorium, więc prefiks jest wspólny tylko dla zadań z tym samym przykładem.
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from anna_grep.agent.loop import Budget
    from anna_grep.tools import RepoTools

_SYSTEM_PROMPT = """\
You are a code localization agent. Given an issue report and a repository checked out at the \
commit where the issue exists, find the files and line ranges a developer must read to fix it. \
You do not write the fix.

Tools are read-only, idempotent and have no side effects. Paths are relative to the repository \
root{example}; the root itself is `.`. Use several tool calls in one turn when they are \
independent.

When done, call `finish` with `locations`: a list of at most 10 {{"path", "start_line", \
"end_line"}} objects (1-based, inclusive), most important first. Prefer precise ranges (the \
function or statement to change) over whole files. Only report ranges you have seen in tool \
results. Do not include tests or documentation.\
"""

# D-042: przykład ścieżki usunięty w D-041 i sprawdzany w trzech wariantach.
PATH_EXAMPLE_MODES = ("none", "fixed", "repo")
FIXED_PATH_EXAMPLE = "src/app.py"


class PathExampleError(Exception):
    pass


def path_example(mode: str, tools: RepoTools) -> str | None:
    """Przykład ścieżki dla wariantu D-042: brak, stały albo pierwszy plik `.py` z listy
    katalogu głównego, którą widzi model. Bez takiego pliku wariant `repo` odmawia, zamiast
    po cichu przejść na wariant bez przykładu.
    """
    if mode == "none":
        return None
    if mode == "fixed":
        return FIXED_PATH_EXAMPLE
    if mode == "repo":
        for entry in tools.top_level_entries():
            if entry.endswith(".py"):  # katalogi mają `/` na końcu
                return entry
        raise PathExampleError(f"brak pliku .py w katalogu głównym {tools.root}")
    raise PathExampleError(f"nieznany wariant przykładu ścieżki: {mode!r}")


def system_prompt(example: str | None) -> str:
    return _SYSTEM_PROMPT.format(example=f", e.g. `{example}`" if example else "")


SYSTEM_PROMPT = system_prompt(None)


def user_prompt(problem_statement: str, budget: Budget, top_level: str) -> str:
    """Pierwsza wiadomość: budżet, wpisy katalogu głównego repozytorium (D-035) i zgłoszenie.

    Wpisy idą pod zwykłym nagłówkiem, nie w znaczniku: model brał nazwę znacznika
    `<repository_root>` za ścieżkę (22 wywołania w przebiegu z D-038).
    """
    return (
        f"Budget: at most {budget.max_tool_turns} turns with tool calls and at most "
        f"{budget.max_calls_per_turn} calls per turn. After that you can only call `finish`.\n\n"
        f"Top-level entries of the repository:\n{top_level}\n\n"
        f"<issue>\n{problem_statement.strip()}\n</issue>"
    )


def budget_note(remaining_turns: int) -> str:
    if remaining_turns > 0:
        return f"Turns with tools left: {remaining_turns}."
    return "No tool turns left. Call `finish` now."


def _function(name: str, description: str, properties: dict[str, Any], required: list[str]):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }


MAX_LOCATIONS = 10


def _path_descriptions(example: str | None) -> tuple[str, str]:
    """Opisy `path` dla `grep` i `read`; z przykładem w brzmieniu sprzed D-041."""
    if example is None:
        return (
            "File or directory, relative to the repository root; `.` is the root. Default: `.`.",
            "File, relative to the repository root.",
        )
    return (
        f"File or directory, relative, e.g. `{example}`; use `.` for the root. Default: `.`.",
        f"File, relative, e.g. `{example}`.",
    )


def tool_specs(example: str | None) -> list[dict[str, Any]]:
    """Schematy narzędzi; nowa kopia przy każdym wywołaniu."""
    grep_path, read_path = _path_descriptions(example)
    specs = copy.deepcopy(_TOOL_SPECS)
    by_name = {t["function"]["name"]: t["function"]["parameters"]["properties"] for t in specs}
    by_name["grep"]["path"]["description"] = grep_path
    by_name["read"]["path"]["description"] = read_path
    return specs


_TOOL_SPECS: list[dict[str, Any]] = [
    _function(
        "grep",
        "Search file contents with a regular expression (ripgrep syntax). Returns "
        "`path:line:text` rows. Read-only, idempotent, no side effects.",
        {
            "pattern": {"type": "string", "description": "Regular expression."},
            "path": {
                "type": "string",
                "description": "",  # tool_specs()
            },
            "ignore_case": {"type": "boolean"},
            "glob": {"type": "string", "description": "File name filter, e.g. *.py"},
        },
        ["pattern"],
    ),
    _function(
        "glob",
        "List files matching a glob pattern, e.g. `src/**/*.py`. Read-only, idempotent, "
        "no side effects.",
        {"pattern": {"type": "string"}},
        ["pattern"],
    ),
    _function(
        "read",
        "Read lines of a file, prefixed with line numbers. Read-only, idempotent, no side effects.",
        {
            "path": {"type": "string", "description": ""},  # tool_specs()
            "start_line": {"type": "integer", "minimum": 1},
            "end_line": {"type": "integer", "minimum": 1},
        },
        ["path"],
    ),
    _function(
        "finish",
        "Submit the final answer and end the search.",
        {
            "locations": {
                "type": "array",
                # D-041: gramatyka llama.cpp zamyka listę po 10 pozycjach; bez tego małe modele
                # pisały listę do limitu tokenów i ucięta odpowiedź przepadała w całości.
                "maxItems": MAX_LOCATIONS,
                "items": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "start_line": {"type": "integer", "minimum": 1},
                        "end_line": {"type": "integer", "minimum": 1},
                    },
                    "required": ["path", "start_line", "end_line"],
                    "additionalProperties": False,
                },
            }
        },
        ["locations"],
    ),
]

TOOL_SPECS = tool_specs(None)
