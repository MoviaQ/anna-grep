"""Wybór przykładu ścieżki do promptu agenta (badanie D-042).

Trzy warianty: `none` bez przykładu (stan po D-041), `fixed` ze stałym `src/app.py` (stan
sprzed D-041) i `repo` z pierwszym plikiem `.py` z listy katalogu głównego, którą widzi model.
Prompt i schematy buduje `anna_grep.agent.prompts`; tu tylko wybieramy przykład.
"""

from __future__ import annotations

from anna_grep.tools import RepoTools

PATH_EXAMPLE_MODES = ("none", "fixed", "repo")
FIXED_PATH_EXAMPLE = "src/app.py"


class UnknownPathExampleMode(ValueError):
    """Błąd programu: wariant spoza `PATH_EXAMPLE_MODES`."""


class PathExampleUnavailable(Exception):
    """Repozytorium nie ma pliku `.py` w katalogu głównym; wariant `repo` nie ma przykładu."""


def repo_path_example(tools: RepoTools) -> str:
    """Pierwszy plik `.py` z listy katalogu głównego. Bez takiego pliku odmowa, zamiast cichego
    przejścia na wariant bez przykładu.
    """
    for entry in tools.top_level_entries():
        if entry.endswith(".py"):  # katalogi mają `/` na końcu
            return entry
    raise PathExampleUnavailable("brak pliku .py w katalogu głównym repozytorium")


def path_example(mode: str, tools: RepoTools) -> str | None:
    if mode == "none":
        return None
    if mode == "fixed":
        return FIXED_PATH_EXAMPLE
    if mode == "repo":
        return repo_path_example(tools)
    raise UnknownPathExampleMode(f"nieznany wariant przykładu ścieżki: {mode!r}")
