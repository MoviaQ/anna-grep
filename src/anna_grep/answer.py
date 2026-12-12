"""Odpowiedź agenta: lista `{path, start_line, end_line}` od najważniejszej pozycji (D-013).

Walidację robi program, nie model. Błędna pozycja jest odrzucana i zapisywana jako błąd;
nie poprawiamy jej po cichu (np. nie przycinamy `end_line` do długości pliku).
Ucięcie do limitu (D-029) jest jawne (D-015).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from anna_grep.tools import RepoTools, ToolError

_KEYS = frozenset({"path", "start_line", "end_line"})


@dataclass(frozen=True)
class Location:
    path: str  # ścieżka względna, POSIX, znormalizowana przez realpath w repozytorium
    start_line: int  # od 1, domknięty
    end_line: int  # domknięty

    @property
    def n_lines(self) -> int:
        return self.end_line - self.start_line + 1


@dataclass(frozen=True)
class Rejected:
    index: int  # pozycja w surowej odpowiedzi modelu
    item: object
    reason: str


@dataclass(frozen=True)
class ValidatedAnswer:
    locations: list[Location]
    rejected: list[Rejected] = field(default_factory=list)


@dataclass(frozen=True)
class TruncatedAnswer:
    locations: list[Location]
    truncated: bool
    omitted_lines: int  # linie odpowiedzi (liczone po zakresach), które nie weszły


def validate_answer(raw: object, tools: RepoTools) -> ValidatedAnswer:
    """Sprawdza każdą pozycję: klucze, typy, istnienie pliku w repozytorium, zakres w pliku."""
    if not isinstance(raw, list):
        raise TypeError(f"odpowiedź musi być listą, a jest {type(raw).__name__}")
    accepted: list[Location] = []
    rejected: list[Rejected] = []
    line_counts: dict[str, int] = {}
    for index, item in enumerate(raw):
        try:
            accepted.append(_validate_item(item, tools, line_counts))
        except (ToolError, _InvalidItem) as exc:
            rejected.append(Rejected(index=index, item=item, reason=str(exc)))
    return ValidatedAnswer(locations=accepted, rejected=rejected)


class _InvalidItem(Exception):
    pass


def _validate_item(item: object, tools: RepoTools, line_counts: dict[str, int]) -> Location:
    if not isinstance(item, dict):
        raise _InvalidItem("pozycja musi być obiektem")
    keys = set(item)
    if keys != _KEYS:
        missing = sorted(_KEYS - keys)
        extra = sorted(str(k) for k in keys - _KEYS)
        raise _InvalidItem(f"złe klucze: brak {missing}, nadmiarowe {extra}")
    path, start, end = item["path"], item["start_line"], item["end_line"]
    if not isinstance(path, str):
        raise _InvalidItem("path musi być napisem")
    for name, value in (("start_line", start), ("end_line", end)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise _InvalidItem(f"{name} musi być liczbą całkowitą")
    if start < 1:
        raise _InvalidItem("start_line musi być >= 1")
    if end < start:
        raise _InvalidItem("end_line musi być >= start_line")
    real = tools.resolve(path)
    rel = real.relative_to(tools.root).as_posix()
    if rel not in line_counts:
        line_counts[rel] = len(tools.read_lines(rel))
    n = line_counts[rel]
    if end > n:
        raise _InvalidItem(f"end_line {end} poza plikiem ({n} linii)")
    return Location(path=rel, start_line=start, end_line=end)


def truncate(locations: list[Location], max_files: int, max_lines: int | None) -> TruncatedAnswer:
    """Ucina odpowiedź od końca listy (D-029): najpierw limit plików, potem limit linii.

    - Pozycja z nowym plikiem ponad `max_files` kończy odpowiedź (dalsze pozycje też odpadają,
      bo lista jest uporządkowana od najpewniejszej).
    - Limit linii to budżet czytania głównego agenta: liczymy linie każdego zakresu, także
      powtórzone, bo serwer MCP wkleja kod dla każdej pozycji osobno. Zakres, który nie mieści
      się w całości, jest skracany do pozostałego budżetu, a reszta odpowiedzi odpada.
    - `max_lines=None`: bez limitu linii.
    Ucięcie jest jawne: `truncated` i `omitted_lines` (D-015).
    """
    if max_files < 1 or (max_lines is not None and max_lines < 1):
        raise ValueError("limity muszą być >= 1")
    kept: list[Location] = []
    files: set[str] = set()
    budget = max_lines
    total = sum(loc.n_lines for loc in locations)
    for loc in locations:
        if loc.path not in files and len(files) == max_files:
            break
        if budget is not None and budget == 0:
            break
        if budget is not None and loc.n_lines > budget:
            kept.append(Location(loc.path, loc.start_line, loc.start_line + budget - 1))
            files.add(loc.path)
            budget = 0
            break
        kept.append(loc)
        files.add(loc.path)
        if budget is not None:
            budget -= loc.n_lines
    omitted = total - sum(loc.n_lines for loc in kept)
    return TruncatedAnswer(locations=kept, truncated=omitted > 0, omitted_lines=omitted)
