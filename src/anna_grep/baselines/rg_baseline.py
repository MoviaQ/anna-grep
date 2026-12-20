"""Baseline „sam rg” (D-022): deterministyczne wyszukiwanie bez modelu.

Ramię porównania, które odpowiada na pytanie: ile daje samo wyszukiwanie tekstowe po
nazwach z opisu zadania? Używa tych samych narzędzi co agenci (`RepoTools`, D-016).

Algorytm (stały, bez strojenia na wynikach):
1. Z opisu zgłoszenia bierzemy nazwy wyglądające jak kod: identyfikatory z `_` albo z wielką
   literą w środku, wszystko z bloków i fragmentów kodu w backtickach oraz nazwy funkcji
   z tracebacków. Nazwy z kropkami dzielimy na części. Odrzucamy słowa kluczowe, nazwy
   wbudowane i nazwy krótsze niż 3 znaki. Najwyżej `MAX_TERMS` nazw, w kolejności wystąpienia.
2. Każdą nazwę szukamy jako całe słowo w plikach `.py`, pomijając testy i dokumentację
   (te same reguły co we wzorcu, `harness.exclusions.exclusion_reason`). Nazwa, która trafia
   więcej niż `RG_MAX_MATCHES` razy, jest odrzucana jako zbyt ogólna i zapisywana w
   `dropped_terms`.
3. Plik dostaje sumę wag trafionych nazw, waga = log(1 + N / df), gdzie N to liczba plików
   kandydujących, a df to liczba plików z daną nazwą (rzadkie nazwy ważą więcej).
4. Dla `MAX_FILES` najlepszych plików regionem trafienia jest najmniejsza funkcja, w której
   leży linia; poza funkcjami sama linia z otoczeniem `CONTEXT` linii. Region dostaje sumę wag
   nazw, które w nim trafiły. Odpowiedź: najpierw najlepszy region każdego pliku (w kolejności
   plików), potem drugi itd., najwyżej `MAX_REGIONS_PER_FILE` na plik.
"""

from __future__ import annotations

import builtins
import keyword
import math
import re
from dataclasses import dataclass, field

from anna_grep.answer import Location
from anna_grep.harness.exclusions import exclusion_reason
from anna_grep.harness.regions import RegionError, find_spans
from anna_grep.limits import MAX_FILES
from anna_grep.tools import RepoTools, ToolError

MAX_TERMS = 30
MAX_REGIONS_PER_FILE = 3
CONTEXT = 3

_CODE_BLOCK = re.compile(r"```.*?```", re.DOTALL)
_CODE_SPAN = re.compile(r"`([^`\n]+)`")
_TRACEBACK = re.compile(r'File "[^"]+", line \d+, in (\w+)')
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*")
_GREP_ROW = re.compile(r"^(.+?):(\d+):")
_STOP = (
    set(keyword.kwlist)
    | set(dir(builtins))
    | {"self", "cls", "args", "kwargs", "python", "py", "File", "line", "Traceback", "Error"}
)


@dataclass
class RgResult:
    locations: list[Location]
    terms: list[str]
    dropped_terms: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)  # pominięte pliki i powody


def _looks_like_code(word: str) -> bool:
    return "_" in word or any(c.isupper() for c in word[1:])


def extract_terms(text: str) -> list[str]:
    code_parts = _CODE_BLOCK.findall(text) + _CODE_SPAN.findall(text)
    code_words = {w for part in code_parts for w in _IDENT.findall(part)}
    code_words |= set(_TRACEBACK.findall(text))
    ordered: list[str] = []
    seen: set[str] = set()
    for match in _IDENT.finditer(text):
        dotted = match.group(0)
        for word in dotted.split("."):
            if word in seen or len(word) < 3 or word in _STOP:
                continue
            if dotted in code_words or word in code_words or _looks_like_code(word):
                seen.add(word)
                ordered.append(word)
    return ordered[:MAX_TERMS]


def _candidate(path: str) -> bool:
    return exclusion_reason(path) is None


def _hits(tools: RepoTools, term: str) -> dict[str, set[int]] | None:
    """Trafienia nazwy w plikach kandydujących; None, gdy nazwa jest zbyt ogólna."""
    result = tools.grep(rf"\b{re.escape(term)}\b", file_glob="*.py")
    if result.truncated:
        return None
    out: dict[str, set[int]] = {}
    for row in result.text.split("\n") if result.text else []:
        match = _GREP_ROW.match(row)
        if match is None:
            raise ToolError(f"nieczytelny wiersz wyniku grep: {row[:200]!r}")
        path, line = match.group(1), int(match.group(2))
        if _candidate(path):
            out.setdefault(path, set()).add(line)
    return out


def _regions(
    tools: RepoTools,
    path: str,
    lines: dict[int, set[str]],
    weight: dict[str, float],
    notes: list[str],
) -> list[tuple[int, int]]:
    """Regiony (start, end) pliku, od najlepszego."""
    file_lines = tools.read_lines(path)
    n = len(file_lines)
    try:
        functions = [s for s in find_spans("\n".join(file_lines) + "\n") if s.kind == "function"]
    except RegionError as exc:
        # Bez `ast` nie ma funkcji: regionami są okna wokół trafień. Zapisujemy to jawnie.
        notes.append(f"{path}: brak funkcji z ast ({exc}), regiony to okna ±{CONTEXT}")
        functions = []
    scored: dict[tuple[int, int], set[str]] = {}
    for line, terms in lines.items():
        inside = [f for f in functions if f.contains(line)]
        if inside:
            best = min(inside, key=lambda f: f.size)
            key = (best.start, best.end)
        else:
            key = (max(1, line - CONTEXT), min(n, line + CONTEXT))
        scored.setdefault(key, set()).update(terms)
    ranked = sorted(scored.items(), key=lambda kv: (-sum(weight[t] for t in kv[1]), kv[0]))
    return [key for key, _ in ranked]


def run_rg_baseline(tools: RepoTools, problem_statement: str) -> RgResult:
    terms = extract_terms(problem_statement)
    result = RgResult(locations=[], terms=terms)
    if not terms:
        return result
    candidates = [p for p in tools.glob("**/*.py").text.split("\n") if p and _candidate(p)]
    n_files = len(candidates)
    hits: dict[str, dict[str, set[int]]] = {}
    for term in terms:
        found = _hits(tools, term)
        if found is None:
            result.dropped_terms.append(term)
        elif found:
            hits[term] = found
    if not hits or n_files == 0:
        return result
    weight = {t: math.log(1 + n_files / len(files)) for t, files in hits.items()}
    file_score: dict[str, float] = {}
    file_lines: dict[str, dict[int, set[str]]] = {}
    for term, files in hits.items():
        for path, lines in files.items():
            file_score[path] = file_score.get(path, 0.0) + weight[term]
            for line in lines:
                file_lines.setdefault(path, {}).setdefault(line, set()).add(term)
    top = sorted(file_score, key=lambda p: (-file_score[p], p))[:MAX_FILES]
    per_file: list[list[Location]] = []
    for path in top:
        try:
            regions = _regions(tools, path, file_lines[path], weight, result.notes)
        except ToolError as exc:
            result.notes.append(f"pominięto {path}: {exc}")
            continue
        per_file.append([Location(path, s, e) for s, e in regions[:MAX_REGIONS_PER_FILE]])
    for rank in range(MAX_REGIONS_PER_FILE):
        for locations in per_file:
            if rank < len(locations):
                result.locations.append(locations[rank])
    return result
