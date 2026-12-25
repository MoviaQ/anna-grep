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
from pathlib import PurePosixPath

from anna_grep.answer import Location
from anna_grep.harness.exclusions import DOC_DIRS, TEST_DIRS, exclusion_reason
from anna_grep.harness.regions import RegionError, find_spans
from anna_grep.limits import MAX_FILES
from anna_grep.tools import CODE_SUFFIXES, RepoTools, ToolError

MAX_TERMS = 30
MAX_REGIONS_PER_FILE = 3
CONTEXT = 3
NON_PYTHON_CONTEXT = 10

_CODE_GLOBS = tuple(f"*{suffix}" for suffix in sorted(CODE_SUFFIXES))
_MULTILANG_TEST_DIRS = frozenset(TEST_DIRS | {"__tests__"})
_MULTILANG_TEST_STEM_SUFFIXES = ("_test", "_spec", ".test", ".spec", "Tests")

_CODE_BLOCK = re.compile(r"```.*?```", re.DOTALL)
_CODE_SPAN = re.compile(r"`([^`\n]+)`")
_TRACEBACK = re.compile(r'File "[^"]+", line \d+, in (\w+)')
_JS_TRACEBACK = re.compile(r"^\s*at\s+(?:async\s+)?([A-Za-z_$][A-Za-z0-9_$.]*)\s+\(", re.MULTILINE)
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*")
_GREP_ROW = re.compile(r"^(.+?):(\d+):")
_STOP = (
    set(keyword.kwlist)
    | set(dir(builtins))
    | {"self", "cls", "args", "kwargs", "python", "py", "File", "line", "Traceback", "Error"}
)
_MULTILANG_STOP = _STOP | {
    "async",
    "await",
    "boolean",
    "const",
    "default",
    "export",
    "final",
    "func",
    "function",
    "impl",
    "interface",
    "let",
    "null",
    "number",
    "override",
    "package",
    "private",
    "protected",
    "public",
    "readonly",
    "static",
    "string",
    "struct",
    "undefined",
    "var",
    "void",
}


@dataclass
class RgResult:
    locations: list[Location]
    terms: list[str]
    dropped_terms: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _looks_like_code(word: str) -> bool:
    return "_" in word or any(c.isupper() for c in word[1:])


def extract_terms(text: str, *, multilang: bool = False) -> list[str]:
    code_parts = _CODE_BLOCK.findall(text) + _CODE_SPAN.findall(text)
    code_words = {w for part in code_parts for w in _IDENT.findall(part)}
    code_words |= set(_TRACEBACK.findall(text))
    if multilang:
        for trace_name in _JS_TRACEBACK.findall(text):
            code_words.update(trace_name.split("."))
    stop = _MULTILANG_STOP if multilang else _STOP
    ordered: list[str] = []
    seen: set[str] = set()
    for match in _IDENT.finditer(text):
        dotted = match.group(0)
        for word in dotted.split("."):
            if word in seen or len(word) < 3 or word in stop:
                continue
            if dotted in code_words or word in code_words or _looks_like_code(word):
                seen.add(word)
                ordered.append(word)
    return ordered[:MAX_TERMS]


def _candidate(path: str, *, multilang: bool = False) -> bool:
    if not multilang:
        return exclusion_reason(path) is None
    p = PurePosixPath(path)
    if p.suffix not in CODE_SUFFIXES:
        return False
    dirs = [part.casefold() for part in p.parts[:-1]]
    if DOC_DIRS.intersection(dirs):
        return False
    if p.suffix == ".py":
        return exclusion_reason(path) is None
    if _MULTILANG_TEST_DIRS.intersection(dirs):
        return False
    return not (p.name.startswith("test_") or p.stem.endswith(_MULTILANG_TEST_STEM_SUFFIXES))


def _hits(tools: RepoTools, term: str, *, multilang: bool = False) -> dict[str, set[int]] | None:
    """Trafienia nazwy w plikach kandydujących; None, gdy nazwa jest zbyt ogólna."""
    pattern = rf"\b{re.escape(term)}\b"
    if multilang:
        result = tools.grep(pattern, file_globs=_CODE_GLOBS)
    else:
        result = tools.grep(pattern, file_glob="*.py")
    if result.truncated:
        return None
    out: dict[str, set[int]] = {}
    for row in result.text.split("\n") if result.text else []:
        match = _GREP_ROW.match(row)
        if match is None:
            raise ToolError(f"nieczytelny wiersz wyniku grep: {row[:200]!r}")
        path, line = match.group(1), int(match.group(2))
        if _candidate(path, multilang=multilang):
            out.setdefault(path, set()).add(line)
    return out


def _merge_windows(
    lines: dict[int, set[str]], file_len: int, context: int
) -> dict[tuple[int, int], set[str]]:
    merged: dict[tuple[int, int], set[str]] = {}
    current_start: int | None = None
    current_end = 0
    current_terms: set[str] = set()
    for line in sorted(lines):
        start = max(1, line - context)
        end = min(file_len, line + context)
        if current_start is None:
            current_start, current_end, current_terms = start, end, set(lines[line])
        elif start <= current_end + 1:
            current_end = max(current_end, end)
            current_terms.update(lines[line])
        else:
            merged[(current_start, current_end)] = current_terms
            current_start, current_end, current_terms = start, end, set(lines[line])
    if current_start is not None:
        merged[(current_start, current_end)] = current_terms
    return merged


def _regions(
    tools: RepoTools,
    path: str,
    lines: dict[int, set[str]],
    weight: dict[str, float],
    notes: list[str],
    *,
    multilang: bool = False,
) -> list[tuple[int, int]]:
    """Regiony (start, end) pliku, od najlepszego."""
    file_lines = tools.read_lines(path)
    n = len(file_lines)
    if multilang and not path.endswith(".py"):
        scored = _merge_windows(lines, n, NON_PYTHON_CONTEXT)
    else:
        try:
            source = "\n".join(file_lines) + "\n"
            functions = [s for s in find_spans(source) if s.kind == "function"]
        except RegionError as exc:
            notes.append(f"{path}: brak funkcji z ast ({exc}), regiony to okna ±{CONTEXT}")
            functions = []
        scored = {}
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


def run_rg_baseline(
    tools: RepoTools, problem_statement: str, *, multilang: bool = False
) -> RgResult:
    terms = extract_terms(problem_statement, multilang=multilang)
    result = RgResult(locations=[], terms=terms)
    if not terms:
        return result
    glob_pattern = "**/*" if multilang else "**/*.py"
    candidates = [
        p
        for p in tools.glob(glob_pattern).text.split("\n")
        if p and _candidate(p, multilang=multilang)
    ]
    n_files = len(candidates)
    hits: dict[str, dict[str, set[int]]] = {}
    for term in terms:
        found = _hits(tools, term, multilang=multilang)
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
            regions = _regions(
                tools, path, file_lines[path], weight, result.notes, multilang=multilang
            )
        except ToolError as exc:
            result.notes.append(f"pominięto {path}: {exc}")
            continue
        per_file.append([Location(path, s, e) for s, e in regions[:MAX_REGIONS_PER_FILE]])
    for rank in range(MAX_REGIONS_PER_FILE):
        for locations in per_file:
            if rank < len(locations):
                result.locations.append(locations[rank])
    return result
