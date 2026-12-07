"""Regiony wzorca wokół zmienionych linii, wyznaczane przez `ast` (D-025, D-028).

Region służy do liczenia precyzji linii. Rodzaje jednostek wzorca i ich regiony:

- `function`: jednostka leży w funkcji lub metodzie; region = najmniejsza taka funkcja;
- `class`: w ciele klasy, ale poza metodami; region = najmniejsza instrukcja;
- `module`: na poziomie modułu (importy, stałe); region = najmniejsza instrukcja;
- `boundary`: dopisanie, którego linia przed i linia po leżą w różnych regionach,
  np. nowa funkcja między dwiema istniejącymi; region = same dwie kotwice.

Cała klasa nie jest regionem, bo klasy mają setki i tysiące linii (D-028).
"""

import ast
import re
import warnings
from dataclasses import dataclass
from typing import Literal

UnitKind = Literal["function", "class", "module", "boundary"]
# function/class: definicje; statement: instrukcja poza definicjami (także nagłówek klasy);
# line: linia bez żadnej instrukcji (pusta, komentarz); anchor: kotwica dopisania na granicy.
SpanKind = Literal["function", "class", "statement", "line", "anchor"]


class RegionError(Exception):
    """Pliku nie da się przeanalizować; powód trafia do `line_gold_errors`."""


@dataclass(frozen=True)
class Span:
    start: int  # pierwsza linia, łącznie z dekoratorami
    end: int
    kind: SpanKind
    # function/class: kwalifikowana nazwa, np. "C.m"; statement: typ węzła `ast`, np.
    # "Assign", albo "class_header"; anchor: "before" albo "after"; line: pusty napis.
    name: str

    def contains(self, line: int) -> bool:
        return self.start <= line <= self.end

    @property
    def size(self) -> int:
        return self.end - self.start + 1


def count_lines(source: str | bytes) -> int:
    """Liczba linii tak, jak liczy ją git: separatorem jest tylko znak nowej linii.

    `str.splitlines()` dzieli też na znaki typu \\f albo \\x1c, co przesunęłoby numerację.
    """
    newline = b"\n" if isinstance(source, bytes) else "\n"
    if not source:
        return 0
    return source.count(newline) + (0 if source.endswith(newline) else 1)


def find_spans(source: str | bytes) -> list[Span]:
    """Wszystkie funkcje, klasy i instrukcje w pliku, z zakresami linii.

    Bajty przekazujemy do `ast` bez dekodowania, bo wtedy `ast` sam uwzględnia deklarację
    kodowania z nagłówka pliku (np. `# -*- coding: latin-1 -*-` w starszym kodzie).
    """
    lone_cr = rb"\r(?!\n)" if isinstance(source, bytes) else r"\r(?!\n)"
    if re.search(lone_cr, source):
        # git liczy linie tylko po \n, a `ast` także po samym \r. Numery linii regionów
        # nie zgadzałyby się z numerami z patcha, więc zgłaszamy błąd zamiast złego wyniku.
        raise RegionError("lone_cr: plik zawiera znak \\r bez \\n; numeracja linii niepewna")
    try:
        # Stary kod w repozytoriach generuje SyntaxWarning (np. "\d" w zwykłym napisie).
        # Ostrzeżenia nie zmieniają drzewa składni, a zaśmiecałyby wynik dla 500 zadań.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(source)
    except (SyntaxError, ValueError) as exc:  # ValueError: np. bajt zerowy w pliku
        raise RegionError(f"ast_parse_failed: {exc.__class__.__name__}: {exc}") from exc

    spans: list[Span] = []

    def visit(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                name = f"{prefix}{child.name}"
                start = min([child.lineno] + [d.lineno for d in child.decorator_list])
                end = child.end_lineno or child.lineno
                if isinstance(child, ast.ClassDef):
                    spans.append(Span(start, end, "class", name))
                    # Nagłówek klasy (dekoratory, nazwa, klasy bazowe) to osobna instrukcja,
                    # żeby zmiana listy klas bazowych nie dawała regionu całej klasy.
                    header_end = max(child.lineno, child.body[0].lineno - 1)
                    spans.append(Span(start, header_end, "statement", "class_header"))
                else:
                    spans.append(Span(start, end, "function", name))
                visit(child, f"{name}.")
            else:
                if isinstance(child, ast.stmt):
                    end = child.end_lineno or child.lineno
                    spans.append(Span(child.lineno, end, "statement", type(child).__name__))
                visit(child, prefix)

    visit(tree, "")
    return spans


def _smallest(spans: list[Span], line: int, kind: str) -> Span | None:
    matching = [s for s in spans if s.kind == kind and s.contains(line)]
    return min(matching, key=lambda s: s.size, default=None)


def region_for_line(spans: list[Span], line: int) -> Span | None:
    """Najmniejsza funkcja zawierająca linię; bez funkcji najmniejsza klasa; inaczej None."""
    return _smallest(spans, line, "function") or _smallest(spans, line, "class")


def anchors_for(insert_before: int, n_lines: int) -> tuple[int | None, int | None]:
    """Kotwice dopisania: linia przed i linia po. None na początku albo końcu pliku."""
    before = insert_before - 1 if insert_before > 1 else None
    after = insert_before if insert_before <= n_lines else None
    return before, after


def _statement_region(spans: list[Span], line: int) -> Span:
    # Linia bez instrukcji (pusta albo komentarz) jest regionem sama dla siebie: nie ma
    # mniejszej sensownej jednostki, a większa obniżałaby precyzję bez powodu.
    return _smallest(spans, line, "statement") or Span(line, line, "line", "")


def unit_for_line(spans: list[Span], line: int) -> tuple[UnitKind, Span]:
    """Rodzaj jednostki i region dla zmienionej linii (D-028)."""
    function = _smallest(spans, line, "function")
    if function:
        return "function", function
    kind: UnitKind = "class" if _smallest(spans, line, "class") else "module"
    return kind, _statement_region(spans, line)


def unit_for_insertion(
    spans: list[Span], anchors: tuple[int | None, int | None]
) -> tuple[UnitKind, tuple[Span, ...]]:
    """Rodzaj i regiony dopisania na podstawie regionów obu kotwic (D-028).

    Brak kotwicy (początek albo koniec pliku) to strona modułu. Dzięki temu dopisanie za
    ostatnią funkcją pliku jest granicą, a nie wnętrzem tej funkcji.
    """
    present = [
        (name, a) for name, a in zip(("before", "after"), anchors, strict=True) if a is not None
    ]
    regions = {region_for_line(spans, a) if a is not None else None for a in anchors}
    if len(regions) != 1:
        return "boundary", tuple(Span(a, a, "anchor", name) for name, a in present)
    (region,) = regions
    if region is not None and region.kind == "function":
        return "function", (region,)
    kind: UnitKind = "class" if region is not None else "module"
    return kind, tuple(_statement_region(spans, a) for _, a in present)
