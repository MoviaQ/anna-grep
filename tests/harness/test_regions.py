"""Testy wyznaczania regionów (funkcja, klasa, moduł) przez `ast`."""

import pytest

from anna_grep.harness.regions import (
    RegionError,
    Span,
    anchors_for,
    count_lines,
    find_spans,
    region_for_line,
    unit_for_insertion,
    unit_for_line,
)

SOURCE = """\
import x

@dec
def f(a):
    def g():
        return 1
    return g

class C:
    y = 1

    @property
    async def m(self):
        return 2

Z = 3
"""

F = Span(3, 7, "function", "f")
G = Span(5, 6, "function", "f.g")
C = Span(9, 14, "class", "C")
M = Span(12, 14, "function", "C.m")


@pytest.fixture(scope="module")
def spans():
    return find_spans(SOURCE)


def test_spans_include_decorators_and_qualified_names(spans):
    assert {s for s in spans if s.kind in ("function", "class")} == {F, G, C, M}


def _st(start: int, end: int, name: str) -> Span:
    return Span(start, end, "statement", name)


# D-028: poza funkcją regionem jest najmniejsza instrukcja; linia bez instrukcji
# (pusta, komentarz) jest regionem sama dla siebie.
@pytest.mark.parametrize(
    ("line", "expected"),
    [
        (6, ("function", G)),
        (1, ("module", _st(1, 1, "Import"))),
        (16, ("module", _st(16, 16, "Assign"))),
        (10, ("class", _st(10, 10, "Assign"))),
        (9, ("class", _st(9, 9, "class_header"))),  # nagłówek klasy, nie cała klasa
        (8, ("module", Span(8, 8, "line", ""))),  # pusta linia
    ],
)
def test_unit_for_line(spans, line, expected):
    assert unit_for_line(spans, line) == expected


def test_statement_region_is_smallest_and_covers_multiline_statement():
    source = "X = [\n    1,\n    2,\n]\nif T:\n    import a\n"
    spans = find_spans(source)
    assert unit_for_line(spans, 3) == ("module", _st(1, 4, "Assign"))
    assert unit_for_line(spans, 6) == ("module", _st(6, 6, "Import"))


def test_class_header_includes_decorators_and_multiline_bases():
    source = "@dec\nclass K(\n    Base,\n):\n    x = 1\n"
    spans = find_spans(source)
    assert unit_for_line(spans, 3) == ("class", _st(1, 4, "class_header"))


def test_unit_for_insertion(spans):
    assert unit_for_insertion(spans, anchors_for(6, 16)) == ("function", (G,))
    # Granica: regionem są same kotwice, nie funkcja f.
    assert unit_for_insertion(spans, anchors_for(8, 16)) == (
        "boundary",
        (Span(7, 7, "anchor", "before"), Span(8, 8, "anchor", "after")),
    )
    assert unit_for_insertion(spans, anchors_for(11, 16)) == (
        "class",
        (_st(10, 10, "Assign"), Span(11, 11, "line", "")),
    )
    assert unit_for_insertion(spans, anchors_for(17, 16)) == ("module", (_st(16, 16, "Assign"),))
    assert unit_for_insertion(spans, anchors_for(1, 16)) == ("module", (_st(1, 1, "Import"),))


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        (6, G),  # funkcja zagnieżdżona: wygrywa najmniejsza
        (7, F),
        (3, F),  # linia dekoratora należy do funkcji
        (13, M),  # metoda async z dekoratorem
        (10, C),  # ciało klasy poza metodą
        (16, None),  # poziom modułu
    ],
)
def test_region_for_line(spans, line, expected):
    assert region_for_line(spans, line) == expected


def test_anchors_at_file_edges():
    assert anchors_for(1, 10) == (None, 1)
    assert anchors_for(11, 10) == (10, None)
    assert anchors_for(5, 10) == (4, 5)


def test_count_lines_matches_git_not_splitlines():
    # str.splitlines() dzieli też na \f i \x1c; git liczy tylko \n.
    assert count_lines("a\fb\nc\n") == 2
    assert count_lines("a\nb") == 2
    assert count_lines("") == 0


def test_syntax_error_is_explicit():
    with pytest.raises(RegionError, match="ast_parse_failed"):
        find_spans("print 'python 2'\n")


@pytest.mark.parametrize(
    ("source", "insert_before", "expected_kind"),
    [
        # Dopisanie przed definicją w linii 1 albo za ostatnią funkcją: granica, nie funkcja.
        ("@dec\ndef f():\n    pass\n", 1, "boundary"),
        ("@dec\ndef f():\n    pass\n", 4, "boundary"),
        ("x = 1\n", 2, "module"),
    ],
)
def test_file_edge_counts_as_module_side(source, insert_before, expected_kind):
    spans = find_spans(source)
    kind, _ = unit_for_insertion(spans, anchors_for(insert_before, count_lines(source)))
    assert kind == expected_kind


def test_lone_carriage_return_is_explicit_error():
    # git nie traktuje samego \r jako końca linii, a ast tak: numeracja by się rozjechała.
    with pytest.raises(RegionError, match="lone_cr"):
        find_spans(b"a = 1\rdef f():\r    pass\r")


# Poprawki po review D-028: nagłówek instrukcji złożonej to osobny region (od pierwszej
# linii do dwukropka), a linie bez kodu i linie else:/finally: są regionem same dla siebie.
COMPOUND = """\
class C:
    # komentarz

    x = 1
try:
    import a
except ImportError:
    a = None
else:
    b = 1
finally:
    pass
if (
    T
):

    import t
match a:
    case 1:
        y = 2
"""


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        (1, ("class", _st(1, 1, "class_header"))),  # komentarz pod nagłówkiem już nie
        (2, ("class", Span(2, 2, "line", ""))),
        (3, ("class", Span(3, 3, "line", ""))),
        (5, ("module", _st(5, 5, "Try_header"))),
        (7, ("module", _st(7, 7, "ExceptHandler_header"))),
        (9, ("module", Span(9, 9, "line", ""))),  # else:
        (11, ("module", Span(11, 11, "line", ""))),  # finally:
        (14, ("module", _st(13, 15, "If_header"))),
        (16, ("module", Span(16, 16, "line", ""))),  # pusta linia w bloku if
        (18, ("module", _st(18, 18, "Match_header"))),
        (19, ("module", _st(19, 19, "match_case_header"))),
        (20, ("module", _st(20, 20, "Assign"))),
    ],
)
def test_compound_statements_give_header_regions(line, expected):
    assert unit_for_line(find_spans(COMPOUND), line) == expected
