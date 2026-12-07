"""Testy wyznaczania regionów (funkcja, klasa, moduł) przez `ast`."""

import pytest

from anna_grep.harness.regions import (
    RegionError,
    Span,
    anchors_for,
    count_lines,
    find_spans,
    region_for_insertion,
    region_for_line,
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
    assert set(spans) == {F, G, C, M}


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


def test_region_kind_for_insertions(spans):
    assert region_for_insertion(spans, anchors_for(6, 16)) == ("function", G)
    # Wstawienie za końcem funkcji f: linia przed jest w f, linia po już nie.
    assert region_for_insertion(spans, anchors_for(8, 16)) == ("boundary", None)
    assert region_for_insertion(spans, anchors_for(11, 16)) == ("class", C)
    assert region_for_insertion(spans, anchors_for(17, 16)) == ("module", None)
    assert region_for_insertion(spans, anchors_for(1, 16)) == ("module", None)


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
    kind, _ = region_for_insertion(spans, anchors_for(insert_before, count_lines(source)))
    assert kind == expected_kind


def test_lone_carriage_return_is_explicit_error():
    # git nie traktuje samego \r jako końca linii, a ast tak: numeracja by się rozjechała.
    with pytest.raises(RegionError, match="lone_cr"):
        find_spans(b"a = 1\rdef f():\r    pass\r")
