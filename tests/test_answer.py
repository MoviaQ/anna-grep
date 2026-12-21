from pathlib import Path

import pytest

from anna_grep.answer import Location, truncate, validate_answer
from anna_grep.tools import Limits, RepoTools


@pytest.fixture
def tools(tmp_path: Path) -> RepoTools:
    (tmp_path / "a.py").write_text("".join(f"l{i}\n" for i in range(1, 11)))
    (tmp_path / "b.py").write_text("x\ny\n")
    return RepoTools(tmp_path, Limits(50, 50, 50, 200, 10.0, 10.0))


def test_validate_accepts_and_rejects_without_fixing(tools: RepoTools) -> None:
    raw = [
        {"path": "a.py", "start_line": 2, "end_line": 4},
        {"path": "./b.py", "start_line": 1, "end_line": 2},  # normalizowana ścieżka
        {"path": "a.py", "start_line": 5, "end_line": 11},  # poza plikiem: nie przycinamy
        {"path": "a.py", "start_line": 0, "end_line": 1},
        {"path": "a.py", "start_line": 3, "end_line": 2},
        {"path": "a.py", "start_line": "1", "end_line": 2},
        {"path": "a.py", "start_line": True, "end_line": 2},
        {"path": "../etc/passwd", "start_line": 1, "end_line": 1},
        {"path": "a.py", "start_line": 1, "end_line": 1, "why": "x"},
        {"path": "a.py", "start_line": 1},
        "a.py:1-2",
    ]
    result = validate_answer(raw, tools)
    assert result.locations == [Location("a.py", 2, 4), Location("b.py", 1, 2)]
    assert [r.index for r in result.rejected] == list(range(2, 11))
    assert all(r.reason for r in result.rejected)


def test_validate_requires_list(tools: RepoTools) -> None:
    with pytest.raises(TypeError):
        validate_answer({"path": "a.py"}, tools)


def test_truncate_file_limit_stops_the_list() -> None:
    locs = [Location("a", 1, 10), Location("b", 1, 5), Location("a", 20, 20), Location("c", 1, 1)]
    out = truncate(locs, max_files=2, max_lines=None)
    assert out.locations == locs[:3]  # "a" 20-20 to już znany plik, więc wchodzi
    assert out.truncated and out.omitted_lines == 1


def test_truncate_line_budget_cuts_last_range_and_stops() -> None:
    locs = [Location("a", 1, 10), Location("b", 1, 5), Location("c", 1, 1)]
    out = truncate(locs, max_files=5, max_lines=12)
    assert out.locations == [Location("a", 1, 10), Location("b", 1, 2)]
    assert out.truncated and out.omitted_lines == 4


def test_truncate_counts_repeated_lines() -> None:
    locs = [Location("a", 1, 10), Location("a", 1, 10)]
    out = truncate(locs, max_files=5, max_lines=15)
    assert out.locations == [Location("a", 1, 10), Location("a", 1, 5)]


def test_truncate_exact_fit_is_not_truncated() -> None:
    locs = [Location("a", 1, 10), Location("b", 1, 5)]
    out = truncate(locs, max_files=2, max_lines=15)
    assert out.locations == locs and not out.truncated and out.omitted_lines == 0


def test_truncate_rejects_bad_limits() -> None:
    with pytest.raises(ValueError, match="limity muszą być >= 1"):
        truncate([], max_files=0, max_lines=None)
    with pytest.raises(ValueError, match="limity muszą być >= 1"):
        truncate([], max_files=1, max_lines=0)
