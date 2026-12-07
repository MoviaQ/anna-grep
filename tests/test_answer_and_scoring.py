from pathlib import Path

import pytest

from anna_grep.answer import Location, limit_answer, validate_answer
from anna_grep.scoring import PRF, prf, score_task
from anna_grep.tools import Limits, RepoTools


@pytest.fixture
def tools(tmp_path: Path) -> RepoTools:
    (tmp_path / "a.py").write_text("".join(f"l{i}\n" for i in range(1, 11)))
    (tmp_path / "b.py").write_text("x\ny\n")
    return RepoTools(tmp_path, Limits(50, 50, 50, 200, 10.0))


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


def test_limit_keeps_order_and_reports_truncation() -> None:
    locs = [Location("a", 1, 10), Location("b", 1, 5), Location("c", 1, 1), Location("a", 20, 20)]
    out = limit_answer(locs, max_files=2, max_lines=100)
    assert out.locations == locs[:2]
    assert out.truncated and out.omitted_locations == 2
    out = limit_answer(locs, max_files=10, max_lines=12)
    assert out.locations == locs[:1]
    assert out.omitted_locations == 3
    out = limit_answer(locs, max_files=10, max_lines=100)
    assert not out.truncated and out.locations == locs


def test_prf_conventions() -> None:
    assert prf(set(), {1}) == PRF(0.0, 0.0, 0.0)
    assert prf({2}, {1}) == PRF(0.0, 0.0, 0.0)
    mixed = prf({1, 2}, {1})
    assert (mixed.precision, mixed.recall) == (0.5, 1.0)
    assert mixed.f1 == pytest.approx(2 / 3)
    with pytest.raises(ValueError):
        prf({1}, set())


def test_score_task_files_lines_tightness() -> None:
    gold = {"a.py": [(10, 19)], "b.py": [(1, 5)]}
    pred = [Location("a.py", 15, 24), Location("a.py", 15, 19), Location("c.py", 1, 5)]
    s = score_task(pred, gold)
    assert s.files == PRF(0.5, 0.5, 0.5)
    # Linie: przewidziane a.py 15-24 (10) + c.py 1-5 (5) = 15; trafione a.py 15-19 = 5; wzorzec 15.
    assert s.n_pred_lines == 15 and s.n_gold_lines == 15
    assert s.lines.precision == pytest.approx(5 / 15)
    assert s.lines.recall == pytest.approx(5 / 15)
    assert s.tightness == 1.0


def test_score_failure_is_zero_not_excluded() -> None:
    s = score_task([], {"a.py": [(1, 2)]})
    assert s.files.f1 == 0.0 and s.lines.f1 == 0.0 and s.tightness == 0.0


def test_score_refuses_empty_gold() -> None:
    with pytest.raises(ValueError):
        score_task([Location("a.py", 1, 1)], {})
    with pytest.raises(ValueError):
        score_task([Location("a.py", 1, 1)], {"a.py": []})
