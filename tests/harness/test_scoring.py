"""Metryki D-025/D-028/D-029: przypadki liczone ręcznie i sprawdzian na prawdziwym gold."""

from pathlib import Path

import pytest

from anna_grep.answer import Location
from anna_grep.harness.scoring import (
    PRF,
    ZERO,
    Failed,
    GoldFile,
    GoldTask,
    ScoringError,
    cluster_bootstrap_ci,
    gold_task_from_record,
    load_gold,
    oracle_answer,
    score_at_thresholds,
    score_run,
    score_task,
    summarize,
)

GOLD = Path(__file__).resolve().parents[2] / "eval" / "tasks" / "gold.jsonl"


def _task(*files: GoldFile, iid: str = "t1", repo: str = "o/r") -> GoldTask:
    return GoldTask(iid, repo, "dev-tune", files)


# a.py: funkcja 10-19, zmienione 12 i 13, dopisanie między 30 a 31 (region-kotwice 30, 31).
A = GoldFile("a.py", True, (12, 13), ((30, 31),), ((10, 19), (30, 30), (31, 31)))
# d.py: plik usunięty, liczony tylko na poziomie pliku.
D = GoldFile("d.py", False, (), (), ())


def test_oracle_scores_one() -> None:
    task = _task(A, D)
    s = score_task(oracle_answer(task), task)
    assert s.files == PRF(1.0, 1.0, 1.0)
    assert s.lines == PRF(1.0, 1.0, 1.0)
    assert s.tightness == 1.0
    assert s.n_lines_unscored == 1  # linia 1 w d.py: ani poprawna, ani błędna


def test_insertion_is_one_unit_hit_by_either_anchor() -> None:
    task = _task(A)
    only_after = score_task([Location("a.py", 31, 31)], task)
    assert (only_after.n_units, only_after.n_units_hit) == (3, 1)
    both = score_task([Location("a.py", 30, 31)], task)
    assert both.n_units_hit == 1  # nie liczy się podwójnie (D-025)


def test_lines_inside_region_are_not_errors_outside_are() -> None:
    task = _task(A)
    # 10-11 w regionie, ale nie trafia jednostek; 20-29 poza regionem.
    s = score_task([Location("a.py", 10, 13), Location("a.py", 20, 29)], task)
    assert (s.n_lines_correct, s.n_lines_wrong) == (4, 10)
    assert s.lines is not None
    assert s.lines.precision == pytest.approx(4 / 14)
    assert s.lines.recall == pytest.approx(2 / 3)
    assert s.tightness == pytest.approx(12 / 14)


def test_lines_in_other_files_are_wrong_and_files_metric() -> None:
    task = _task(A, D)
    s = score_task([Location("a.py", 12, 13), Location("x.py", 1, 8)], task)
    assert s.files == PRF(0.5, 0.5, 0.5)
    assert (s.n_lines_correct, s.n_lines_wrong) == (2, 8)


def test_overlapping_ranges_count_once() -> None:
    task = _task(A)
    s = score_task([Location("a.py", 12, 13), Location("a.py", 12, 13)], task)
    assert (s.n_lines_correct, s.n_lines_wrong) == (2, 0)
    assert s.n_lines_repeated == 2
    assert score_task([Location("a.py", 10, 13)], task).n_lines_repeated == 0


def test_empty_answer_is_zero() -> None:
    s = score_task([], _task(A))
    assert s.files == ZERO and s.lines == ZERO and s.tightness == 0.0


def test_task_without_line_units_has_no_line_metric() -> None:
    s = score_task([Location("d.py", 1, 1)], _task(D))
    assert s.files == PRF(1.0, 1.0, 1.0)
    assert s.lines is None and s.tightness is None


def test_thresholds_truncate_before_scoring() -> None:
    task = _task(A)
    # 150 linii śmieci na początku zjada próg 100; dopiero bez progu widać trafienia.
    answer = [Location("x.py", 1, 150), Location("a.py", 12, 13)]
    by_limit = score_at_thresholds(answer, task)
    assert set(by_limit) == {100, 200, 300, None}
    first = by_limit[100]
    assert first.files.recall == 0.0
    assert first.lines is not None and first.lines.recall == 0.0
    later = by_limit[200].lines
    assert later is not None and later.recall == pytest.approx(2 / 3)


def test_threshold_applies_five_file_limit() -> None:
    task = _task(A)
    answer = [Location(f"f{i}.py", 1, 1) for i in range(5)] + [Location("a.py", 12, 13)]
    assert score_at_thresholds(answer, task)[None].files.recall == 0.0


def test_record_conversion_refuses_bad_records() -> None:
    base = {
        "instance_id": "x",
        "repo": "o/r",
        "split": "test",
        "eligible": True,
        "ineligible_reason": None,
        "files": [],
    }
    with pytest.raises(ScoringError, match="bez plików"):
        gold_task_from_record(base)
    with pytest.raises(ScoringError, match="niekwalifikowane"):
        gold_task_from_record({**base, "eligible": False, "ineligible_reason": "too_many_files"})
    bad_file = {
        "path": "a.py",
        "line_scored": True,
        "changed_lines": [],
        "insertions": [{"before": None, "after": None}],
        "regions": [],
    }
    with pytest.raises(ScoringError, match="kotwic"):
        gold_task_from_record({**base, "files": [bad_file]})


def test_score_run_requires_exact_task_set() -> None:
    task = _task(A)
    with pytest.raises(ScoringError, match="brak"):
        score_run({}, [task])
    with pytest.raises(ScoringError, match="nadmiarowe"):
        score_run({"t1": [], "t2": []}, [task])
    out = score_run({"t1": Failed("timeout")}, [task])
    assert out["t1"][None].files == ZERO


def test_summarize_reports_missing_and_per_repo() -> None:
    t1, t2, t3 = _task(A, iid="1", repo="o/a"), _task(A, iid="2", repo="o/b"), _task(D, iid="3")
    scores = {
        "1": score_task(oracle_answer(t1), t1),
        "2": score_task([], t2),
        "3": score_task([], t3),
    }
    s = summarize(scores, [t1, t2, t3], lambda x: x.lines.f1 if x.lines else None)
    assert s.mean == 0.5 and s.n == 2 and s.n_missing == 1
    assert s.per_repo == {"o/a": (1.0, 1), "o/b": (0.0, 1)}
    assert 0.0 <= s.ci_low <= s.mean <= s.ci_high <= 1.0
    with pytest.raises(ScoringError):
        summarize(scores, [t1], lambda x: x.files.f1)


def test_cluster_bootstrap_is_wider_than_one_cluster_suggests() -> None:
    # Dwa repozytoria, wewnątrz każdego wartości identyczne: niepewność to niepewność repo.
    low, high = cluster_bootstrap_ci({"a": [1.0] * 50, "b": [0.0] * 50})
    assert low == 0.0 and high == 1.0


# --- prawdziwy gold --------------------------------------------------------------------


def test_oracle_on_committed_gold_scores_one_everywhere() -> None:
    tasks = load_gold(GOLD)
    assert len(tasks) == 498
    for task in tasks:
        s = score_task(oracle_answer(task), task)
        assert s.files.f1 == 1.0, task.instance_id
        assert s.lines == PRF(1.0, 1.0, 1.0), task.instance_id


def test_load_gold_by_split_matches_d026() -> None:
    sizes = {split: len(load_gold(GOLD, split)) for split in ("dev-tune", "dev-select", "test")}
    # 500 zadań minus 2 niekwalifikowane (too_many_files), stąd 498 łącznie.
    assert sum(sizes.values()) == 498
    with pytest.raises(ScoringError):
        load_gold(GOLD, "no-such-split")
