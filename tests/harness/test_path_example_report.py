"""Raport D-042: ścieżki spoza repozytorium, kopie przykładu i różnice F1 parami."""

import json
from pathlib import Path

import pytest

from anna_grep.answer import Location
from anna_grep.harness.path_example_report import count_paths, mentions, paired_diff
from anna_grep.harness.scoring import GoldFile, GoldTask, ScoringError, score_run


def _call(name: str, args: dict | str, status: str = "ok") -> dict:
    return {
        "name": name,
        "arguments": args if isinstance(args, str) else json.dumps(args),
        "status": status,
    }


def _record(*calls: dict) -> dict:
    return {"trace": {"turns": [{"calls": list(calls)}]}}


def _finish(*paths: str) -> dict:
    return _call(
        "finish", {"locations": [{"path": p, "start_line": 1, "end_line": 1} for p in paths]}
    )


def test_mentions_take_explicit_paths_from_tools_and_finish() -> None:
    record = _record(
        _call("grep", {"pattern": "x"}),  # bez `path`: domyślne `.` nie jest wymysłem modelu
        _call("grep", {"pattern": "x", "path": "pkg"}),
        _call("read", {"path": "src/app.py"}, status="error"),
        _call("glob", {"pattern": "**/*.py"}),  # wzorzec, nie ścieżka
        _call("read", "{zepsuty json", status="malformed"),
        _finish("pkg/mod.py", "src/app.py"),
    )
    assert mentions(record) == [
        ("tool", "pkg"),
        ("tool", "src/app.py"),
        ("finish", "pkg/mod.py"),
        ("finish", "src/app.py"),
    ]


def test_mentions_skip_finish_items_without_a_string_path() -> None:
    record = _record(
        _call("finish", {"locations": [{"start_line": 1}, {"path": 3}, "x"]}),
        _call("finish", {"locations": "nie lista"}),
    )
    assert mentions(record) == []


def test_count_paths_missing_and_copies(tmp_path: Path) -> None:
    tree = tmp_path / "repo"
    (tree / "pkg").mkdir(parents=True)
    (tree / "pkg" / "mod.py").write_text("x\n")
    (tree / "setup.py").write_text("x\n")
    (tmp_path / "outside.py").write_text("x\n")
    record = _record(
        _call("read", {"path": "src/app.py"}),
        _call("read", {"path": "setup.py"}),
        _call("read", {"path": "../outside.py"}),  # poza repozytorium = nie istnieje w nim
        _call("read", {"path": "/etc/hosts"}),
        _finish("src/app.py", "setup.py", "pkg/mod.py", "pkg/nope.py"),
    )
    counts = count_paths(record, tree, gold_paths=frozenset({"setup.py"}), repo_example="setup.py")
    assert counts["tool_total"] == 4 and counts["tool_missing"] == 3
    assert counts["finish_total"] == 4 and counts["finish_missing"] == 2
    assert counts["tool_copy_fixed"] == 1 and counts["finish_copy_fixed"] == 1
    assert counts["tool_copy_repo"] == 1 and counts["finish_copy_repo"] == 1
    # Przykład z repozytorium bywa poprawną odpowiedzią: kopie w zbiorze wzorca osobno.
    assert counts["finish_copy_repo_gold"] == 1 and counts["finish_copy_fixed_gold"] == 0


def _task(iid: str, repo: str, path: str) -> GoldTask:
    return GoldTask(iid, repo, "dev-tune", (GoldFile(path, False, (), (), ()),))


def test_paired_diff_is_per_task_and_clustered_by_repo() -> None:
    tasks = [_task("a1", "r/a", "x.py"), _task("a2", "r/a", "x.py"), _task("b1", "r/b", "y.py")]
    right = {t.instance_id: [Location(t.files[0].path, 1, 1)] for t in tasks}
    wrong = {t.instance_id: [Location("z.py", 1, 1)] for t in tasks}
    base = score_run(wrong, tasks)
    better = score_run({**wrong, "a1": right["a1"]}, tasks)
    diff = paired_diff(better, base, tasks)
    assert diff.mean == pytest.approx(1 / 3)
    assert diff.ci_low <= diff.mean <= diff.ci_high
    assert paired_diff(base, base, tasks).mean == 0


def test_paired_diff_refuses_different_task_sets() -> None:
    tasks = [_task("a1", "r/a", "x.py"), _task("b1", "r/b", "y.py")]
    run = score_run({t.instance_id: [] for t in tasks}, tasks)
    with pytest.raises(ScoringError):
        paired_diff(run, {"a1": run["a1"]}, tasks)


def test_common_tasks_drop_skipped_ones_from_every_run() -> None:
    from anna_grep.harness.path_example_report import common_task_ids

    a = [{"instance_id": "t1", "status": "ok"}, {"instance_id": "t2", "status": "failed"}]
    c = [{"instance_id": "t1", "status": "ok"}, {"instance_id": "t2", "status": "skipped"}]
    assert common_task_ids([a, c]) == ({"t1"}, {"t2"})
    with pytest.raises(ScoringError, match="różne zadania"):
        common_task_ids([a, [{"instance_id": "t1", "status": "ok"}]])
