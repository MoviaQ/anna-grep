"""Raport D-042: ścieżki spoza repozytorium, kopie przykładu i różnice F1 parami."""

import json
import re
from pathlib import Path

import pytest

from anna_grep.answer import Location
from anna_grep.harness.path_example_report import (
    common_task_ids,
    count_paths,
    mentions,
    paired_diff,
    report,
)
from anna_grep.harness.scoring import GoldFile, GoldTask, ScoringError, load_gold, score_run

GOLD = Path(__file__).resolve().parents[2] / "eval" / "tasks" / "gold.jsonl"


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
    a = [{"instance_id": "t1", "status": "ok"}, {"instance_id": "t2", "status": "failed"}]
    c = [{"instance_id": "t1", "status": "ok"}, {"instance_id": "t2", "status": "skipped"}]
    assert common_task_ids([a, c]) == ({"t1"}, {"t2"})
    with pytest.raises(ScoringError, match="różne zadania"):
        common_task_ids([a, [{"instance_id": "t1", "status": "ok"}]])


# --- report() od plików do tabeli ---------------------------------------------------------


def _write_run(tmp_path: Path, variant: str, records: list[dict], meta: dict | None = None) -> Path:
    stem = f"agent-m-dev-tune-path-{variant}"
    pred = tmp_path / f"{stem}.predictions.jsonl"
    pred.write_text("".join(json.dumps(r) + "\n" for r in records))
    meta = (
        meta
        if meta is not None
        else {"system": "agent-m", "max_tasks": None, "path_example": variant}
    )
    (tmp_path / f"{stem}.meta.json").write_text(json.dumps(meta))
    return pred


def _run_records(tasks: list[GoldTask], example: str | None, answer: str) -> list[dict]:
    return [
        {
            "instance_id": t.instance_id,
            "status": "ok",
            "locations": [[answer, 1, 1]],
            "path_example": example,
            "trace": {"turns": [{"calls": [_finish(answer)]}]},
        }
        for t in tasks
    ]


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    root = tmp_path / "tree"
    root.mkdir()
    (root / "setup.py").write_text("x\n")
    return root


def test_report_end_to_end(tmp_path: Path, tree: Path) -> None:
    tasks = load_gold(GOLD, "dev-tune")
    none = _write_run(tmp_path, "none", _run_records(tasks, None, "setup.py"))
    fixed = _write_run(tmp_path, "fixed", _run_records(tasks, "src/app.py", "src/app.py"))
    repo_records = _run_records(tasks, "setup.py", "setup.py")
    repo_records[0] = {
        "instance_id": tasks[0].instance_id,
        "status": "skipped",
        "reason": "D-042: brak",
        "locations": [],
        "path_example": None,
    }
    repo = _write_run(tmp_path, "repo", repo_records)

    text = report([none, fixed, repo], GOLD, lambda task: tree)
    assert "49 zadań wspólnych" in text
    assert (
        f"Pominięte (wariant `repo` bez pliku `.py` w katalogu głównym): {tasks[0].instance_id}."
        in text
    )
    rows = [line for line in text.splitlines() if line.startswith("| agent-m |")]
    assert len(rows) == 5  # 3 przebiegi + 2 różnice
    # `src/app.py` nie istnieje w drzewie: 49 ścieżek spoza repo, 49 kopii przykładu.
    assert rows[1].split(" | ")[4:7] == ["49 / 49", "0 / 0", "49 (0), 0 (0)"]
    assert rows[2].split(" | ")[4:7] == ["0 / 49", "0 / 0", "0 (0), 0 (0)"]


def test_report_refuses_runs_without_d042_meta_or_with_wrong_example(
    tmp_path: Path, tree: Path
) -> None:
    tasks = load_gold(GOLD, "dev-tune")
    old = _write_run(
        tmp_path,
        "none",
        _run_records(tasks, None, "setup.py"),
        meta={"system": "agent-m", "max_tasks": None},
    )
    with pytest.raises(ScoringError, match="brak pola path_example"):
        report([old], GOLD, lambda task: tree)
    wrong = _write_run(tmp_path, "fixed", _run_records(tasks, "setup.py", "setup.py"))
    with pytest.raises(ScoringError, match=re.escape("oczekiwano 'src/app.py'")):
        report([wrong], GOLD, lambda task: tree)


def test_report_without_repo_variant_needs_no_root_py(tmp_path: Path) -> None:
    # Powtórka A/B po D-042: bez przebiegu `repo` drzewo bez pliku `.py` w katalogu głównym
    # (jak sphinx-doc__sphinx-10614) nie jest błędem, a kolumna kopii z repo jest pusta.
    bare = tmp_path / "bare"
    bare.mkdir()
    (bare / "README.rst").write_text("x\n")
    tasks = load_gold(GOLD, "dev-tune")
    none = _write_run(tmp_path, "none", _run_records(tasks, None, "README.rst"))
    fixed = _write_run(tmp_path, "fixed", _run_records(tasks, "src/app.py", "src/app.py"))
    text = report([none, fixed], GOLD, lambda task: bare)
    assert "50 zadań wspólnych" in text
    rows = [line for line in text.splitlines() if line.startswith("| agent-m |")]
    assert [r.split(" | ")[6:8] for r in rows[:2]] == [
        ["0 (0), 0 (0)", "— |"],
        ["50 (0), 0 (0)", "— |"],
    ]


def test_report_names_the_task_when_repo_variant_has_no_root_py(tmp_path: Path) -> None:
    bare = tmp_path / "bare"
    bare.mkdir()
    tasks = load_gold(GOLD, "dev-tune")
    repo = _write_run(tmp_path, "repo", _run_records(tasks, "setup.py", "setup.py"))
    with pytest.raises(ScoringError, match=f"{tasks[0].instance_id}: brak pliku .py"):
        report([repo], GOLD, lambda task: bare)


def test_report_refuses_unknown_variant(tmp_path: Path, tree: Path) -> None:
    tasks = load_gold(GOLD, "dev-tune")
    run = _write_run(
        tmp_path,
        "inny",
        _run_records(tasks, None, "setup.py"),
        meta={"system": "agent-m", "max_tasks": None, "path_example": "inny"},
    )
    with pytest.raises(ScoringError, match="nieznany wariant 'inny'"):
        report([run], GOLD, lambda task: tree)
