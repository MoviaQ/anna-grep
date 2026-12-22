"""Testy diagnozy błędów agenta (AG-010)."""

from __future__ import annotations

import subprocess
from pathlib import Path

from anna_grep.harness.diagnose import (
    GrepDropReport,
    analyze_grep_drops,
    diagnose_task,
    format_markdown,
    summarize_records,
)
from anna_grep.harness.scoring import GoldFile, GoldTask


def _task(
    instance_id: str = "org__repo-1",
    repo: str = "org/repo",
    files: tuple[GoldFile, ...] | None = None,
) -> GoldTask:
    if files is None:
        files = (
            GoldFile(
                path="src/a.py",
                line_scored=True,
                changed_lines=(10,),
                insertions=(),
                regions=((8, 12),),
            ),
        )
    return GoldTask(instance_id=instance_id, repo=repo, split="dev-tune", files=files)


def _record(
    instance_id: str = "org__repo-1",
    *,
    status: str = "ok",
    locations: list[list[object]] | None = None,
    rejected: list[dict[str, object]] | None = None,
    turns: list[dict[str, object]] | None = None,
) -> dict[str, object]:
    return {
        "instance_id": instance_id,
        "status": status,
        "locations": locations if locations is not None else [],
        "rejected": rejected if rejected is not None else [],
        "trace": {"turns": turns if turns is not None else []},
    }


def test_diagnose_categories_and_summary() -> None:
    t1 = _task("t1")
    r1 = _record(
        "t1",
        locations=[["src/a.py", 8, 12]],
        turns=[{"files_seen": ["src/a.py"], "calls": [{"name": "grep", "truncated": False}]}],
    )
    d1 = diagnose_task(t1, r1)
    assert not d1.has_unseen_gold
    assert not d1.has_seen_not_returned
    assert not d1.has_bad_lines
    assert not d1.has_no_such_path
    assert not d1.has_end_line_eof

    t2 = _task("t2")
    r2 = _record(
        "t2",
        status="failed",
        rejected=[{"index": 0, "reason": "nie ma takiej ścieżki: src/miss.py"}],
        turns=[
            {
                "files_seen": [],
                "calls": [
                    {
                        "name": "read",
                        "detail": "nie ma takiej ścieżki: src/wrong.py",
                        "truncated": False,
                    },
                    {
                        "name": "read",
                        "detail": "end_line 120 poza plikiem (100 linii): src/a.py",
                        "truncated": False,
                    },
                ],
            }
        ],
    )
    d2 = diagnose_task(t2, r2)
    assert d2.has_unseen_gold
    assert not d2.has_seen_not_returned
    assert d2.has_no_such_path_tool
    assert d2.has_no_such_path_finish
    assert d2.has_end_line_eof_tool
    assert not d2.has_end_line_eof_finish

    t3 = _task("t3")
    r3 = _record(
        "t3",
        locations=[["src/a.py", 1, 5]],
        rejected=[{"index": 1, "reason": "end_line 99 poza plikiem (50 linii): src/a.py"}],
        turns=[{"files_seen": ["src/a.py"], "calls": [{"name": "grep", "truncated": True}]}],
    )
    d3 = diagnose_task(t3, r3)
    assert d3.has_bad_lines
    assert d3.truncated_greps == 1
    assert not d3.has_end_line_eof_tool
    assert d3.has_end_line_eof_finish
    assert d3.end_line_eof_finish_items == 1

    t4 = _task("t4")
    r4 = _record(
        "t4",
        locations=[],
        turns=[{"files_seen": ["src/a.py"], "calls": []}],
    )
    d4 = diagnose_task(t4, r4)
    assert d4.has_seen_not_returned

    summary = summarize_records("demo", [t1, t2, t3, t4], [r1, r2, r3, r4], GrepDropReport())
    assert summary.unseen_gold_tasks == 1
    assert summary.seen_not_returned_tasks == 1
    assert summary.bad_lines_tasks == 1
    assert summary.no_such_path_tasks == 1
    assert summary.end_line_eof_tasks == 2
    assert summary.end_line_eof_tool_tasks == 1
    assert summary.end_line_eof_finish_tasks == 1
    table = format_markdown([summary])
    assert "| demo | 4 |" in table
    assert "2 (50,0%) (1/1), 1 wyw. / 1 fin." in table
    assert "nie sprawdzono (0/0)" in table


def test_analyze_grep_drops_respects_glob_arg_and_tracks_impact(tmp_path: Path) -> None:
    repo = tmp_path / "org__repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    (repo / "a_noise.txt").write_text("needle = 1\n" * 60, encoding="utf-8")
    (repo / "a_noise.py").write_text("needle = 1\n" * 60, encoding="utf-8")
    (repo / "z_gold.py").write_text("needle = 2\n", encoding="utf-8")
    (repo / "z_gold.txt").write_text("needle = 3\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()

    task = _task(
        files=(
            GoldFile(
                path="z_gold.py",
                line_scored=True,
                changed_lines=(1,),
                insertions=(),
                regions=((1, 1),),
            ),
        )
    )
    record = _record(
        turns=[
            {
                "files_seen": ["a_noise.py"],
                "calls": [
                    {
                        "name": "grep",
                        "arguments": '{"pattern":"needle","glob":"*.py"}',
                        "truncated": True,
                    }
                ],
            }
        ]
    )
    report = analyze_grep_drops(
        [task],
        [record],
        {task.instance_id: commit},
        work_dir=tmp_path,
        limit=50,
    )
    assert report.truncated_calls == 1
    assert report.checked_calls == 1
    assert report.unchecked_calls == 0
    assert report.calls_dropping_gold == 1
    assert report.tasks_with_dropped_gold == {"org__repo-1"}
    assert report.tasks_dropped_never_seen == {"org__repo-1"}
    assert report.tasks_dropped_not_returned == {"org__repo-1"}
    assert report.dropped_files == [("org__repo-1", "needle", "z_gold.py")]

    # Gdy `glob` odfiltruje plik wzorca (tylko *.txt), z_gold.py nie może być liczony jako zgubiony.
    txt_record = _record(
        turns=[
            {
                "files_seen": ["a_noise.txt"],
                "calls": [
                    {
                        "name": "grep",
                        "arguments": '{"pattern":"needle","glob":"*.txt"}',
                        "truncated": True,
                    }
                ],
            }
        ]
    )
    txt_report = analyze_grep_drops(
        [task],
        [txt_record],
        {task.instance_id: commit},
        work_dir=tmp_path,
        limit=50,
    )
    assert txt_report.calls_dropping_gold == 0
