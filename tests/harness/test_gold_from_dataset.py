"""Test zgodności `gold.jsonl` z przypiętym zbiorem SWE-bench — bez klonów repozytoriów.

Pobiera tylko plik parquet (kilka MB), więc może działać w CI. Weryfikuje wszystko, co
da się policzyć z samego patcha: listę plików, wykluczenia, kwalifikowalność, linie zmian,
kotwice dopisań i podział. Regiony z `ast` wymagają treści plików i sprawdza je osobny
test z markerem `data`.
"""

import json
from pathlib import Path

from anna_grep.harness.dataset import PINS, Task, fetch, load_tasks
from anna_grep.harness.diff import parse_patch
from anna_grep.harness.gold import MAX_SCORED_FILES, exclusion_reason
from anna_grep.harness.regions import anchors_for
from anna_grep.harness.split import assign_splits

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "eval" / "cache"


def _records() -> dict[str, dict]:
    path = ROOT / "eval" / "tasks" / "gold.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    return {r["instance_id"]: r for r in map(json.loads, lines)}


def _expected_files(task: Task) -> tuple[list, list[dict[str, str]]]:
    """Pliki wzorca i wykluczenia dokładnie według reguł z `gold.build_record`."""
    scored, excluded = [], []
    for fd in parse_patch(task.patch):
        if fd.status == "added" or fd.old_path is None:
            excluded.append({"path": fd.new_path or "", "reason": "added_file"})
            continue
        reason = exclusion_reason(fd.old_path) or (
            exclusion_reason(fd.new_path) if fd.status == "renamed" and fd.new_path else None
        )
        if reason:
            excluded.append({"path": fd.old_path, "reason": reason})
        else:
            scored.append(fd)
    return scored, excluded


def test_gold_matches_pinned_dataset():
    tasks = load_tasks(fetch(PINS["verified"], CACHE))
    records = _records()
    splits = assign_splits((t.repo, t.instance_id) for t in tasks)

    assert set(records) == {t.instance_id for t in tasks}
    for task in tasks:
        record = records[task.instance_id]
        assert record["repo"] == task.repo
        assert record["base_commit"] == task.base_commit
        assert record["dataset"] == PINS["verified"].label
        assert record["split"] == splits[task.instance_id]

        expected_files, expected_excluded = _expected_files(task)
        assert record["excluded_files"] == expected_excluded
        assert [f["path"] for f in record["files"]] == [fd.old_path for fd in expected_files]

        if not 1 <= len(expected_files) <= MAX_SCORED_FILES:
            assert record["eligible"] is False
            assert record["ineligible_reason"] == "too_many_files"
        else:
            assert record["eligible"] is True
            assert record["ineligible_reason"] is None

        for entry, fd in zip(record["files"], expected_files, strict=True):
            assert entry["status"] == fd.status
            if fd.status == "deleted":
                assert entry["line_scored"] is False
                assert entry["changed_lines"] == []
                continue
            n_lines = entry["n_lines"]
            assert entry["line_scored"] is True
            assert entry["changed_lines"] == list(fd.changed_lines)
            assert entry["insertions"] == [
                {"before": before, "after": after}
                for before, after in (
                    anchors_for(ins.insert_before, n_lines) for ins in fd.insertions
                )
            ]
            assert sum(entry["unit_kinds"].values()) == len(fd.changed_lines) + len(fd.insertions)
            assert all(
                1 <= region["start"] <= region["end"] <= n_lines for region in entry["regions"]
            )
