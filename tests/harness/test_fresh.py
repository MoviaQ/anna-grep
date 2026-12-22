"""Świeże zadania z GitHuba: reguły odrzucania, zgodność patcha i kontrola treści."""

import copy
import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from anna_grep.harness import fresh
from anna_grep.harness.dataset import Task

PULL: dict[str, Any] = {
    "number": 7,
    "createdAt": "2026-11-02T00:00:00Z",
    "mergedAt": "2026-11-03T00:00:00Z",
    "changedFiles": 1,
    "additions": 1,
    "deletions": 1,
    "mergeCommit": {"oid": "b" * 40, "parents": {"nodes": [{"oid": "a" * 40}]}},
    "closingIssuesReferences": {
        "totalCount": 1,
        "nodes": [
            {
                "number": 5,
                "title": "f zwraca złą liczbę",
                "body": "x" * 200,
                "createdAt": "2026-11-01T00:00:00Z",
                "lastEditedAt": None,
                "repository": {"nameWithOwner": "o/r"},
            }
        ],
    },
}


def pull(**changes: Any) -> dict[str, Any]:
    out = copy.deepcopy(PULL)
    issue = out["closingIssuesReferences"]["nodes"][0]
    for key, value in changes.items():
        if key.startswith("issue_"):
            issue[key.removeprefix("issue_")] = value
        else:
            out[key] = value
    return out


def test_good_pull_is_accepted() -> None:
    assert fresh.reject_reason(PULL, "o/r", fresh.MERGED_SINCE) is None


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"mergedAt": "2026-10-11T23:59:59Z"}, "merged_too_early"),
        ({"closingIssuesReferences": {"totalCount": 2, "nodes": []}}, "not_one_issue"),
        ({"issue_repository": {"nameWithOwner": "o/inne"}}, "issue_in_other_repo"),
        ({"issue_createdAt": "2026-11-02T00:00:00Z"}, "issue_after_pull"),
        ({"issue_lastEditedAt": "2026-11-02T10:00:00Z"}, "issue_edited_after_pull"),
        ({"issue_body": "krótko"}, "short_issue"),
        ({"changedFiles": 41}, "too_many_changed_files"),
        ({"mergeCommit": None}, "no_merge_commit"),
    ],
)
def test_bad_pull_is_rejected_with_reason(changes: dict[str, Any], reason: str) -> None:
    assert fresh.reject_reason(pull(**changes), "o/r", fresh.MERGED_SINCE) == reason


def test_candidates_respect_repo_limit_and_count_the_rest() -> None:
    reasons: Counter[str] = Counter()
    pulls = [pull(number=n) for n in range(8)] + [pull(issue_body="")]
    found = fresh.candidates_from("o/r", pulls, 5, 0, reasons)
    assert len(found) == 5
    assert reasons == {"short_issue": 1, "over_repo_limit": 3}


def test_numstat_counts_binary_files_without_lines() -> None:
    assert fresh.numstat_counts("3\t1\ta.py\n-\t-\tb.png\n") == (2, 3, 1)


def _git(cwd: Path, *args: str) -> str:
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
    return subprocess.run(
        ["git", *identity, *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout.strip()


@pytest.fixture
def origin(tmp_path: Path) -> tuple[Path, str, str]:
    repo = tmp_path / "origin"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "uploadpack.allowAnySHA1InWant", "true")
    (repo / "m.py").write_text("def f():\n    return 1\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "a")
    base = _git(repo, "rev-parse", "HEAD")
    (repo / "m.py").write_text("def f():\n    return 2\n")
    _git(repo, "commit", "-qam", "b")
    return repo, base, _git(repo, "rev-parse", "HEAD")


def candidate(base: str, merge: str, counts: tuple[int, int, int]) -> fresh.Candidate:
    return fresh.Candidate(Task("o__r-7", "o/r", base, ""), merge, "opis", 5, counts)


def test_record_is_built_from_the_merge_commit(tmp_path: Path, origin) -> None:
    repo, base, merge = origin
    record, reason = fresh.build_fresh_record(
        candidate(base, merge, (1, 1, 1)), tmp_path / "work", repo.as_uri()
    )
    assert reason is None
    assert record is not None
    assert record["split"] == "fresh"
    assert record["files"][0]["changed_lines"] == [2]


def test_partial_diff_of_a_rebased_pull_is_rejected(tmp_path: Path, origin) -> None:
    repo, base, merge = origin
    result = fresh.build_fresh_record(
        candidate(base, merge, (3, 9, 1)), tmp_path / "work", repo.as_uri()
    )
    assert result == (None, "diff_differs_from_pull")


def test_task_that_cannot_be_checked_out_cleanly_is_rejected(
    tmp_path: Path, origin, monkeypatch
) -> None:
    def dirty(*args: Any) -> None:
        raise fresh.DirtyTreeError("drzewo nie jest czyste")

    monkeypatch.setattr(fresh, "checkout", dirty)
    repo, base, merge = origin
    result = fresh.build_fresh_record(
        candidate(base, merge, (1, 1, 1)), tmp_path / "work", repo.as_uri()
    )
    assert result == (None, "dirty_checkout")


def test_changed_problem_file_is_refused(tmp_path: Path) -> None:
    problems = tmp_path / "problems.jsonl"
    problems.write_text('{"instance_id": "a", "problem_statement": "b"}\n')
    gold = tmp_path / "gold_fresh.jsonl"
    digest = hashlib.sha256(problems.read_bytes()).hexdigest()
    gold.with_suffix(".meta.json").write_text(json.dumps({"problems_sha256": digest}))
    assert fresh.load_statements(problems, gold) == {"a": "b"}
    problems.write_text('{"instance_id": "a", "problem_statement": "inna"}\n')
    with pytest.raises(fresh.FreshError, match="sha256"):
        fresh.load_statements(problems, gold)


def test_renamed_training_repo_is_excluded_under_both_names(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(fresh, "fetch", lambda pin, cache: tmp_path)
    monkeypatch.setattr(fresh, "load_tasks", lambda _: [Task("d-1", "iterative/dvc", "a", "")])
    monkeypatch.setattr(fresh, "gh_api", lambda _: {"full_name": "Treeverse/dvc"})
    assert fresh.excluded_repos(tmp_path) == {"iterative/dvc", "treeverse/dvc"}
