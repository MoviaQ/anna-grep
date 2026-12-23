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


def write_meta(problems: Path, gold: Path) -> None:
    gold.write_text("{}\n")
    meta = {
        "problems_sha256": hashlib.sha256(problems.read_bytes()).hexdigest(),
        "gold_sha256": hashlib.sha256(gold.read_bytes()).hexdigest(),
    }
    gold.with_suffix(".meta.json").write_text(json.dumps(meta))


def test_changed_problem_file_is_refused(tmp_path: Path) -> None:
    problems = tmp_path / "problems.jsonl"
    problems.write_text('{"instance_id": "a", "problem_statement": "b"}\n')
    gold = tmp_path / "gold_fresh.jsonl"
    write_meta(problems, gold)
    assert fresh.load_statements(problems, gold) == {"a": "b"}
    problems.write_text('{"instance_id": "a", "problem_statement": "inna"}\n')
    with pytest.raises(fresh.FreshError, match="sha256"):
        fresh.load_statements(problems, gold)


def test_renamed_training_repo_is_excluded_under_both_names(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(fresh, "fetch", lambda pin, cache: tmp_path)
    monkeypatch.setattr(fresh, "load_tasks", lambda _: [Task("d-1", "iterative/dvc", "a", "")])
    monkeypatch.setattr(fresh, "gh_api", lambda _: {"full_name": "Treeverse/dvc"})
    assert fresh.excluded_repos(tmp_path) == {"iterative/dvc", "treeverse/dvc"}


def test_changed_gold_is_refused(tmp_path: Path) -> None:
    problems, gold = tmp_path / "problems.jsonl", tmp_path / "gold_fresh.jsonl"
    problems.write_text('{"instance_id": "a", "problem_statement": "b"}\n')
    write_meta(problems, gold)
    gold.write_text("{} \n")
    with pytest.raises(fresh.FreshError, match="gold_fresh"):
        fresh.load_statements(problems, gold)


def test_unicode_line_separators_in_an_issue_do_not_split_the_record(tmp_path: Path) -> None:
    problems, gold = tmp_path / "problems.jsonl", tmp_path / "gold_fresh.jsonl"
    text = "a\u2028b\u2029c\u0085d"
    problems.write_text(
        fresh._jsonl([{"instance_id": "a", "problem_statement": text}]), encoding="utf-8"
    )
    write_meta(problems, gold)
    assert fresh.load_statements(problems, gold) == {"a": text}


def test_non_ascii_python_path_stays_in_gold(tmp_path: Path, origin) -> None:
    repo, _, _ = origin
    (repo / "mód.py").write_text("def g():\n    return 1\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "c")
    base = _git(repo, "rev-parse", "HEAD")
    (repo / "mód.py").write_text("def g():\n    return 2\n")
    _git(repo, "commit", "-qam", "d")
    merge = _git(repo, "rev-parse", "HEAD")
    record, reason = fresh.build_fresh_record(
        candidate(base, merge, (1, 1, 1)), tmp_path / "work", repo.as_uri()
    )
    assert reason is None
    assert record is not None
    assert [f["path"] for f in record["files"]] == ["mód.py"]


def test_repo_attributes_cannot_start_a_configured_textconv(
    tmp_path: Path, origin, monkeypatch
) -> None:
    repo, _, _ = origin
    (repo / ".gitattributes").write_text("*.py diff=evil\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "c")
    base = _git(repo, "rev-parse", "HEAD")
    (repo / "m.py").write_text("def f():\n    return 3\n")
    _git(repo, "commit", "-qam", "d")
    merge = _git(repo, "rev-parse", "HEAD")
    marker = tmp_path / "ran"
    config = tmp_path / "gitconfig"
    config.write_text(f'[diff "evil"]\n\ttextconv = "touch \'{marker}\'; cat"\n')
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(config))
    for _attempt in range(2):
        record, _ = fresh.build_fresh_record(
            candidate(base, merge, (1, 1, 1)), tmp_path / "work", repo.as_uri()
        )
        assert record is not None
    assert not marker.exists()


@pytest.mark.parametrize("failure", ["timeout", "empty", "HTTP 502"])
def test_transient_github_failure_is_retried_then_reported(monkeypatch, failure: str) -> None:
    calls = []

    def run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        if failure == "timeout":
            raise subprocess.TimeoutExpired(cmd, 120)
        code, err = (0, "") if failure == "empty" else (1, "gh: HTTP 502")
        return subprocess.CompletedProcess(cmd, code, "", err)

    monkeypatch.setattr(fresh.subprocess, "run", run)
    monkeypatch.setattr(fresh.time, "sleep", lambda _: None)
    with pytest.raises(fresh.FreshError, match="gh api x"):
        fresh.gh_api("x")
    assert len(calls) == 3


def test_missing_repository_is_not_retried(monkeypatch) -> None:
    calls = []

    def run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 1, "", "gh: Not Found (HTTP 404)")

    monkeypatch.setattr(fresh.subprocess, "run", run)
    with pytest.raises(fresh.FreshError, match="404"):
        fresh.gh_api("repos/o/r")
    assert len(calls) == 1


def test_truncated_search_is_refused(monkeypatch) -> None:
    monkeypatch.setattr(fresh, "gh_api", lambda *_: {"items": [], "incomplete_results": True})
    with pytest.raises(fresh.FreshError, match="niepełn"):
        fresh.list_repos(1)


@pytest.mark.parametrize("existing", ["GOLD_PATH", "PROBLEMS_PATH"])
def test_collector_never_overwrites_an_exam(tmp_path: Path, monkeypatch, existing: str) -> None:
    for name in ("GOLD_PATH", "PROBLEMS_PATH"):
        monkeypatch.setattr(fresh, name, tmp_path / name)
    (tmp_path / existing).write_text("stare")
    monkeypatch.setattr(fresh, "excluded_repos", lambda _: pytest.fail("zbieranie ruszyło"))
    with pytest.raises(SystemExit):
        fresh.main([])
    assert (tmp_path / existing).read_text() == "stare"


def test_exclude_gold_repos_reads_lowercase_repos(tmp_path: Path) -> None:
    g1 = tmp_path / "g1.jsonl"
    g2 = tmp_path / "g2.jsonl"
    g1.write_text('{"repo": "Owner/One"}\n\n{"repo": "owner/two"}\n')
    g2.write_text('{"repo": "Other/Three"}\n')
    assert fresh.exclude_gold_repos([g1, g2]) == {"owner/one", "owner/two", "other/three"}


def test_collector_writes_to_custom_paths_and_excludes_gold_repos(
    tmp_path: Path, monkeypatch
) -> None:
    excluded_file = tmp_path / "old.jsonl"
    excluded_file.write_text('{"repo": "Skip/Me"}\n')
    gold_out = tmp_path / "newdir" / "extra.jsonl"
    problems_out = tmp_path / "cache" / "problems_extra.jsonl"
    seen: list[str] = []

    monkeypatch.setattr(fresh, "excluded_repos", lambda _: {"base/skip"})
    monkeypatch.setattr(fresh, "list_repos", lambda _: ["Skip/Me", "base/skip", "Keep/Me"])

    def fake_collect(repos, target, per_repo, seed, work_dir):
        seen.extend(repos)
        rec = {"instance_id": "Keep__Me-1", "repo": "Keep/Me"}
        return [rec], {"Keep__Me-1": "opis"}, Counter(), 1

    monkeypatch.setattr(fresh, "collect", fake_collect)
    code = fresh.main(
        [
            "--target",
            "1",
            "--gold-path",
            str(gold_out),
            "--problems-path",
            str(problems_out),
            "--exclude-gold",
            str(excluded_file),
        ]
    )
    assert code == 0
    assert seen == ["Keep/Me"]
    assert fresh.load_statements(problems_out, gold_out) == {"Keep__Me-1": "opis"}
    meta = json.loads(gold_out.with_suffix(".meta.json").read_text(encoding="utf-8"))
    assert meta["excluded_gold"] == ["old.jsonl"]
    assert meta["excluded_repos"] == 2


def test_fetch_pulls_resilient_retries_individually_and_skips_failing_repo(monkeypatch) -> None:
    def fake_fetch(repos):
        if len(repos) > 1 or repos == ["bad/repo"]:
            raise fresh.FreshError("gh api graphql: HTTP 502")
        return {repos[0]: [{"number": 1}]}

    monkeypatch.setattr(fresh, "fetch_pulls", fake_fetch)
    pulls, failed = fresh.fetch_pulls_resilient(["ok/one", "bad/repo", "ok/two"])
    assert pulls == {"ok/one": [{"number": 1}], "ok/two": [{"number": 1}]}
    assert failed == ["bad/repo"]


def test_exclude_gold_validation_reports_parser_error(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setattr(fresh, "excluded_repos", lambda _: pytest.fail("zbieranie ruszyło"))
    missing = tmp_path / "missing.jsonl"
    with pytest.raises(SystemExit) as exc:
        fresh.main(
            [
                "--gold-path",
                str(tmp_path / "g.jsonl"),
                "--problems-path",
                str(tmp_path / "p.jsonl"),
                "--exclude-gold",
                str(missing),
            ]
        )
    assert exc.value.code == 2
    assert "missing.jsonl" in capsys.readouterr().err

    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"instance_id": "a", "problem_statement": "b"}\n')
    with pytest.raises(SystemExit) as exc:
        fresh.main(
            [
                "--gold-path",
                str(tmp_path / "g.jsonl"),
                "--problems-path",
                str(tmp_path / "p.jsonl"),
                "--exclude-gold",
                str(bad),
            ]
        )
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "bad.jsonl" in err
    assert "repo" in err
