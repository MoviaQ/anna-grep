"""Testy budowy rekordu gold na prawdziwym (małym, tymczasowym) repozytorium git."""

import json
import subprocess
from pathlib import Path

import pytest

from anna_grep import exclusions
from anna_grep.harness.dataset import DatasetError, Task, verify_sha256
from anna_grep.harness.git_repo import GitError, GitRepo
from anna_grep.harness.gold import (
    DOC_DIRS,
    MAX_SCORED_FILES,
    TEST_DIRS,
    build_record,
    exclusion_reason,
)

MODULE = """\
def f():
    return 1


def g():
    return 2
"""


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout.strip()


@pytest.fixture
def repo(tmp_path: Path) -> tuple[GitRepo, str]:
    (tmp_path / "pkg").mkdir()
    (tmp_path / "docs").mkdir()
    (tmp_path / "pkg" / "m.py").write_text(MODULE)
    (tmp_path / "pkg" / "py2.py").write_text("print 'old'\nx = 1\n")
    (tmp_path / "docs" / "index.rst").write_text("Title\n")
    for i in range(MAX_SCORED_FILES + 1):
        (tmp_path / "pkg" / f"f{i}.py").write_text("x\n")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "base")
    return GitRepo(tmp_path), _git(tmp_path, "rev-parse", "HEAD")


PATCH = (
    "diff --git a/pkg/m.py b/pkg/m.py\n"
    "--- a/pkg/m.py\n"
    "+++ b/pkg/m.py\n"
    "@@ -1,6 +1,10 @@\n"
    " def f():\n"
    "-    return 1\n"
    "+    return 10\n"
    " \n"
    " \n"
    "+def h():\n"
    "+    pass\n"
    "+\n"
    "+\n"
    " def g():\n"
    "     return 2\n"
    "diff --git a/pkg/new.py b/pkg/new.py\n"
    "new file mode 100644\n"
    "--- /dev/null\n"
    "+++ b/pkg/new.py\n"
    "@@ -0,0 +1 @@\n"
    "+z = 1\n"
    "diff --git a/docs/index.rst b/docs/index.rst\n"
    "--- a/docs/index.rst\n"
    "+++ b/docs/index.rst\n"
    "@@ -1 +1 @@\n"
    "-Title\n"
    "+New title\n"
)


def _task(base: str, patch: str = PATCH) -> Task:
    return Task(instance_id="demo__demo-1", repo="demo/demo", base_commit=base, patch=patch)


def test_record_has_lines_regions_and_explicit_exclusions(repo):
    git, base = repo
    rec = build_record(_task(base), git, split="test", dataset_label="demo@rev")
    assert rec["eligible"] is True
    assert rec["ineligible_reason"] is None
    [m] = rec["files"]
    assert m["path"] == "pkg/m.py"
    assert m["n_lines"] == 6
    assert m["changed_lines"] == [2]
    # Dopisanie h() między f i g: linia przed (4) i po (5) leżą poza funkcjami.
    assert m["insertions"] == [{"before": 4, "after": 5}]
    assert m["unit_kinds"] == {"function": 1, "boundary": 1}
    assert m["regions"] == [
        {"start": 1, "end": 2, "kind": "function", "name": "f"},
        {"start": 4, "end": 4, "kind": "anchor", "name": "before"},
        {"start": 5, "end": 5, "kind": "anchor", "name": "after"},
    ]
    assert rec["excluded_files"] == [
        {"path": "pkg/new.py", "reason": "added_file"},
        {"path": "docs/index.rst", "reason": "non_python"},
    ]
    assert rec["line_gold_errors"] == []


def test_record_contains_no_source_code(repo):
    git, base = repo
    text = json.dumps(build_record(_task(base), git, split="test", dataset_label="demo@rev"))
    assert "return" not in text
    assert "Title" not in text


def test_unparsable_file_keeps_file_gold_and_logs_error(repo):
    git, base = repo
    patch = (
        "diff --git a/pkg/py2.py b/pkg/py2.py\n--- a/pkg/py2.py\n+++ b/pkg/py2.py\n"
        "@@ -1,2 +1,2 @@\n print 'old'\n-x = 1\n+x = 2\n"
    )
    rec = build_record(_task(base, patch), git, split="test", dataset_label="demo@rev")
    [f] = rec["files"]
    assert f["changed_lines"] == [2]
    assert f["regions"] == []
    assert f["unit_kinds"] == {}
    assert f["line_scored"] is False
    [err] = rec["line_gold_errors"]
    assert err["path"] == "pkg/py2.py"
    assert err["reason"].startswith("ast_parse_failed")


def test_task_without_scored_files_is_ineligible(repo):
    git, base = repo
    patch = (
        "diff --git a/n.py b/n.py\nnew file mode 100644\n"
        "--- /dev/null\n+++ b/n.py\n@@ -0,0 +1 @@\n+z = 1\n"
    )
    rec = build_record(_task(base, patch), git, split="test", dataset_label="demo@rev")
    assert rec["eligible"] is False
    assert rec["ineligible_reason"] == "no_scored_files"


def test_too_many_files_is_ineligible(repo):
    git, base = repo
    paths = [f"pkg/f{i}.py" for i in range(MAX_SCORED_FILES + 1)]
    patch = "".join(
        f"diff --git a/{p} b/{p}\ndeleted file mode 100644\n"
        f"--- a/{p}\n+++ /dev/null\n@@ -1 +0,0 @@\n-x\n"
        for p in paths
    )
    rec = build_record(_task(base, patch), git, split="test", dataset_label="demo@rev")
    assert rec["eligible"] is False
    assert rec["ineligible_reason"] == "too_many_files"


def test_deleted_file_is_scored_only_at_file_level(repo):
    git, base = repo
    patch = (
        "diff --git a/pkg/m.py b/pkg/m.py\ndeleted file mode 100644\n"
        "--- a/pkg/m.py\n+++ /dev/null\n"
        "@@ -1,6 +0,0 @@\n" + "".join(f"-{line}\n" for line in MODULE.splitlines())
    )
    rec = build_record(_task(base, patch), git, split="test", dataset_label="demo@rev")
    [f] = rec["files"]
    assert f["status"] == "deleted"
    assert f["line_scored"] is False
    assert f["changed_lines"] == []


@pytest.mark.parametrize(
    ("path", "reason"),
    [
        ("django/db/models/query.py", None),
        ("tests/test_x.py", "test_file"),
        ("pkg/tests/helpers.py", "test_file"),
        ("pkg/test/helpers.py", "test_file"),
        ("pkg/testing/helpers.py", "test_file"),
        ("pkg/test_utils.py", "test_file"),
        ("pkg/utils_test.py", "test_file"),
        ("conftest.py", "test_file"),
        ("doc/conf.py", "docs"),
        ("docs/conf.py", "docs"),
        ("pkg/docs/helper.py", None),
        ("setup.cfg", "non_python"),
    ],
)
def test_exclusion_reason(path, reason):
    assert exclusion_reason(path) == reason
    assert exclusions.exclusion_reason(path) == exclusion_reason(path)


def test_exclusion_sets_match_gold():
    assert exclusions.TEST_DIRS == TEST_DIRS
    assert exclusions.DOC_DIRS == DOC_DIRS


def test_apply_check_without_checkout(repo):
    git, base = repo
    assert git.apply_check(base, PATCH) == (True, "")
    ok, message = git.apply_check(base, PATCH.replace("-    return 1", "-    return 99"))
    assert ok is False
    assert "patch does not apply" in message or "error" in message


def test_apply_check_and_show_work_in_bare_clone(repo, tmp_path):
    git, base = repo
    bare = tmp_path / "bare.git"
    subprocess.run(["git", "clone", "-q", "--bare", str(git.path), str(bare)], check=True)
    bare_git = GitRepo(bare)
    assert bare_git.apply_check(base, PATCH) == (True, "")
    assert bare_git.show(base, "pkg/m.py") == MODULE.encode()


def test_rename_into_test_path_is_excluded(repo):
    git, base = repo
    patch = (
        "diff --git a/pkg/m.py b/tests/test_m.py\nsimilarity index 100%\n"
        "rename from pkg/m.py\nrename to tests/test_m.py\n"
    )
    rec = build_record(_task(base, patch), git, split="test", dataset_label="demo@rev")
    assert rec["files"] == []
    assert rec["excluded_files"] == [{"path": "pkg/m.py", "reason": "test_file"}]


def test_has_commit_distinguishes_missing_commit_from_broken_repo(repo, tmp_path):
    git, base = repo
    assert git.has_commit(base) is True
    assert git.has_commit("a" * 40) is False
    with pytest.raises(GitError, match="repozytorium"):
        GitRepo(tmp_path / "nie-ma").has_commit(base)


@pytest.mark.parametrize("bad", ["--output=/tmp/x", "HEAD", "abc", "g" * 40])
def test_commit_must_be_full_hex_sha(repo, bad):
    git, _ = repo
    with pytest.raises(GitError, match="sha"):
        git.show(bad, "pkg/m.py")
    with pytest.raises(GitError, match="sha"):
        git.apply_check(bad, PATCH)


def test_verify_sha256(tmp_path):
    p = tmp_path / "f.bin"
    p.write_bytes(b"abc")
    good = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    verify_sha256(p, good)
    with pytest.raises(DatasetError, match="sha256"):
        verify_sha256(p, "0" * 64)


class _FakeResponse:
    def __init__(self, body: bytes) -> None:
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self) -> bytes:
        return self.body


def _pin(body: bytes):
    import hashlib

    from anna_grep.harness.dataset import DatasetPin

    return DatasetPin("o/n", "r" * 40, "d/f.parquet", hashlib.sha256(body).hexdigest())


def test_fetch_never_leaves_bad_download_in_cache(tmp_path, monkeypatch):
    from anna_grep.harness import dataset

    pin = _pin(b"good")
    monkeypatch.setattr(dataset.urllib.request, "urlopen", lambda *a, **k: _FakeResponse(b"bad"))
    with pytest.raises(DatasetError, match="sha256"):
        dataset.fetch(pin, tmp_path)
    assert list(tmp_path.rglob("*.parquet*")) == []
    # Kolejna próba pobiera od nowa i przechodzi, bo zła kopia nie została w cache.
    monkeypatch.setattr(dataset.urllib.request, "urlopen", lambda *a, **k: _FakeResponse(b"good"))
    assert dataset.fetch(pin, tmp_path).read_bytes() == b"good"
