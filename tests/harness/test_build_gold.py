"""Testy budowy gold: klonowanie, składanie rekordów i zapis z metadanymi."""

import hashlib
import json
from pathlib import Path

import anna_grep.harness.build_gold as build_gold
from anna_grep.harness.dataset import Task
from anna_grep.harness.git_repo import GitRepo

TASK = Task(
    instance_id="demo__demo-1",
    repo="demo/demo",
    base_commit="a" * 40,
    patch=(
        "diff --git a/m.py b/m.py\n--- a/m.py\n+++ b/m.py\n"
        "@@ -1,2 +1,2 @@\n def f():\n-    return 1\n+    return 2\n"
    ),
)


class FakeRepo:
    def __init__(self, *, commit: bool = True, applies: bool = True) -> None:
        self.commit = commit
        self.applies = applies

    def has_commit(self, commit: str) -> bool:
        return self.commit

    def apply_check(self, commit: str, patch: str) -> tuple[bool, str]:
        return self.applies, "" if self.applies else "nie nakłada się"

    def show(self, commit: str, path: str) -> bytes:
        return b"def f():\n    return 1\n"


def test_repo_dir_is_stable_for_slashed_names(tmp_path):
    assert build_gold.repo_dir(tmp_path, "django/django") == tmp_path / "django__django.git"


def test_ensure_clone_reuses_existing_repository(tmp_path, monkeypatch):
    path = build_gold.repo_dir(tmp_path, "demo/demo")
    path.mkdir(parents=True)
    calls: list[tuple] = []
    monkeypatch.setattr(build_gold.subprocess, "run", lambda *args, **kwargs: calls.append(args))
    repo = build_gold.ensure_clone(tmp_path, "demo/demo")
    assert isinstance(repo, GitRepo)
    assert calls == []


def test_ensure_clone_clones_missing_repository(tmp_path, monkeypatch):
    calls: list[list[str]] = []
    monkeypatch.setattr(build_gold.subprocess, "run", lambda args, **kwargs: calls.append(args))
    build_gold.ensure_clone(tmp_path, "demo/demo")
    assert calls[0][:3] == ["git", "clone", "-q"]
    assert calls[0][4] == "https://github.com/demo/demo.git"


def test_build_all_collects_records(tmp_path, monkeypatch):
    monkeypatch.setattr(build_gold, "ensure_clone", lambda root, repo: FakeRepo())
    records, failures = build_gold.build_all(
        [TASK], tmp_path, "demo@rev", {TASK.instance_id: "test"}
    )
    assert failures == []
    [record] = records
    assert record["instance_id"] == TASK.instance_id
    assert record["files"][0]["changed_lines"] == [2]
    assert record["eligible"] is True


def test_build_all_reports_missing_commit_and_failed_patch(tmp_path, monkeypatch):
    monkeypatch.setattr(build_gold, "ensure_clone", lambda root, repo: FakeRepo(commit=False))
    _, failures = build_gold.build_all([TASK], tmp_path, "demo@rev", {TASK.instance_id: "test"})
    assert "brak commita" in failures[0]

    monkeypatch.setattr(build_gold, "ensure_clone", lambda root, repo: FakeRepo(applies=False))
    _, failures = build_gold.build_all([TASK], tmp_path, "demo@rev", {TASK.instance_id: "test"})
    assert failures[0].endswith("nie nakłada się")


def test_main_writes_gold_and_matching_meta(tmp_path, monkeypatch):
    out = tmp_path / "tasks" / "gold_lite.jsonl"
    record = {"instance_id": TASK.instance_id, "split": "lite", "files": []}
    calls: list[tuple] = []
    monkeypatch.setattr(build_gold, "fetch", lambda pin, cache: tmp_path / "data.parquet")
    monkeypatch.setattr(build_gold, "load_tasks", lambda path: [TASK])

    def fake_build_all(*args):
        calls.append(args)
        return [record], []

    monkeypatch.setattr(build_gold, "build_all", fake_build_all)
    rc = build_gold.main(
        [
            "--dataset",
            "lite",
            "--cache",
            str(tmp_path / "cache"),
            "--repos",
            str(tmp_path / "repos"),
            "--out",
            str(out),
        ]
    )
    assert rc == 0
    assert calls[0][0] == [TASK]
    assert calls[0][2] == build_gold.PINS["lite"].label
    assert calls[0][3] == {TASK.instance_id: "lite"}
    gold_bytes = out.read_bytes()
    meta = json.loads(out.with_suffix(".meta.json").read_text(encoding="utf-8"))
    assert meta["records"] == 1
    assert meta["splits"] == {"lite": 1}
    assert meta["gold_sha256"] == hashlib.sha256(gold_bytes).hexdigest()
    assert len(meta["fingerprint"]) == 64


def test_main_writes_nothing_when_any_task_fails(tmp_path, monkeypatch):
    out = tmp_path / "gold_lite.jsonl"
    monkeypatch.setattr(build_gold, "fetch", lambda pin, cache: tmp_path / "data.parquet")
    monkeypatch.setattr(build_gold, "load_tasks", lambda path: [TASK])
    monkeypatch.setattr(build_gold, "build_all", lambda *args: ([], ["boom"]))
    rc = build_gold.main(
        [
            "--dataset",
            "lite",
            "--cache",
            str(tmp_path / "cache"),
            "--repos",
            str(tmp_path / "repos"),
            "--out",
            str(out),
        ]
    )
    assert rc == 1
    assert not out.exists()
    assert not Path(out).with_suffix(".meta.json").exists()
