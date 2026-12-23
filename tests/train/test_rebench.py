from __future__ import annotations

import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from anna_grep.train import rebench
from anna_grep.train.common import TrainingDataError

RENAME_TO_DOCS_PATCH = """diff --git a/pkg/mod.py b/docs/mod.rst
similarity index 100%
rename from pkg/mod.py
rename to docs/mod.rst
"""

GOOD_PATCH = """diff --git a/pkg/mod.py b/pkg/mod.py
index 1111111..2222222 100644
--- a/pkg/mod.py
+++ b/pkg/mod.py
@@ -1,2 +1,2 @@
-x = 1
+x = 2
 y = 3
"""


def _row(
    instance_id: str,
    repo: str,
    *,
    license_name: str | None = "MIT License",
    issue_score: int = 0,
    difficulty_score: int = 1,
    statement: str = (
        "Bug when parsing values in pkg parser: expected integer result, "
        "got None instead on valid input."
    ),
    patch: str = GOOD_PATCH,
) -> dict[str, Any]:
    return {
        "instance_id": instance_id,
        "repo": repo,
        "base_commit": "a" * 40,
        "patch": patch,
        "problem_statement": statement,
        "license_name": license_name,
        "meta": {
            "llm_score": {"issue_text_score": issue_score, "difficulty_score": difficulty_score}
        },
    }


def test_exclusion_catches_renamed_repo_by_basename() -> None:
    index = rebench.build_exclusion_index(
        [{"instance_id": "vylor__rioxarray-1", "repo": "vylor/rioxarray"}]
    )
    assert (
        rebench.exclusion_reason_for_row(_row("corteva__rioxarray-2", "corteva/rioxarray"), index)
        == "excluded_repo_name"
    )
    assert rebench.exclusion_reason_for_row(_row("other__pkg-1", "other/pkg"), index) is None


def test_quality_rejects_github_line_link_and_bad_scores() -> None:
    link = (
        "See https://github.com/org/repo/blob/abc123/pkg/mod.py#L42 "
        "for the exact buggy line in the code."
    )
    assert rebench.quality_reject_reason(_row("a-1", "org/a", statement=link)) == "github_line_link"
    assert (
        rebench.quality_reject_reason(_row("a-2", "org/a", issue_score=2)) == "bad_issue_text_score"
    )
    assert (
        rebench.quality_reject_reason(_row("a-3", "org/a", difficulty_score=-1))
        == "bad_difficulty_score"
    )
    assert (
        rebench.quality_reject_reason(_row("a-4", "org/a", license_name=None)) == "missing_license"
    )
    assert (
        rebench.quality_reject_reason(_row("a-5", "org/a", license_name="GPL-3.0"))
        == "non_permissive_license"
    )
    assert (
        rebench.quality_reject_reason(_row("a-6", "org/a", statement="too short"))
        == "short_statement"
    )
    assert rebench.quality_reject_reason(_row("a-7", "org/a")) is None


def test_select_candidate_pools_caps_per_repo_and_splits_disjoint_val() -> None:
    rows = [_row(f"org__a-{i}", "org/a") for i in range(6)]
    rows += [_row(f"org__b-{i}", "org/b") for i in range(3)]
    rows += [_row(f"org__c-{i}", "org/c") for i in range(3)]
    index = rebench.build_exclusion_index([])

    train_pool, val_pool, reasons = rebench.select_candidate_pools(
        rows, index, max_per_repo=4, val_target=3, val_buffer_multiplier=1.0, seed=0
    )

    assert reasons["over_repo_cap"] == 2
    assert len({r["repo"] for r in train_pool} & {r["repo"] for r in val_pool}) == 0
    assert len(val_pool) >= 3
    assert len(val_pool) + len(train_pool) == 10


def test_assert_disjoint_rejects_shared_repo_between_train_and_val() -> None:
    index = rebench.build_exclusion_index([])
    train = [{"instance_id": "a-1", "repo": "org/a"}]
    val = [{"instance_id": "a-2", "repo": "org/a"}]
    with pytest.raises(TrainingDataError, match="train_val_shared_repos"):
        rebench.assert_disjoint(train, val, index)


def test_build_split_skips_failures_and_stops_at_target() -> None:
    rows = [_row(f"org__a-{i}", "org/a") for i in range(4)]

    def fake_builder(row: Mapping[str, Any], split: str, label: str):
        if row["instance_id"] == "org__a-1":
            return None, "fetch_failed"
        return {"instance_id": row["instance_id"], "repo": row["repo"], "split": split}, None

    records, failures = rebench.build_split(
        rows,
        target=2,
        split="rebench_val",
        dataset_label="rebench@test",
        workers=2,
        builder=fake_builder,
    )
    assert len(records) == 2
    assert failures["fetch_failed"] == 1


def test_verify_and_build_record_catches_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=kwargs["timeout"])
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(rebench.subprocess, "run", fake_run)
    record, reason = rebench.verify_and_build_record(_row("a-1", "org/a"), "rebench_val", "lbl")
    assert record is None
    assert reason == "fetch_timeout"


def test_quality_uses_plan_files_for_rename_to_docs() -> None:
    row = _row("a-1", "org/a", patch=RENAME_TO_DOCS_PATCH)
    assert rebench.scored_file_count(row) == 0
    assert rebench.quality_reject_reason(row) == "ineligible_file_count"


def test_permissive_license_uses_normalized_allowlist() -> None:
    assert rebench.is_permissive_license("Creative Commons Zero v1.0 Universal")
    assert rebench.is_permissive_license("PostgreSQL License")
    assert rebench.is_permissive_license("Expat License")
    assert rebench.is_permissive_license("Academic Free License 3.0")
    assert not rebench.is_permissive_license("Mozilla Public License 2.0")
    assert not rebench.is_permissive_license("not MIT")


def test_main_raises_when_target_not_reached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    parquet = tmp_path / "filtered.parquet"
    pq.write_table(pa.Table.from_pylist([_row("org__a-1", "org/a")]), parquet)
    monkeypatch.setattr(rebench, "fetch", lambda _pin, _cache: parquet)
    monkeypatch.setattr(
        rebench, "load_exclusion_index", lambda _c, _f: rebench.build_exclusion_index([])
    )
    monkeypatch.setattr(rebench, "build_split", lambda *a, **kw: ([], rebench.Counter()))

    assert rebench.DEFAULT_TRAIN_TARGET == 2000
    with pytest.raises(TrainingDataError, match="rebench_train"):
        rebench.main(
            [
                "--cache",
                str(tmp_path),
                "--train-out",
                str(tmp_path / "train.jsonl"),
                "--val-out",
                str(tmp_path / "val.jsonl"),
                "--val-target",
                "0",
                "--train-target",
                "2",
            ]
        )
