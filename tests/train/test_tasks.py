"""Blokada przecieku do ewaluacji i filtrowanie zadań treningowych (D-005).

Dane są syntetyczne: testy nie pobierają zbiorów i nie klonują repozytoriów.
"""

import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from anna_grep.harness.dataset import PINS, Task
from anna_grep.harness.git_repo import GitError
from anna_grep.train import tasks as tasks_mod
from anna_grep.train.tasks import (
    OverlapError,
    TrainingBuildError,
    VerifiedIndex,
    assert_no_overlap,
    build_training_gold,
    filter_overlap,
    load_verified_index,
    main,
    split_failures,
)

VERIFIED = VerifiedIndex(
    instance_ids=frozenset({"django__django-11099"}),
    repos=frozenset({"django/django"}),
)


def _task(instance_id: str, repo: str) -> Task:
    return Task(instance_id=instance_id, repo=repo, base_commit="0" * 40, patch="")


def test_blokada_lapie_wspolne_instance_id() -> None:
    tasks = [_task("django__django-11099", "pandas-dev/pandas")]
    with pytest.raises(OverlapError, match="django__django-11099"):
        assert_no_overlap(tasks, VERIFIED)


def test_blokada_lapie_wspolne_repo() -> None:
    tasks = [_task("django__django-99999", "django/django")]
    with pytest.raises(OverlapError, match="django/django"):
        assert_no_overlap(tasks, VERIFIED)


def test_blokada_nie_rozroznia_wielkosci_liter() -> None:
    with pytest.raises(OverlapError, match="instance_id"):
        assert_no_overlap([_task("Django__Django-11099", "pandas-dev/pandas")], VERIFIED)
    with pytest.raises(OverlapError, match="repo"):
        assert_no_overlap([_task("other__other-1", "DJANGO/Django")], VERIFIED)


def test_blokada_przepuszcza_rozladczne() -> None:
    tasks = [
        _task("pandas-dev__pandas-1", "pandas-dev/pandas"),
        _task("pydantic__pydantic-2", "pydantic/pydantic"),
    ]
    assert_no_overlap(tasks, VERIFIED)


def test_blokada_czyta_gotowe_rekordy_z_pliku() -> None:
    records = [{"instance_id": "pandas-dev__pandas-1", "repo": "django/django"}]
    with pytest.raises(OverlapError, match="repo w SWE-bench Verified"):
        assert_no_overlap(records, VERIFIED)


def test_filtrowanie_liczy_pominiecia_z_powodem() -> None:
    tasks = [
        _task("pandas-dev__pandas-1", "pandas-dev/pandas"),
        _task("django__django-11099", "django/django"),
        _task("moto__moto-3", "getmoto/moto"),
    ]
    kept, skipped = filter_overlap(tasks, VERIFIED)

    assert [task.instance_id for task in kept] == ["pandas-dev__pandas-1", "moto__moto-3"]
    assert len(skipped) == 1
    assert skipped[0].instance_id == "django__django-11099"
    assert skipped[0].repo == "django/django"
    assert skipped[0].reason == "instance_id i repo w SWE-bench Verified"


def test_filtrowanie_pomija_cale_repo_nawet_przy_nowym_id() -> None:
    tasks = [
        _task("django__django-99999", "django/django"),
        _task("pandas-dev__pandas-1", "pandas-dev/pandas"),
    ]
    kept, skipped = filter_overlap(tasks, VERIFIED)

    assert [task.instance_id for task in kept] == ["pandas-dev__pandas-1"]
    assert len(skipped) == 1
    assert skipped[0].reason == "repo w SWE-bench Verified"


def test_po_filtrowaniu_blokada_przechodzi() -> None:
    tasks = [
        _task("pandas-dev__pandas-1", "pandas-dev/pandas"),
        _task("django__django-11099", "django/django"),
    ]
    kept, skipped = filter_overlap(tasks, VERIFIED)

    assert len(skipped) == 1
    assert_no_overlap(kept, VERIFIED)


def test_pin_swegym_jest_przypiety() -> None:
    pin = PINS["swegym"]
    assert pin.name == "SWE-Gym/SWE-Gym"
    assert len(pin.revision) == 40
    assert pin.file.endswith(".parquet")
    assert len(pin.sha256) == 64


def test_bledy_budowania_to_jawne_pominiecia() -> None:
    repos = {"a__a-1": "a/a", "b__b-2": "b/b"}
    skips = split_failures(["a__a-1: patch się nie nakłada: error: x"], repos)
    assert [(s.instance_id, s.repo) for s in skips] == [("a__a-1", "a/a")]
    assert skips[0].reason == "patch się nie nakłada: error: x"


def test_blad_budowania_z_nieznanym_id_przerywa() -> None:
    with pytest.raises(TrainingBuildError, match="bez znanego zadania"):
        split_failures(["zzz: coś"], {"a__a-1": "a/a"})


# --- load_verified_index, build_training_gold i main() ------------------------------------


def test_load_verified_index_czyta_parquet_i_odrzuca_pusty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "verified.parquet"
    pq.write_table(
        pa.table({"instance_id": ["d__d-1"], "repo": ["d/d"]}),
        path,
    )
    monkeypatch.setattr(tasks_mod, "fetch", lambda _pin, _cache: path)
    index = load_verified_index(tmp_path)
    assert index == VerifiedIndex(frozenset({"d__d-1"}), frozenset({"d/d"}))

    empty = tmp_path / "empty.parquet"
    pq.write_table(
        pa.table({"instance_id": pa.array([], pa.string()), "repo": pa.array([], pa.string())}),
        empty,
    )
    monkeypatch.setattr(tasks_mod, "fetch", lambda _pin, _cache: empty)
    with pytest.raises(TrainingBuildError, match="pusty"):
        load_verified_index(tmp_path)


def test_build_training_gold_odrzuca_niedodatni_max_tasks(tmp_path: Path) -> None:
    with pytest.raises(TrainingBuildError, match="dodatnie"):
        build_training_gold(
            tmp_path / "out.jsonl", cache_dir=tmp_path, repos_dir=tmp_path, max_tasks=0
        )


def test_build_training_gold_zapisuje_jsonl_i_meta(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synthetic_tasks = [
        _task("django__django-11099", "django/django"),
        _task("pandas__pandas-2", "pandas-dev/pandas"),
        _task("pandas__pandas-1", "pandas-dev/pandas"),
    ]
    monkeypatch.setattr(tasks_mod, "fetch", lambda _pin, _cache: tmp_path / "dummy.parquet")
    monkeypatch.setattr(tasks_mod, "load_tasks", lambda _p: synthetic_tasks)
    monkeypatch.setattr(tasks_mod, "load_verified_index", lambda _c: VERIFIED)

    def fake_build_all(
        kept: list[Task], _repos: Path, _label: str, splits: dict[str, str]
    ) -> tuple[list[dict[str, Any]], list[str]]:
        assert [t.instance_id for t in kept] == ["pandas__pandas-1", "pandas__pandas-2"]
        record = {
            "instance_id": "pandas__pandas-1",
            "repo": "pandas-dev/pandas",
            "split": splits["pandas__pandas-1"],
            "eligible": True,
        }
        return [record], ["pandas__pandas-2: patch nie wchodzi"]

    monkeypatch.setattr(tasks_mod, "build_all", fake_build_all)
    out = tmp_path / "out" / "train-gold.jsonl"
    meta = build_training_gold(
        out, cache_dir=tmp_path / "cache", repos_dir=tmp_path / "repos", max_tasks=2
    )
    assert meta["records"] == 1
    assert meta["skipped_overlap"] == 1
    assert meta["skipped_build"] == ["pandas__pandas-2"]
    assert out.is_file()
    assert json.loads(out.with_suffix(".meta.json").read_text(encoding="utf-8")) == meta


def test_build_training_gold_bledy_gdy_nic_nie_zostalo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tasks_mod, "fetch", lambda _pin, _cache: tmp_path / "dummy.parquet")
    monkeypatch.setattr(
        tasks_mod, "load_tasks", lambda _p: [_task("django__django-11099", "django/django")]
    )
    monkeypatch.setattr(tasks_mod, "load_verified_index", lambda _c: VERIFIED)
    with pytest.raises(TrainingBuildError, match="nie zostało żadne zadanie"):
        build_training_gold(tmp_path / "out.jsonl", cache_dir=tmp_path, repos_dir=tmp_path)

    monkeypatch.setattr(
        tasks_mod, "load_tasks", lambda _p: [_task("pandas__pandas-1", "pandas-dev/pandas")]
    )
    monkeypatch.setattr(tasks_mod, "build_all", lambda *_a: ([], ["pandas__pandas-1: fail"]))
    with pytest.raises(TrainingBuildError, match="żadne zadanie nie zbudowało"):
        build_training_gold(tmp_path / "out.jsonl", cache_dir=tmp_path, repos_dir=tmp_path)


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (None, 0),
        (OverlapError("leak"), 1),
        (TrainingBuildError("brak"), 1),
        (GitError("git fail"), 1),
    ],
)
def test_main_kody_wyjscia(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    exc: Exception | None,
    expected: int,
) -> None:
    def fake_build(*_a: Any, **_kw: Any) -> dict[str, Any]:
        if exc is not None:
            raise exc
        return {}

    monkeypatch.setattr(tasks_mod, "build_training_gold", fake_build)
    assert main(["--out", str(tmp_path / "out.jsonl")]) == expected
