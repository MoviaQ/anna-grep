"""Blokada przecieku do ewaluacji i filtrowanie zadań treningowych (D-005).

Dane są syntetyczne: testy nie pobierają zbiorów i nie klonują repozytoriów.
"""

import pytest

from anna_grep.harness.dataset import PINS, Task
from anna_grep.train.tasks import (
    OverlapError,
    TrainingBuildError,
    VerifiedIndex,
    assert_no_overlap,
    filter_overlap,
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
