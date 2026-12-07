"""Testy na pełnych danych. Wymagają pobranego zbioru i klonów, więc CI ich nie uruchamia.

Uruchomienie (najpierw `uv run python -m anna_grep.harness.build_gold`):

    uv run pytest -m data
"""

import json
from pathlib import Path

import pytest

from anna_grep.harness.build_gold import build_all, repo_dir
from anna_grep.harness.dataset import PINS, fetch, load_tasks
from anna_grep.harness.split import assign_splits

pytestmark = pytest.mark.data

ROOT = Path(__file__).resolve().parents[2]
REPOS = ROOT / "eval" / "repos"
GOLD = ROOT / "eval" / "tasks" / "gold.jsonl"


@pytest.fixture(scope="module")
def tasks():
    loaded = load_tasks(fetch(PINS["verified"], ROOT / "eval" / "cache"))
    missing = sorted({t.repo for t in loaded if not repo_dir(REPOS, t.repo).exists()})
    # Celowo błąd, nie `skip`: ktoś, kto uruchamia `-m data`, chce wyniku, a nie pominięcia.
    assert not missing, f"brak klonów w {REPOS}: {missing}"
    return loaded


def test_every_patch_applies_and_committed_gold_is_reproducible(tasks):
    splits = assign_splits((t.repo, t.instance_id) for t in tasks)
    records, failures = build_all(tasks, REPOS, PINS["verified"].label, splits)
    assert failures == []
    assert len(records) == 500
    with GOLD.open(encoding="utf-8") as fh:
        committed = [json.loads(line) for line in fh]
    assert committed == records
