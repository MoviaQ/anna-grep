"""Reguły wykluczeń plików bez zależności od `pyarrow` / `unidiff`.

Odzwierciedla `anna_grep.harness.gold.exclusion_reason` (nie zmieniamy `gold.py`, bo jego surowe
bajty są objęte odciskiem D-030 w `gold.meta.json` i `eval/cache/train-gold-*.meta.json`).
Zgodność obu definicji pilnuje test w `tests/baselines/test_rg_baseline.py`.
"""

from __future__ import annotations

from pathlib import PurePosixPath

TEST_DIRS = frozenset({"test", "tests", "testing"})
DOC_DIRS = frozenset({"doc", "docs"})


def exclusion_reason(path: str) -> str | None:
    """Powód pominięcia pliku we wzorcu albo None, gdy plik się liczy."""
    p = PurePosixPath(path)
    if p.suffix != ".py":
        return "non_python"
    if p.parts[0] in DOC_DIRS:
        return "docs"
    if (
        TEST_DIRS.intersection(p.parts[:-1])
        or p.name.startswith("test_")
        or p.name.endswith("_test.py")
        or p.name == "conftest.py"
    ):
        return "test_file"
    return None
