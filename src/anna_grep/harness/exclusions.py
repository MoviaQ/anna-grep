"""Reguły wykluczeń plików wspólne dla wzorca (`gold`) i baseline, bez `pyarrow` / `unidiff`.

Moduł wchodzi do odcisku D-030 (`FINGERPRINT_FILES`), bo kształtuje zawartość `gold.jsonl`.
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
