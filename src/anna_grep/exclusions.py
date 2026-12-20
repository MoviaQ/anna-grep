"""Reguły wykluczeń plików bez zależności od `pyarrow` / `unidiff`.

Tymczasowa kopia `anna_grep.harness.gold.exclusion_reason`: w tym środowisku nie ma pełnych
klonów SWE-bench Verified (`eval/repos/` zawiera tylko repozytoria SWE-Gym, a `eval/work/` ma
klony płytkie i bez `mwaskom/seaborn` oraz `pallets/flask`), więc nie da się tu przebudować
`eval/tasks/gold.jsonl` i uczciwie zaktualizować odcisku D-030.

Zaplanowane usunięcie długu (follow-up): przenieść do `anna_grep/harness/exclusions.py`,
dodać plik do `FINGERPRINT_FILES`, zaimportować w `gold.py` i przebudować wzorzec przez
`build_gold --dataset verified` (`gold_sha256` bez zmian). Do tego czasu zgodność obu kopii
sprawdza `tests/harness/test_gold.py`.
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
