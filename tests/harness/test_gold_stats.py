"""Testy pomiarów zbioru i gold: percentyle, patche, podsumowanie rekordu."""

from anna_grep.harness.dataset import Task
from anna_grep.harness.gold_stats import describe, gold_stats, patch_stats, pct


def test_pct_uses_nearest_rank_and_real_values():
    values = [10, 20, 30, 40]
    assert pct(values, 50) == 20
    assert pct(values, 90) == 40
    assert pct([7], 1) == 7


def test_describe_reports_median_and_tail():
    text = describe([1, 2, 3, 4, 100])
    assert text == "mediana 3, p90 100, p95 100, max 100"


def _task(patch: str) -> Task:
    return Task(instance_id="demo__demo-1", repo="demo/demo", base_commit="a" * 40, patch=patch)


def test_patch_stats_counts_files_hunks_and_additions():
    patch = (
        "diff --git a/m.py b/m.py\n--- a/m.py\n+++ b/m.py\n"
        "@@ -1,2 +1,3 @@\n a\n+b\n c\n"
        "diff --git a/new.py b/new.py\nnew file mode 100644\n--- /dev/null\n+++ b/new.py\n"
        "@@ -0,0 +1 @@\n+x = 1\n"
    )
    text = "\n".join(patch_stats([_task(patch)]))
    assert "zadań: 1" in text
    assert "nowe pliki: 1, usunięte: 0" in text
    assert "tylko z dopisaniami: 2" in text
    assert "zadania bez żadnej usuniętej/zmienionej starej linii: 1" in text


def _record(instance_id: str, *, eligible: bool = True, kinds: dict | None = None) -> dict:
    kinds = kinds or {"function": 1}
    return {
        "instance_id": instance_id,
        "split": "dev-tune",
        "eligible": eligible,
        "ineligible_reason": None if eligible else "too_many_files",
        "files": [
            {
                "unit_kinds": kinds,
                "regions": [
                    {"start": 1, "end": 4, "kind": next(iter(kinds)), "name": "f"},
                ],
                "line_scored": True,
            }
        ],
        "excluded_files": [{"path": "docs/x.py", "reason": "docs"}],
        "line_gold_errors": [],
    }


def test_gold_stats_summarizes_units_regions_and_splits():
    records = [_record("a"), _record("b", kinds={"class": 1}), _record("c", eligible=False)]
    text = "\n".join(gold_stats(records))
    assert "rekordów: 3, eligible: 2" in text
    assert "podział: {'dev-tune': 3}" in text
    assert "| function | 1 |" in text
    assert "| class | 1 |" in text
    assert "Zadania, w których wszystkie jednostki leżą w funkcjach: 1 z 2" in text
    assert "mediana 4" in text
