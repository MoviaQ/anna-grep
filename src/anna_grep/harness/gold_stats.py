"""Pomiary zbioru i wzorca: podstawa limitu z D-015 i reguły regionu z D-025.

Użycie:

    uv run python -m anna_grep.harness.gold_stats > eval/tasks/gold_stats.md

Część „patch” liczy prosto z patchy (do porównania z liczbami z 2026-12-04), część
„gold” z `eval/tasks/gold.jsonl`.
"""

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from unidiff.patch import PatchSet

from anna_grep.harness.dataset import PINS, Task, fetch, load_tasks


def pct(values: list[int], q: float) -> int:
    """Percentyl metodą „najbliższej rangi”: zawsze wartość, która wystąpiła w danych."""
    ordered = sorted(values)
    rank = max(1, -(-len(ordered) * q // 100))  # sufit bez importu math
    return ordered[int(rank) - 1]


def describe(values: list[int]) -> str:
    return (
        f"mediana {statistics.median(values):g}, p90 {pct(values, 90)}, "
        f"p95 {pct(values, 95)}, max {max(values)}"
    )


def patch_stats(tasks: list[Task]) -> list[str]:
    files_per_task, lines_per_task = [], []
    hunks = add_only_hunks = no_old_line_tasks = 0
    new_files = deleted_files = non_py = 0
    for task in tasks:
        patch = PatchSet(task.patch)
        files_per_task.append(len(patch))
        lines_per_task.append(sum(f.added + f.removed for f in patch))
        new_files += sum(f.is_added_file for f in patch)
        deleted_files += sum(f.is_removed_file for f in patch)
        non_py += sum(not f.path.endswith(".py") for f in patch)
        no_old_line_tasks += all(f.removed == 0 for f in patch)
        for f in patch:
            hunks += len(f)
            add_only_hunks += sum(h.removed == 0 for h in f)
    return [
        "## Patche (do porównania z pomiarem regexami z 2026-12-04)",
        "",
        f"- zadań: {len(tasks)}",
        f"- zadania z 1 plikiem: {files_per_task.count(1)}; z ≤2: "
        f"{sum(n <= 2 for n in files_per_task)}; z ≤5: {sum(n <= 5 for n in files_per_task)}; "
        f"max plików: {max(files_per_task)}",
        f"- zmienione linie (+/−) na zadanie: {describe(lines_per_task)}",
        f"- hunki: {hunks}, w tym tylko z dopisaniami: {add_only_hunks}",
        f"- zadania bez żadnej usuniętej/zmienionej starej linii: {no_old_line_tasks}",
        f"- nowe pliki: {new_files}, usunięte: {deleted_files}, pliki inne niż .py: {non_py}",
        "",
    ]


LINE_THRESHOLDS = (100, 200, 300)  # D-029: progi, dla których raportujemy wyniki


def _fits(values: list[int]) -> str:
    shares = [f"{100 * sum(v <= k for v in values) / len(values):.0f}%" for k in LINE_THRESHOLDS]
    return "/".join(shares) + " (progi " + "/".join(map(str, LINE_THRESHOLDS)) + " linii)"


def gold_stats(records: list[dict[str, Any]]) -> list[str]:
    eligible = [r for r in records if r["eligible"]]
    excluded = Counter(e["reason"] for r in records for e in r["excluded_files"])
    ineligible = Counter(r["ineligible_reason"] for r in records if not r["eligible"])
    errors = [
        (r["instance_id"], e["path"], e["reason"]) for r in records for e in r["line_gold_errors"]
    ]
    splits = Counter(r["split"] for r in records)

    kinds: Counter[str] = Counter()
    tasks_with_kind: Counter[str] = Counter()
    region_sizes: dict[str, list[int]] = {}
    region_lines_per_task: list[int] = []
    function_lines_per_task: list[int] = []
    files_per_task: list[int] = []
    tasks_function_only = 0
    for r in eligible:
        files_per_task.append(len(r["files"]))
        task_kinds: Counter[str] = Counter()
        total = function_total = 0
        for f in r["files"]:
            task_kinds.update(f["unit_kinds"])
            # Regiony mogą się nakładać (kotwica w instrukcji), więc liczymy sumę linii
            # jako rozmiar zbioru linii, a nie sumę długości.
            covered: set[int] = set()
            covered_functions: set[int] = set()
            for reg in f["regions"]:
                size = reg["end"] - reg["start"] + 1
                region_sizes.setdefault(reg["kind"], []).append(size)
                covered.update(range(reg["start"], reg["end"] + 1))
                if reg["kind"] == "function":
                    covered_functions.update(range(reg["start"], reg["end"] + 1))
            total += len(covered)
            function_total += len(covered_functions)
        kinds.update(task_kinds)
        tasks_with_kind.update(task_kinds.keys())
        tasks_function_only += set(task_kinds) == {"function"}
        region_lines_per_task.append(total)
        function_lines_per_task.append(function_total)

    units = sum(kinds.values())
    lines = [
        "## Gold",
        "",
        f"- rekordów: {len(records)}, eligible: {len(eligible)}; niekwalifikowane: "
        f"{dict(ineligible) or 'brak'}",
        f"- podział: {dict(sorted(splits.items()))}",
        f"- pominięte pliki wg powodu: {dict(excluded) or 'brak'}",
        f"- pliki, których `ast` nie przeczytał: {len(errors)}",
        *[f"  - {iid} `{path}`: {reason}" for iid, path, reason in errors],
        f"- pliki wzorca na zadanie (eligible): {describe(files_per_task)}",
        "",
        "### Jednostki wzorca wg rodzaju (D-025, D-028)",
        "",
        "| rodzaj | jednostek | % jednostek | zadań z ≥1 taką jednostką |",
        "|---|---|---|---|",
        *[
            f"| {k} | {kinds[k]} | {100 * kinds[k] / units:.1f}% | {tasks_with_kind[k]} |"
            for k in ("function", "class", "module", "boundary")
        ],
        "",
        f"Zadania, w których wszystkie jednostki leżą w funkcjach: {tasks_function_only} "
        f"z {len(eligible)}.",
        "",
        "### Wielkość regionów wg rodzaju (D-028), w liniach",
        "",
        *[f"- {kind}: {describe(sizes)}" for kind, sizes in sorted(region_sizes.items())],
        "",
        "### Suma linii regionów na zadanie (podstawa progów D-029)",
        "",
        f"- wszystkie regiony: {describe(region_lines_per_task)}; mieści się w "
        f"{_fits(region_lines_per_task)} zadań",
        f"- same regiony-funkcje: {describe(function_lines_per_task)}; mieści się w "
        f"{_fits(function_lines_per_task)} zadań",
        "",
    ]
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold", type=Path, default=Path("eval/tasks/gold.jsonl"))
    parser.add_argument("--cache", type=Path, default=Path("eval/cache"))
    args = parser.parse_args(argv)
    pin = PINS["verified"]
    tasks = load_tasks(fetch(pin, args.cache))
    with args.gold.open(encoding="utf-8") as fh:
        records = [json.loads(line) for line in fh]
    report = [f"# Pomiary SWE-bench Verified ({pin.label})", "", *patch_stats(tasks)]
    report += gold_stats(records)
    sys.stdout.write("\n".join(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
