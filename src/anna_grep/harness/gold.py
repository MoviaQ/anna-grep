"""Budowa rekordu wzorca (gold) dla jednego zadania. Rekord nie zawiera kodu.

Zasady (D-006, D-015, D-025, D-028):
- wzorzec plików: pliki `.py` zmienione lub usunięte przez gold patch, bez testów i docs;
- nowe pliki pomijamy (nie da się ich znaleźć w `base_commit`);
- usunięty plik liczy się tylko na poziomie pliku;
- każdy pominięty plik trafia do `excluded_files` z powodem; nic nie znika po cichu;
- zadanie z liczbą plików wzorca spoza 1..5 ma `eligible: false` i powód.
"""

from collections import Counter
from pathlib import PurePosixPath
from typing import Any

from anna_grep.harness.dataset import Task
from anna_grep.harness.diff import FileDiff, parse_patch
from anna_grep.harness.git_repo import GitRepo
from anna_grep.harness.regions import (
    RegionError,
    Span,
    anchors_for,
    count_lines,
    find_spans,
    unit_for_insertion,
    unit_for_line,
)

MAX_SCORED_FILES = 5  # D-015: egzamin obejmuje zadania z 1–5 plikami we wzorcu
TEST_DIRS = {"test", "tests", "testing"}
DOC_DIRS = {"doc", "docs"}


class GoldError(Exception):
    """Patch nie zgadza się z plikiem w `base_commit` (np. linia poza plikiem)."""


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


def _span_dict(span: Span) -> dict[str, Any]:
    return {"start": span.start, "end": span.end, "kind": span.kind, "name": span.name}


def _line_gold(fd: FileDiff, path: str, source: bytes) -> tuple[dict[str, Any], str | None]:
    n_lines = count_lines(source)
    anchors = [anchors_for(ins.insert_before, n_lines) for ins in fd.insertions]
    out_of_file = [line for line in fd.changed_lines if not 1 <= line <= n_lines] + [
        ins.insert_before for ins in fd.insertions if not 1 <= ins.insert_before <= n_lines + 1
    ]
    if out_of_file:
        raise GoldError(f"{path}: linie {out_of_file} poza plikiem o {n_lines} liniach")

    entry: dict[str, Any] = {
        "n_lines": n_lines,
        "changed_lines": list(fd.changed_lines),
        "insertions": [{"before": b, "after": a} for b, a in anchors],
        "unit_kinds": {},
        "regions": [],
    }
    try:
        spans = find_spans(source)
    except RegionError as exc:
        # Wzorzec plików i linii zostaje; brakuje tylko regionów (precyzji linii).
        return entry, str(exc)

    kinds: Counter[str] = Counter()
    regions: set[Span] = set()
    for line in fd.changed_lines:
        kind, span = unit_for_line(spans, line)
        kinds[kind] += 1
        regions.add(span)
    for pair in anchors:
        kind, ins_spans = unit_for_insertion(spans, pair)
        kinds[kind] += 1
        regions.update(ins_spans)
    entry["unit_kinds"] = dict(sorted(kinds.items()))
    entry["regions"] = [_span_dict(s) for s in sorted(regions, key=lambda s: (s.start, s.end))]
    return entry, None


def plan_files(task: Task) -> tuple[list[FileDiff], list[dict[str, str]]]:
    """Pliki, które wchodzą do wzorca, i jawne wykluczenia z powodem (D-006)."""
    scored: list[FileDiff] = []
    excluded: list[dict[str, str]] = []
    for fd in parse_patch(task.patch):
        if fd.status == "added" or fd.old_path is None:
            excluded.append({"path": fd.new_path or "", "reason": "added_file"})
            continue
        path = fd.old_path
        # Przy zmianie nazwy sprawdzamy obie ścieżki: plik przeniesiony do testów to test.
        reason = exclusion_reason(path) or (
            exclusion_reason(fd.new_path) if fd.status == "renamed" and fd.new_path else None
        )
        if reason:
            excluded.append({"path": path, "reason": reason})
        else:
            scored.append(fd)
    return scored, excluded


def build_record(task: Task, repo: GitRepo, split: str, dataset_label: str) -> dict[str, Any]:
    files: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    planned, excluded = plan_files(task)

    for fd in planned:
        path = fd.old_path
        if path is None:
            raise GoldError("plan_files zwrócił plik bez starej ścieżki")

        # Czytamy plik także dla usuniętych: brak pliku w base_commit to błąd patcha.
        source = repo.show(task.base_commit, path)
        entry: dict[str, Any] = {"path": path, "status": fd.status}
        if fd.status == "renamed":
            entry["new_path"] = fd.new_path
        if fd.status == "deleted":
            entry.update(
                line_scored=False,
                n_lines=count_lines(source),
                changed_lines=[],
                insertions=[],
                unit_kinds={},
                regions=[],
            )
        else:
            line_entry, error = _line_gold(fd, path, source)
            # Bez regionów nie da się policzyć precyzji linii; plik nadal liczy się
            # w metryce plików, ale metryka linii musi go pominąć, a nie traktować
            # pustego zbioru regionów jako poprawnej odpowiedzi.
            entry.update(line_scored=error is None, **line_entry)
            if error:
                errors.append({"path": path, "reason": error})
        files.append(entry)

    if not files:
        ineligible = "no_scored_files"
    elif len(files) > MAX_SCORED_FILES:
        ineligible = "too_many_files"
    else:
        ineligible = None

    return {
        "instance_id": task.instance_id,
        "repo": task.repo,
        "base_commit": task.base_commit,
        "dataset": dataset_label,
        "split": split,
        "eligible": ineligible is None,
        "ineligible_reason": ineligible,
        "files": files,
        "excluded_files": excluded,
        "line_gold_errors": errors,
    }
