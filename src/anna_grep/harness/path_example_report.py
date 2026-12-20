"""Raport badania D-042: czy przykład ścieżki w prompcie zmienia wymyślone ścieżki i F1 plików.

Użycie:

    uv run python -m anna_grep.harness.path_example_report \\
        eval/results/agent-*-dev-tune-path-*.predictions.jsonl --out eval/results/d042.md

Dla każdego przebiegu: F1 plików [95% CI], awarie, ścieżki spoza repozytorium (w `finish`
i w argumentach `read`/`grep`) oraz dosłowne kopie obu przykładów: stałego `src/app.py`
i pierwszego pliku `.py` z katalogu głównego. Kopie liczymy we wszystkich wariantach, więc
wariant bez przykładu daje poziom bazowy. Przykład z repozytorium bywa poprawną odpowiedzią,
dlatego kopie należące do wzorca są podane osobno. Na koniec różnica F1 plików parami
(wariant minus `none` tego samego modelu, te same zadania), z przedziałem z bootstrapu po
repozytoriach. Każde zadanie jest sprawdzane na drzewie w jego `base_commit`. Bez przebiegu
`repo` przykładu z repozytorium nie liczymy (kolumna „—”), więc drzewo nie musi mieć pliku `.py`.

Zadanie pominięte w którymkolwiek przebiegu (status `skipped`: wariant `repo` bez pliku `.py`
w katalogu głównym) wypada ze wszystkich przebiegów, więc porównanie idzie na tych samych
zadaniach; raport wymienia pominięte.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from statistics import fmean
from typing import Any, NamedTuple

from anna_grep.harness.checkout import checkout
from anna_grep.harness.path_example import (
    FIXED_PATH_EXAMPLE,
    PATH_EXAMPLE_MODES,
    PathExampleUnavailable,
    repo_path_example,
)
from anna_grep.harness.run_baseline import AGENT_LIMITS
from anna_grep.harness.score import predictions_from_records
from anna_grep.harness.scoring import (
    GoldTask,
    ScoringError,
    TaskScore,
    cluster_bootstrap_ci,
    load_gold,
    score_run,
    summarize,
)
from anna_grep.tools import RepoTools

ROOT = Path(__file__).resolve().parents[3]
_PATH_TOOLS = ("read", "grep")


def mentions(record: dict[str, Any]) -> list[tuple[str, str]]:
    """Ścieżki napisane przez model: jawne `path` w `read`/`grep` i ścieżki w `finish`.

    Pomija `glob` (wzorzec, nie ścieżka), domyślne `.` w `grep` i argumenty, które nie są
    poprawnym JSON-em (te liczy raport `score` jako nieczytelne odpowiedzi).
    """
    out: list[tuple[str, str]] = []
    for turn in record["trace"]["turns"]:
        for call in turn["calls"]:
            if call["name"] not in (*_PATH_TOOLS, "finish"):
                continue
            try:
                args = json.loads(call["arguments"])
            except (json.JSONDecodeError, TypeError):
                continue
            if not isinstance(args, dict):
                continue
            if call["name"] in _PATH_TOOLS:
                if isinstance(args.get("path"), str):
                    out.append(("tool", args["path"]))
                continue
            locations = args.get("locations")
            if isinstance(locations, list):
                out.extend(
                    ("finish", item["path"])
                    for item in locations
                    if isinstance(item, dict) and isinstance(item.get("path"), str)
                )
    return out


def _exists(tree: Path, path: str) -> bool:
    if Path(path).is_absolute():
        return False
    target = (tree / path).resolve()
    return target.is_relative_to(tree.resolve()) and target.exists()


def count_paths(
    record: dict[str, Any], tree: Path, gold_paths: frozenset[str], repo_example: str | None
) -> Counter[str]:
    """`repo_example=None`: żaden przebieg nie ma wariantu `repo`, kopii z repo nie liczymy."""
    examples = {"fixed": FIXED_PATH_EXAMPLE, "repo": repo_example}
    counts: Counter[str] = Counter()
    for source, path in mentions(record):
        counts[f"{source}_total"] += 1
        counts[f"{source}_missing"] += not _exists(tree, path)
        for label, example in examples.items():
            if example is not None and path == example:
                counts[f"{source}_copy_{label}"] += 1
                counts[f"{source}_copy_{label}_gold"] += path in gold_paths
    return counts


class Diff(NamedTuple):
    mean: float
    ci_low: float
    ci_high: float


def paired_diff(
    run: dict[str, dict[int | None, TaskScore]],
    base: dict[str, dict[int | None, TaskScore]],
    tasks: list[GoldTask],
) -> Diff:
    """Średnia różnica F1 plików (bez progu linii) na tych samych zadaniach, CI po repozytoriach."""
    ids = {t.instance_id for t in tasks}
    if run.keys() != ids or base.keys() != ids:
        raise ScoringError("przebiegi do porównania obejmują różne zadania")
    by_repo: dict[str, list[float]] = {}
    for t in tasks:
        delta = run[t.instance_id][None].files.f1 - base[t.instance_id][None].files.f1
        by_repo.setdefault(t.repo, []).append(delta)
    low, high = cluster_bootstrap_ci(by_repo)
    return Diff(fmean(v for vs in by_repo.values() for v in vs), low, high)


def common_task_ids(runs: list[list[dict[str, Any]]]) -> tuple[set[str], set[str]]:
    """(zadania wspólne, zadania pominięte w którymkolwiek przebiegu)."""
    all_ids = [{r["instance_id"] for r in records} for records in runs]
    if any(ids != all_ids[0] for ids in all_ids):
        raise ScoringError("przebiegi obejmują różne zadania")
    skipped = {r["instance_id"] for records in runs for r in records if r["status"] == "skipped"}
    return all_ids[0] - skipped, skipped


@dataclass
class Run:
    path: Path
    model: str
    variant: str
    records: list[dict[str, Any]]
    scores: dict[str, dict[int | None, TaskScore]]
    counts: Counter[str] = field(default_factory=Counter)


def _read_run(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    meta_path = path.with_name(path.name.replace(".predictions.jsonl", ".meta.json"))
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    # W meta `path_example` to tryb (`none`/`fixed`/`repo`), w rekordzie sam przykład albo null.
    if "path_example" not in meta:
        raise ScoringError(f"{meta_path.name}: brak pola path_example (przebieg sprzed D-042)")
    if meta["path_example"] not in PATH_EXAMPLE_MODES:
        raise ScoringError(f"{meta_path.name}: nieznany wariant {meta['path_example']!r}")
    if meta["max_tasks"] is not None:
        raise ScoringError(f"{path.name}: przebieg niepełny (max_tasks={meta['max_tasks']})")
    records = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
    return meta, records


def _f(x: float) -> str:
    return f"{x:.3f}"


def _copies(c: Counter[str], label: str) -> str:
    return ", ".join(
        f"{c[f'{src}_copy_{label}']} ({c[f'{src}_copy_{label}_gold']})"
        for src in ("finish", "tool")
    )


TreeOf = Callable[[GoldTask], Path]


def _repo_example(task: GoldTask, tree: Path) -> str:
    try:
        return repo_path_example(RepoTools(tree, AGENT_LIMITS))
    except PathExampleUnavailable as exc:
        raise ScoringError(f"{task.instance_id}: {exc}") from exc


def report(paths: list[Path], gold_path: Path, tree_of: TreeOf) -> str:
    """`tree_of` daje drzewo repozytorium zadania w jego `base_commit` (w CLI: `checkout`)."""
    loaded = [_read_run(p) for p in paths]
    keep, skipped = common_task_ids([records for _, records in loaded])
    tasks = [t for t in load_gold(gold_path, "dev-tune") if t.instance_id in keep]
    if len(tasks) != len(keep):
        raise ScoringError("przebiegi zawierają zadania spoza dev-tune")
    runs = []
    for path, (meta, records) in zip(paths, loaded, strict=True):
        kept_records = [r for r in records if r["instance_id"] in keep]
        preds = predictions_from_records(kept_records)
        runs.append(
            Run(path, meta["system"], meta["path_example"], kept_records, score_run(preds, tasks))
        )
    keys = [(r.model, r.variant) for r in runs]
    if len(set(keys)) != len(keys):
        raise ScoringError(f"powtórzony przebieg (model, wariant): {keys}")

    with_repo = any(r.variant == "repo" for r in runs)
    for task in tasks:
        tree = tree_of(task)
        repo_example = _repo_example(task, tree) if with_repo else None
        for run in runs:
            record = next(x for x in run.records if x["instance_id"] == task.instance_id)
            recorded = record.get("path_example")
            expected = {"none": None, "fixed": FIXED_PATH_EXAMPLE, "repo": repo_example}
            if recorded != expected[run.variant]:
                raise ScoringError(
                    f"{run.path.name} {task.instance_id}: przykład {recorded!r}, "
                    f"oczekiwano {expected[run.variant]!r}"
                )
            run.counts += count_paths(record, tree, task.paths, repo_example)

    lines = [
        "# D-042: przykład ścieżki w prompcie",
        "",
        f"Podział `dev-tune`, {len(tasks)} zadań wspólnych dla wszystkich przebiegów. "
        "F1 plików bez progu linii, [95% CI, bootstrap po repozytoriach].",
        f"Pominięte (wariant `repo` bez pliku `.py` w katalogu głównym): "
        f"{', '.join(sorted(skipped)) or 'brak'}.",
        "Ścieżki: spoza repozytorium / wszystkie. Kopie: łącznie (w tym należące do wzorca).",
        "",
        "| model | wariant | F1 plików | awarie | `finish`: spoza repo | `read`/`grep`: spoza "
        "repo | kopie `src/app.py` (`finish`, narzędzia) | kopie przykładu z repo "
        "(`finish`, narzędzia) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for run in runs:
        c = run.counts
        s = summarize({k: v[None] for k, v in run.scores.items()}, tasks, lambda x: x.files.f1)
        failed = sum(r["status"] == "failed" for r in run.records)
        lines.append(
            f"| {run.model} | {run.variant} | {_f(s.mean)} [{_f(s.ci_low)}, {_f(s.ci_high)}] "
            f"| {failed} | {c['finish_missing']} / {c['finish_total']} "
            f"| {c['tool_missing']} / {c['tool_total']} "
            f"| {_copies(c, 'fixed')} | {_copies(c, 'repo') if with_repo else '—'} |"
        )

    lines += ["", "## Różnica F1 plików parami (wariant − `none`)", ""]
    lines += ["| model | wariant | różnica [95% CI] |", "|---|---|---|"]
    for run in runs:
        base = next((b for b in runs if b.model == run.model and b.variant == "none"), None)
        if run.variant == "none" or base is None:
            continue
        d = paired_diff(run.scores, base.scores, tasks)
        lines.append(
            f"| {run.model} | {run.variant} | {d.mean:+.3f} [{d.ci_low:+.3f}, {d.ci_high:+.3f}] |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("predictions", type=Path, nargs="+")
    parser.add_argument("--gold", type=Path, default=ROOT / "eval" / "tasks" / "gold.jsonl")
    parser.add_argument("--work-dir", type=Path, default=ROOT / "eval" / "work")
    parser.add_argument("--out", type=Path, help="zapisz raport do pliku zamiast na stdout")
    args = parser.parse_args(argv)
    gold_rows = [json.loads(x) for x in args.gold.read_text(encoding="utf-8").splitlines()]
    base_commits = {r["instance_id"]: r["base_commit"] for r in gold_rows}

    def tree_of(task: GoldTask) -> Path:
        return checkout(args.work_dir, task.repo, base_commits[task.instance_id])

    text = report(args.predictions, args.gold, tree_of)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
