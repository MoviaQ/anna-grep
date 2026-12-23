"""AG-015: `--grep-scope` i `--grep-rank` razem wobec bazy i każdego z osobna.

Uruchomienie z katalogu repozytorium: `uv run python eval/results/ag-015/compare.py`.
"""

import json
import random
import statistics
from collections import defaultdict
from pathlib import Path

from anna_grep.harness.score import load_predictions
from anna_grep.harness.scoring import GoldTask, load_gold, score_run

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SETS = {
    "dev-tune": ROOT / "eval/tasks/gold.jsonl",
    "heldout": HERE.parent / "sft-v3-v5/heldout/gold.jsonl",
}
STEM = "agent-minicpm5-2b-q4_k_s"
REFERENCES = ("baza", "grep-scope", "grep-rank")
METRICS = ("pliki", "linie")
Scores = dict[str, tuple[float, float | None]]


def run_path(split: str, name: str) -> Path:
    results = HERE.parent
    paths = {
        "baza": results / f"ag-017/{split}/{STEM}-{split}-path-none",
        "grep-scope": results / f"ag-017/{split}/{STEM}-{split}-path-none-grep-scope",
        "grep-rank": results / f"ag-013/{split}/{STEM}-dev-tune-path-none-grep-rank",
        "razem": HERE / split / f"{STEM}-{split}-path-none-grep-scope-grep-rank",
    }
    return Path(f"{paths[name]}.predictions.jsonl")


def scores(path: Path, tasks: list[GoldTask]) -> Scores:
    predictions, _ = load_predictions(path)
    return {
        task: (by_limit[None].files.f1, by_limit[None].lines.f1 if by_limit[None].lines else None)
        for task, by_limit in score_run(predictions, tasks).items()
    }


def delta(pairs: list[tuple[str, float]]) -> str:
    """Średnia różnica i 95% CI z bootstrapu warstwowanego po projekcie."""
    by_repo: dict[str, list[float]] = defaultdict(list)
    for repo, value in pairs:
        by_repo[repo].append(value)
    rng = random.Random(0)
    means = sorted(
        statistics.mean(rng.choice(values) for values in by_repo.values() for _ in values)
        for _ in range(5000)
    )
    return f"{statistics.mean(v for _, v in pairs):+.3f} [{means[125]:+.3f}; {means[4874]:+.3f}]"


def stats(path: Path) -> str:
    with path.open(encoding="utf-8") as fh:
        records = [json.loads(line) for line in fh]
    turns = [t for r in records for t in (r.get("trace") or {}).get("turns", [])]
    tokens = sum(
        (t.get("timings") or {}).get("prompt_n", 0) + (t.get("timings") or {}).get("cache_n", 0)
        for t in turns
    )
    failed = sum(r["status"] == "failed" for r in records)
    seconds = statistics.mean(r["seconds"] for r in records)
    return f"awarie {failed}, tokeny promptu/zad {tokens / len(records):.0f}, czas {seconds:.1f} s"


def report(label: str, rows: list[tuple[str, float, float]]) -> None:
    before = statistics.mean(a for _, a, _ in rows)
    after = statistics.mean(b for _, _, b in rows)
    better = sum(b > a for _, a, b in rows)
    worse = sum(b < a for _, a, b in rows)
    pairs = [(repo, b - a) for repo, a, b in rows]
    print(
        f"  {label}: {before:.3f} -> {after:.3f}  Δ {delta(pairs)}  lepiej {better} gorzej {worse}"
    )


def compare(reference: str) -> None:
    total: list[list[tuple[str, float, float]]] = [[], []]
    print(f"## {reference} -> razem")
    for split, gold in SETS.items():
        tasks = load_gold(gold, "dev-tune")
        old, new = (
            scores(run_path(split, reference), tasks),
            scores(run_path(split, "razem"), tasks),
        )
        print(split, len(tasks))
        for k, label in enumerate(METRICS):
            rows = []
            for task in tasks:
                a, b = old[task.instance_id][k], new[task.instance_id][k]
                if a is not None and b is not None:
                    rows.append((task.repo, a, b))
            report(label, rows)
            total[k] += rows
        print(f"  {reference}:", stats(run_path(split, reference)))
        print("  razem:", stats(run_path(split, "razem")))
    print("oba zbiory")
    for label, rows in zip(METRICS, total, strict=True):
        report(label, rows)


def main() -> None:
    for reference in REFERENCES:
        compare(reference)


if __name__ == "__main__":
    main()
