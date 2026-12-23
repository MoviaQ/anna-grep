"""AG-011 i AG-017: `--grep-scope` i `--answer-format python` wobec bazy z tego samego commita.

Uruchomienie z katalogu repozytorium: `uv run python eval/results/ag-017/compare.py`.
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
VARIANTS = ("answer-python", "grep-scope")
METRICS = ("pliki", "linie")
Scores = dict[str, tuple[float, float | None]]


def run_path(split: str, variant: str = "") -> Path:
    suffix = f"-{variant}" if variant else ""
    return HERE / split / f"agent-minicpm5-2b-q4_k_s-{split}-path-none{suffix}.predictions.jsonl"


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


def compare(variant: str) -> None:
    total: list[list[tuple[str, float, float]]] = [[], []]
    print(f"## {variant}")
    for split, gold in SETS.items():
        tasks = load_gold(gold, "dev-tune")
        old, new = scores(run_path(split), tasks), scores(run_path(split, variant), tasks)
        print(split, len(tasks))
        for k, label in enumerate(METRICS):
            rows = []
            for task in tasks:
                a, b = old[task.instance_id][k], new[task.instance_id][k]
                if a is not None and b is not None:
                    rows.append((task.repo, a, b))
            report(label, rows)
            total[k] += rows
        print("  bez:", stats(run_path(split)))
        print("  z:  ", stats(run_path(split, variant)))
    print("razem")
    for label, rows in zip(METRICS, total, strict=True):
        report(label, rows)


def main() -> None:
    for variant in VARIANTS:
        compare(variant)


if __name__ == "__main__":
    main()
