"""Porównanie adapterów SFT z modelem bez treningu (tabele z D-056).

Uruchomienie z katalogu repozytorium: `uv run python eval/results/sft-v3-v5/compare.py`.
"""

import json
import random
import statistics
from collections import defaultdict
from pathlib import Path

from anna_grep.harness.score import load_predictions
from anna_grep.harness.scoring import load_gold, score_run

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
STEM = "agent-minicpm5-2b-q4_k_s-dev-tune-path-none"
SFT_V2 = "f98cc8b0"
ADAPTERS = {
    "sft-v2": SFT_V2,
    "sft-v3": "140a5e6e",
    "sft-v3-lr1e4": "0c888262",
    "sft-v3-ep3": "bdb8f969",
    "sft-v4-finish": "312a26e7",
    "sft-v4-finish-lr1e4": "8d8c3d67",
    "sft-v5-lr1e4-ep3": "08afba9a",
}
RESAMPLES = 5000


def scores(path: Path, tasks: list) -> dict[str, tuple[float, float | None]]:
    """F1 plików i linii (bez progu długości) dla każdego zadania."""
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
        for _ in range(RESAMPLES)
    )
    low, high = means[int(RESAMPLES * 0.025)], means[int(RESAMPLES * 0.975) - 1]
    return f"{statistics.mean(v for _, v in pairs):+.3f} [{low:+.3f}; {high:+.3f}]"


def report(title: str, runs: Path, gold: Path, groups: dict[str, set[str]]) -> None:
    tasks = load_gold(gold, "dev-tune")
    repo = {task.instance_id: task.repo for task in tasks}
    base = scores(runs / f"{STEM}.predictions.jsonl", tasks)
    print(f"## {title} ({len(tasks)} zadań)")
    for name, sha in {"bez treningu": None, **ADAPTERS}.items():
        path = runs / f"{STEM}{f'-lora-{sha}' if sha else ''}.predictions.jsonl"
        if sha == SFT_V2 and not path.exists():
            path = HERE.parent / path.name  # pomiar z D-049
        if not path.exists():
            print(f"{name}: nie zmierzono")
            continue
        run = scores(path, tasks)
        for group, ids in {"wszystkie": set(repo), **groups}.items():
            values = [[(i, run[i][k], base[i][k]) for i in repo if i in ids] for k in (0, 1)]
            known = [
                [(i, a, b) for i, a, b in v if a is not None and b is not None] for v in values
            ]
            means = " / ".join(f"{statistics.mean(a for _, a, _ in v):.3f}" for v in known)
            deltas = ", ".join(delta([(repo[i], a - b) for i, a, b in v]) for v in known)
            print(f"{name}, {group} ({len(values[0])}): F1 {means}; Δ plików, linii: {deltas}")


def main() -> None:
    report("dev-tune", HERE / "dev-tune", ROOT / "eval/tasks/gold.jsonl", {})
    heldout = HERE / "heldout"
    gold = heldout / "gold.jsonl"
    seen = set(json.loads((heldout / "gold-file-in-training.json").read_text()))
    unseen = {task.instance_id for task in load_gold(gold, "dev-tune")} - seen
    groups = {"plik był w treningu": seen, "pliku nie było": unseen}
    report("odłożone SWE-Gym", heldout, gold, groups)


if __name__ == "__main__":
    main()
