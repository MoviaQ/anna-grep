"""Porównanie systemów na 206 świeżych zadaniach (tabele z D-058 i D-062).

Uruchomienie z katalogu repozytorium: `uv run python eval/results/fresh-exam/compare.py`.
"""

import json
import random
import statistics
from collections import defaultdict
from pathlib import Path

from anna_grep.harness.fresh import GOLD_PATH, SPLIT
from anna_grep.harness.score import load_predictions
from anna_grep.harness.scoring import GoldTask, load_gold, score_run

HERE = Path(__file__).resolve().parent
BASE = "MiniCPM5-2B"
RUNS = {
    BASE: "agent-minicpm5-2b-q4_k_s-fresh-path-none",
    "MiniCPM5-2B, nowe narzędzia": (
        "../ag-015/fresh/agent-minicpm5-2b-q4_k_s-fresh-path-none-grep-scope-grep-rank"
    ),
    "ColGrep-Agent-2B": "agent-colgrep-agent-2b-q8_0-fresh-path-none",
    "rg": "rg-fresh",
    "oracle": "oracle-agent-fresh",
}
RESAMPLES = 4000


def delta(pairs: list[tuple[str, float]]) -> str:
    """Średnia różnica i 95% CI z bootstrapu, który losuje całe projekty."""
    by_repo: dict[str, list[float]] = defaultdict(list)
    for repo, value in pairs:
        by_repo[repo].append(value)
    rng = random.Random(0)
    repos = list(by_repo)
    means = sorted(
        statistics.mean(v for repo in rng.choices(repos, k=len(repos)) for v in by_repo[repo])
        for _ in range(RESAMPLES)
    )
    low, high = means[int(RESAMPLES * 0.025)], means[int(RESAMPLES * 0.975) - 1]
    return f"{statistics.mean(v for _, v in pairs):+.3f} [{low:+.3f}; {high:+.3f}]"


def task_groups(tasks: list[GoldTask], oracle_failed: set[str]) -> dict[str, set[str]]:
    everything = {t.instance_id for t in tasks}
    lists = json.loads((HERE / "groups.json").read_text(encoding="utf-8"))
    known, path_given = set(lists["repo_in_lighton_data"]), set(lists["gold_path_in_statement"])
    with GOLD_PATH.open(encoding="utf-8") as fh:
        single = {r["instance_id"] for r in map(json.loads, fh) if len(r["files"]) == 1}
    return {
        "wszystkie": everything,
        "projekt w danych LightOn": known,
        "projekt spoza danych LightOn": everything - known,
        "ścieżka w opisie": path_given,
        "bez ścieżki w opisie": everything - path_given,
        "1 plik": single,
        "2-5 plików": everything - single,
        "wzorzec mieści się w 10 pozycjach": everything - oracle_failed,
    }


def main() -> None:
    tasks = load_gold(GOLD_PATH, SPLIT)
    repo = {t.instance_id: t.repo for t in tasks}
    scores, failed = {}, {}
    for name, stem in RUNS.items():
        predictions, records = load_predictions(HERE / f"{stem}.predictions.jsonl")
        scores[name] = {task: s[None] for task, s in score_run(predictions, tasks).items()}
        failed[name] = {r["instance_id"] for r in records if r["status"] != "ok"}
    for group, ids in task_groups(tasks, failed["oracle"]).items():
        print(f"## {group} ({len(ids)} zadań)")
        for name, run in scores.items():
            # Zadanie bez wzorca linii nie ma F1 linii w żadnym systemie.
            files = [(i, run[i].files.f1, scores[BASE][i].files.f1) for i in repo if i in ids]
            lines = [
                (i, run[i].lines.f1, scores[BASE][i].lines.f1)
                for i in repo
                if i in ids and run[i].lines and scores[BASE][i].lines
            ]
            means = " / ".join(f"{statistics.mean(a for _, a, _ in v):.3f}" for v in (files, lines))
            text = f"{name}: F1 plików / linii {means}, awarie {len(failed[name] & ids)}"
            if name != BASE:
                deltas = ", ".join(
                    delta([(repo[i], a - b) for i, a, b in v]) for v in (files, lines)
                )
                text += f"; Δ plików, linii: {deltas}"
            print(text)


if __name__ == "__main__":
    main()
