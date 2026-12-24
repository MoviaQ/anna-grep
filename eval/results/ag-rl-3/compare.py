import json
import random
import statistics
from collections import defaultdict
from pathlib import Path

from anna_grep.harness.run_baseline import FRESH_EXTRA, gold_path
from anna_grep.harness.score import load_predictions
from anna_grep.harness.scoring import GoldTask, load_gold, score_run

HERE = Path(__file__).resolve().parent
STEM = "agent-minicpm5-2b-q4_k_s-fresh-extra-path-none"
TOOLS = "grep-scope-grep-rank.predictions.jsonl"
RUNS = {
    "przed treningiem": HERE / f"{STEM}-{TOOLS}",
    "po 300 krokach": HERE / f"{STEM}-lora-d8aa9ad6-{TOOLS}",
}
RESAMPLES = 4000


def delta(pairs: list[tuple[str, float]]) -> str:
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


def groups(tasks: list[GoldTask]) -> dict[str, list[GoldTask]]:
    with gold_path(FRESH_EXTRA).open(encoding="utf-8") as fh:
        single = {r["instance_id"] for r in map(json.loads, fh) if len(r["files"]) == 1}
    return {
        "wszystkie": tasks,
        "1 plik": [t for t in tasks if t.instance_id in single],
        "2-5 plików": [t for t in tasks if t.instance_id not in single],
    }


def completion_tokens(record: dict) -> int:
    turns = (record["trace"] or {}).get("turns", [])
    return sum(turn["completion_tokens"] or 0 for turn in turns)


def main() -> None:
    tasks = load_gold(gold_path(FRESH_EXTRA))
    scores, records = [], []
    for path in RUNS.values():
        predictions, run_records = load_predictions(path)
        scores.append({task: s[None] for task, s in score_run(predictions, tasks).items()})
        records.append({r["instance_id"]: r for r in run_records})
    for group, members in groups(tasks).items():
        print(f"## {group}: {len(members)} zadań, {len({t.repo for t in members})} projektów")
        for label, metric in (("pliki", "files"), ("linie", "lines")):
            rows = [(t.repo, *(getattr(s[t.instance_id], metric) for s in scores)) for t in members]
            f1 = [(repo, old.f1, new.f1) for repo, old, new in rows if old and new]
            before = statistics.mean(old for _, old, _ in f1)
            after = statistics.mean(new for _, _, new in f1)
            better, worse = sum(b > a for _, a, b in f1), sum(b < a for _, a, b in f1)
            change = delta([(repo, new - old) for repo, old, new in f1])
            print(f"{label}: {before:.3f} -> {after:.3f}  Δ {change}  +{better} -{worse}")
        for name, run in zip(RUNS, records, strict=True):
            chosen = [run[t.instance_id] for t in members]
            failed = sum(r["status"] != "ok" for r in chosen)
            seconds = statistics.median(r["seconds"] for r in chosen)
            tokens = statistics.mean(map(completion_tokens, chosen))
            print(
                f"{name}: awarie {failed}, mediana {seconds:.1f} s, tokeny modelu/zad {tokens:.0f}"
            )


if __name__ == "__main__":
    main()
