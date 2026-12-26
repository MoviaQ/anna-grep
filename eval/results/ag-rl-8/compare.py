import json
import random
import statistics
from collections import defaultdict
from pathlib import Path

from anna_grep.harness.run_baseline import REBENCH_VAL, gold_path
from anna_grep.harness.score import load_predictions
from anna_grep.harness.scoring import load_gold, score_run

HERE = Path(__file__).resolve().parent
NAME = "agent-minicpm5-2b-q4_k_s-rebench-val-path-none-lora-{}"
RUNS = {
    "krok 300": "d8aa9ad6-grep-scope-grep-rank",
    "krok 800": "72ec2409-grep-scope-grep-rank",
    "krok 800, dopisek": "72ec2409-grep-scope-grep-rank-finish-now",
    "krok 800, limit 512 przed poprawką": "72ec2409-grep-scope-grep-rank-turn-512-przed-poprawka",
    "krok 300 + 512": "d8aa9ad6-grep-scope-grep-rank-turn-512",
    "krok 500 + 512": "90bebfcf-grep-scope-grep-rank-turn-512",
    "krok 800 + 512": "72ec2409-grep-scope-grep-rank-turn-512",
    "krok 1000 + 512": "c20ba4db-grep-scope-grep-rank-turn-512",
    "krok 1200 + 512": "e1127bbe-grep-scope-grep-rank-turn-512",
}
PAIRS = [
    ("krok 300", "krok 800"),
    ("krok 800", "krok 800, dopisek"),
    ("krok 800", "krok 800, limit 512 przed poprawką"),
    ("krok 800", "krok 800 + 512"),
    ("krok 300 + 512", "krok 1200 + 512"),
    ("krok 500 + 512", "krok 1200 + 512"),
    ("krok 800 + 512", "krok 1200 + 512"),
    ("krok 1000 + 512", "krok 1200 + 512"),
]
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


def turns_of(record: dict) -> list[dict]:
    return (record["trace"] or {}).get("turns", [])


def tokens_of(record: dict) -> int:
    return sum(turn["completion_tokens"] or 0 for turn in turns_of(record))


def describe(records: list[dict], gold_files: dict[str, set[str]]) -> str:
    turns = [turn for record in records for turn in turns_of(record)]
    cut = [turn for turn in turns if turn["finish_reason"] == "length"]
    cut_tasks = sum(any(t["finish_reason"] == "length" for t in turns_of(r)) for r in records)
    tokens = sum(turn["completion_tokens"] or 0 for turn in turns)
    cut_tokens = sum(turn["completion_tokens"] or 0 for turn in cut)
    calls = sum(len(turn["calls"] or []) for turn in turns)
    missed = missed_seen = wrong = 0
    for record in records:
        gold = gold_files[record["instance_id"]]
        answered = {location[0] for location in record["locations"]}
        seen = {path for turn in turns_of(record) for path in turn["files_seen"] or []}
        missed += len(gold - answered)
        missed_seen += len((gold - answered) & seen)
        wrong += len(answered - gold)
    return (
        f"mediana {statistics.median(r['seconds'] for r in records):.1f} s, "
        f"tokeny/zad {tokens / len(records):.0f}, wywołania/zad {calls / len(records):.1f}, "
        f"zadania z uciętą turą {cut_tasks} ({cut_tokens / tokens:.0%} tokenów), "
        f"pominięte dobre pliki {missed}, z tego widziane {missed_seen}, złe pliki {wrong}"
    )


def main() -> None:
    gold = gold_path(REBENCH_VAL)
    tasks = load_gold(gold)
    with gold.open(encoding="utf-8") as fh:
        gold_files = {
            row["instance_id"]: {f["path"] for f in row["files"]} for row in map(json.loads, fh)
        }
    scores, tokens = {}, {}
    for label, suffix in RUNS.items():
        predictions, records = load_predictions(HERE / f"{NAME.format(suffix)}.predictions.jsonl")
        scores[label] = {task: s[None] for task, s in score_run(predictions, tasks).items()}
        tokens[label] = {r["instance_id"]: tokens_of(r) for r in records}
        print(f"{label}: {describe(records, gold_files)}")
    for before, after in PAIRS:
        print(f"\n{before} -> {after}")
        for label, metric in (("pliki", "files"), ("linie", "lines")):
            pairs = [
                (t.repo, *(getattr(scores[run][t.instance_id], metric) for run in (before, after)))
                for t in tasks
            ]
            f1 = [(repo, old.f1, new.f1) for repo, old, new in pairs if old and new]
            old_mean, new_mean = (statistics.mean(row[i] for row in f1) for i in (1, 2))
            change = delta([(repo, new - old) for repo, old, new in f1])
            print(f"{label}: {old_mean:.3f} -> {new_mean:.3f}  Δ {change}")
        saved = [
            (t.repo, tokens[after][t.instance_id] - tokens[before][t.instance_id]) for t in tasks
        ]
        print(f"tokeny/zad: Δ {delta(saved)}")


if __name__ == "__main__":
    main()
