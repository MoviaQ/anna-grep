import statistics
from collections import defaultdict

from compare import HERE, delta, tokens_of

from anna_grep.harness.run_baseline import gold_path
from anna_grep.harness.score import load_predictions
from anna_grep.harness.scoring import load_gold, score_run

NAME = "agent-minicpm5-2b-q4_k_s-dev-select-path-none{}-grep-scope-grep-rank-turn-512"
RUNS = {"bez treningu": "", "krok 800": "-lora-72ec2409", "krok 1200": "-lora-e1127bbe"}
PAIRS = [("bez treningu", "krok 800"), ("bez treningu", "krok 1200"), ("krok 800", "krok 1200")]


def main() -> None:
    runs = {
        label: load_predictions(HERE / f"{NAME.format(suffix)}.predictions.jsonl")
        for label, suffix in RUNS.items()
    }
    done = {r["instance_id"] for r in runs["bez treningu"][1]}
    tasks = [t for t in load_gold(gold_path("dev-select")) if t.instance_id in done]
    scores, tokens = {}, {}
    for label, (predictions, records) in runs.items():
        scores[label] = {task: s[None] for task, s in score_run(predictions, tasks).items()}
        tokens[label] = {r["instance_id"]: tokens_of(r) for r in records}
        print(
            f"{label}: awarie {sum(r['status'] != 'ok' for r in records)}, "
            f"tokeny/zad {statistics.mean(tokens[label].values()):.0f}, "
            f"mediana {statistics.median(r['seconds'] for r in records):.1f} s"
        )
    for before, after in PAIRS:
        print(f"\n{before} -> {after}")
        for name, metric in (("pliki", "files"), ("linie", "lines")):
            rows = [
                (t, *(getattr(scores[run][t.instance_id], metric) for run in (before, after)))
                for t in tasks
            ]
            f1 = [(t, old.f1, new.f1) for t, old, new in rows if old and new]
            old_mean, new_mean = (statistics.mean(row[i] for row in f1) for i in (1, 2))
            print(
                f"{name}: {old_mean:.3f} -> {new_mean:.3f}  "
                f"Δ po projektach {delta([(t.repo, new - old) for t, old, new in f1])}, "
                f"po zadaniach {delta([(t.instance_id, new - old) for t, old, new in f1])}"
            )
    print("\nF1 plików / linii w projektach: " + ", ".join(RUNS))
    by_repo = defaultdict(list)
    for t in tasks:
        by_repo[t.repo].append(t.instance_id)
    for repo, members in sorted(by_repo.items(), key=lambda item: -len(item[1])):
        cells = []
        for label in RUNS:
            chosen = [scores[label][i] for i in members]
            lines = [s.lines.f1 for s in chosen if s.lines]
            cells.append(
                f"{statistics.mean(s.files.f1 for s in chosen):.3f} / "
                + (f"{statistics.mean(lines):.3f}" if lines else "-")
            )
        print(f"{repo} ({len(members)}): " + " | ".join(cells))


if __name__ == "__main__":
    main()
