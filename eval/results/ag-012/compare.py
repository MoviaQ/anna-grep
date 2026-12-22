"""AG-012: porównanie parami przebiegów bez i z `--path-hints`.

Uruchomienie z katalogu repozytorium: `uv run python eval/results/ag-012/compare.py`.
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
HINT = "najbliższe istniejące pliki"


def interval(pairs: list[tuple[str, float]]) -> str:
    """Średnia różnica i 95% CI z bootstrapu warstwowanego po projekcie."""
    by_repo: dict[str, list[float]] = defaultdict(list)
    for repo, value in pairs:
        by_repo[repo].append(value)
    rng = random.Random(0)
    means = sorted(
        statistics.mean(rng.choice(v) for v in by_repo.values() for _ in v) for _ in range(5000)
    )
    return f"{statistics.mean(v for _, v in pairs):+.3f} [{means[125]:+.3f}; {means[4874]:+.3f}]"


def main() -> None:
    combined: list[list[tuple[str, float, float]]] = [[], []]
    for group, gold in (
        ("dev-tune", ROOT / "eval/tasks/gold.jsonl"),
        ("heldout", HERE / "heldout/gold.jsonl"),
    ):
        tasks = load_gold(gold, "dev-tune")
        runs = []
        for suffix in ("", "-hints"):
            path = HERE / group / f"{STEM}{suffix}.predictions.jsonl"
            records = [json.loads(line) for line in path.open(encoding="utf-8")]
            scored = score_run(load_predictions(path)[0], tasks)
            runs.append(scored)
            turns = [t for r in records for t in r.get("trace", {}).get("turns", [])]
            files = [s[None].files.f1 for s in scored.values()]
            lines = [s[None].lines.f1 for s in scored.values() if s[None].lines]
            tokens = sum(t["prompt_tokens"] or 0 for t in turns) / len(records)
            failed = sum(r["status"] != "ok" for r in records)
            hinted = sum(HINT in json.dumps(r, ensure_ascii=False) for r in records)
            print(
                f"{group}{suffix or ' bez'}: n={len(records)} awarie={failed} "
                f"F1 plików={statistics.mean(files):.3f} F1 linii={statistics.mean(lines):.3f} "
                f"tokeny promptu={tokens:.0f} "
                f"czas={statistics.mean(r['seconds'] for r in records):.1f} s "
                f"zadania z podpowiedzią={hinted}"
            )
        base, hints = runs
        for index, kind in enumerate(("files", "lines")):
            pairs = [
                (
                    t.repo,
                    getattr(hints[t.instance_id][None], kind).f1,
                    getattr(base[t.instance_id][None], kind).f1,
                )
                for t in tasks
                if getattr(base[t.instance_id][None], kind)
                and getattr(hints[t.instance_id][None], kind)
            ]
            combined[index] += pairs
            better = sum(a > b for _, a, b in pairs)
            worse = sum(a < b for _, a, b in pairs)
            diff = interval([(r, a - b) for r, a, b in pairs])
            print(f"  Δ F1 {kind}: {diff}, lepiej {better}, gorzej {worse}")
    for kind, pairs in zip(("files", "lines"), combined, strict=True):
        print(f"razem Δ F1 {kind} ({len(pairs)}): {interval([(r, a - b) for r, a, b in pairs])}")


if __name__ == "__main__":
    main()
