"""AG-013: model bez treningu z `--grep-rank` i bez (baza z `sft-v3-v5/`).

Uruchomienie z katalogu repozytorium: `uv run python eval/results/ag-013/compare.py`.
"""

import json
import random
import statistics
from collections import defaultdict
from pathlib import Path

from anna_grep.harness.score import load_predictions
from anna_grep.harness.scoring import load_gold, score_run

W = Path(__file__).resolve().parents[3]
R = W / "eval/results/ag-013"
B = W / "eval/results/sft-v3-v5"
STEM = "agent-minicpm5-2b-q4_k_s-dev-tune-path-none"
sets = {
    "dev-tune": (
        B / "dev-tune" / f"{STEM}.predictions.jsonl",
        R / "dev-tune" / f"{STEM}-grep-rank.predictions.jsonl",
        W / "eval/tasks/gold.jsonl",
    ),
    "heldout": (
        B / "heldout" / f"{STEM}.predictions.jsonl",
        R / "heldout" / f"{STEM}-grep-rank.predictions.jsonl",
        B / "heldout/gold.jsonl",
    ),
}


def ci(pairs):
    by = defaultdict(list)
    for r, v in pairs:
        by[r].append(v)
    rng = random.Random(0)
    m = sorted(statistics.mean(rng.choice(v) for v in by.values() for _ in v) for _ in range(5000))
    return f"{statistics.mean(v for _, v in pairs):+.3f} [{m[125]:+.3f}; {m[4874]:+.3f}]"


allp = [[], []]
alla = [[], []]
allb = [[], []]


def stats(p):
    rs = [json.loads(l) for l in p.open()]
    tok = 0
    trunc = 0
    ftr = 0
    changed = None
    for r in rs:
        for t in (r.get("trace") or {}).get("turns", []):
            tm = t.get("timings") or {}
            tok += tm.get("prompt_n", 0) + tm.get("cache_n", 0)
            trunc += sum(
                1 for c in t.get("calls", []) if c.get("name") == "grep" and c.get("truncated")
            )
    return f"awarie {sum(r['status'] == 'failed' for r in rs)}, tokeny promptu/zad {tok / len(rs):.0f}, czas {sum(r['seconds'] for r in rs) / len(rs):.1f} s, ucięte grep {trunc}"


for name, (bp, np_, gold) in sets.items():
    tasks = load_gold(gold, "dev-tune")
    repo = {t.instance_id: t.repo for t in tasks}

    def sc(p):
        pr, _ = load_predictions(p)
        return {
            k: (v[None].files.f1, v[None].lines.f1 if v[None].lines else None)
            for k, v in score_run(pr, tasks).items()
        }

    a, b = sc(bp), sc(np_)
    print(name, len(tasks))
    for k, l in ((0, "pliki"), (1, "linie")):
        ids = [i for i in repo if a[i][k] is not None and b[i][k] is not None]
        pairs = [(repo[i], b[i][k] - a[i][k]) for i in ids]
        print(
            f"  {l}: {statistics.mean(a[i][k] for i in ids):.3f} -> {statistics.mean(b[i][k] for i in ids):.3f}  Δ {ci(pairs)}  lepiej {sum(v > 0 for _, v in pairs)} gorzej {sum(v < 0 for _, v in pairs)}"
        )
        allp[k] += pairs
        alla[k] += [a[i][k] for i in ids]
        allb[k] += [b[i][k] for i in ids]
    print("  bez:", stats(bp))
    print("  z:  ", stats(np_))
print("razem")
for k, l in ((0, "pliki"), (1, "linie")):
    print(
        f"  {l}: {statistics.mean(alla[k]):.3f} -> {statistics.mean(allb[k]):.3f}  Δ {ci(allp[k])}"
    )
