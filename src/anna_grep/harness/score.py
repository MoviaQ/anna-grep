"""Punktuje plik odpowiedzi i drukuje raport Markdown (D-021, D-026, D-029, D-031).

Użycie:

    uv run python -m anna_grep.harness.score eval/results/rg-dev-tune.predictions.jsonl

Plik odpowiedzi: jeden rekord JSON na zadanie z polami `instance_id`, `status`
(`ok`/`failed`), `locations` (lista `[path, start_line, end_line]`), opcjonalnie `reason`
i `seconds`. Podział bierzemy z wzorca; plik musi obejmować dokładnie zadania tego podziału.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path
from statistics import median

from anna_grep.answer import Location
from anna_grep.harness.scoring import (
    LINE_THRESHOLDS,
    Failed,
    Prediction,
    ScoringError,
    TaskScore,
    load_gold,
    score_run,
    summarize,
)

ROOT = Path(__file__).resolve().parents[3]


def load_predictions(path: Path) -> tuple[dict[str, Prediction], list[dict]]:
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    preds: dict[str, Prediction] = {}
    for r in records:
        if r["instance_id"] in preds:
            raise ScoringError(f"zadanie {r['instance_id']} występuje dwa razy")
        if r["status"] == "failed":
            preds[r["instance_id"]] = Failed(r.get("reason") or "brak powodu")
        elif r["status"] == "ok":
            preds[r["instance_id"]] = [Location(p, s, e) for p, s, e in r["locations"]]
        else:
            raise ScoringError(f"{r['instance_id']}: nieznany status {r['status']!r}")
    return preds, records


def report(path: Path, gold_path: Path) -> str:
    preds, records = load_predictions(path)
    all_tasks = load_gold(gold_path)
    splits = {t.split for t in all_tasks if t.instance_id in preds}
    if len(splits) != 1:
        raise ScoringError(f"odpowiedzi obejmują podziały {sorted(splits)}, oczekiwano jednego")
    (split,) = splits
    tasks = [t for t in all_tasks if t.split == split]
    run = score_run(preds, tasks)

    metrics: list[tuple[str, Callable[[TaskScore], float | None]]] = [
        ("F1 plików", lambda s: s.files.f1),
        ("precyzja plików", lambda s: s.files.precision),
        ("kompletność plików", lambda s: s.files.recall),
        ("F1 linii", lambda s: s.lines.f1 if s.lines else None),
        ("precyzja linii", lambda s: s.lines.precision if s.lines else None),
        ("kompletność linii", lambda s: s.lines.recall if s.lines else None),
        ("ciasność", lambda s: s.tightness),
    ]
    limits: list[int | None] = [*LINE_THRESHOLDS, None]
    header = ["metryka"] + [f"≤{x} linii" if x else "bez progu" for x in limits]
    lines = [
        f"# {path.name}",
        "",
        f"Podział `{split}`, {len(tasks)} zadań. Średnia [95% CI, bootstrap po repozytoriach].",
        "Limit 5 plików we wszystkich kolumnach (D-029).",
        "",
        "| " + " | ".join(header) + " |",
        "|" + "---|" * len(header),
    ]
    for name, metric in metrics:
        cells = []
        for limit in limits:
            s = summarize({k: v[limit] for k, v in run.items()}, tasks, metric)
            cell = f"{s.mean:.3f} [{s.ci_low:.3f}, {s.ci_high:.3f}]"
            cells.append(cell + (f" (n={s.n})" if s.n_missing else ""))
        lines.append(f"| {name} | " + " | ".join(cells) + " |")

    failed = [r for r in records if r["status"] == "failed"]
    seconds = [r["seconds"] for r in records if "seconds" in r]
    rejected = sum(len(r.get("rejected", [])) for r in records)
    repeated = sum(v[None].n_lines_repeated for v in run.values())
    lines += ["", "## Miary pomocnicze (D-014)", ""]
    lines.append(f"- awarie (liczone jako 0): {len(failed)} z {len(records)}")
    for r in failed:
        lines.append(f"  - {r['instance_id']}: {r.get('reason')}")
    lines.append(f"- odrzucone pozycje odpowiedzi: {rejected}")
    lines.append(f"- powtórzone linie (bez progu, D-031): {repeated}")
    if seconds:
        lines.append(
            f"- czas na zadanie: mediana {median(seconds):.2f} s, maks. {max(seconds):.2f} s"
        )

    per_repo = summarize({k: v[None] for k, v in run.items()}, tasks, lambda s: s.files.f1)
    per_repo_lines = summarize(
        {k: v[None] for k, v in run.items()}, tasks, lambda s: s.lines.f1 if s.lines else None
    )
    lines += ["", "## Per repozytorium (bez progu linii, D-026)", ""]
    lines += ["| repozytorium | zadań | F1 plików | F1 linii |", "|---|---|---|---|"]
    for repo, (mean, n) in per_repo.per_repo.items():
        line_mean = per_repo_lines.per_repo.get(repo, (float("nan"), 0))[0]
        lines.append(f"| {repo} | {n} | {mean:.3f} | {line_mean:.3f} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--gold", type=Path, default=ROOT / "eval" / "tasks" / "gold.jsonl")
    parser.add_argument("--out", type=Path, help="zapisz raport do pliku zamiast na stdout")
    args = parser.parse_args(argv)
    text = report(args.predictions, args.gold)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
