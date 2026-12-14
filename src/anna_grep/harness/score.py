"""Punktuje plik odpowiedzi i drukuje raport Markdown (D-021, D-026, D-029, D-031).

Użycie:

    uv run python -m anna_grep.harness.score eval/results/rg-dev-tune.predictions.jsonl

Plik odpowiedzi: jeden rekord JSON na zadanie z polami `instance_id`, `status`
(`ok`/`failed`/`skipped`), `locations` (lista `[path, start_line, end_line]`), opcjonalnie `reason`
i `seconds`. Podział bierzemy z wzorca; plik musi obejmować dokładnie zadania tego podziału.
`skipped` to zadanie, którego system nie próbował (wariant `repo` z D-042 bez przykładu):
liczy się jak awaria, czyli 0 (D-015), i raport podaje je osobno.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from statistics import median

from anna_grep.answer import Location
from anna_grep.harness.scoring import (
    LINE_THRESHOLDS,
    Failed,
    GoldTask,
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
    return predictions_from_records(records), records


def predictions_from_records(records: list[dict]) -> dict[str, Prediction]:
    preds: dict[str, Prediction] = {}
    for r in records:
        if r["instance_id"] in preds:
            raise ScoringError(f"zadanie {r['instance_id']} występuje dwa razy")
        if r["status"] in ("failed", "skipped"):
            preds[r["instance_id"]] = Failed(r.get("reason") or "brak powodu")
        elif r["status"] == "ok":
            preds[r["instance_id"]] = [Location(p, s, e) for p, s, e in r["locations"]]
        else:
            raise ScoringError(f"{r['instance_id']}: nieznany status {r['status']!r}")
    return preds


def _dist(values: list[int]) -> str:
    counts = Counter(values)
    return ", ".join(f"{k}: {counts[k]}" for k in sorted(counts))


def trace_stats(records: list[dict], tasks: list[GoldTask]) -> list[str]:
    """Miary pętli agenta (D-014, D-015). Pusta lista, gdy system nie ma przebiegu (baseline)."""
    traced = [r for r in records if "trace" in r]
    if not traced:
        return []
    # Pominięte zadania nie mają przebiegu, bo model ich nie dostał.
    if len(traced) != sum(r["status"] != "skipped" for r in records):
        raise ScoringError("tylko część rekordów ma przebieg agenta")
    gold_paths = {t.instance_id: t.paths for t in tasks}
    tool_turns = [r["trace"]["tool_turns"] for r in traced]
    # Wywołania wyszukiwania: bez `finish` i bez wywołań zignorowanych obok `finish`.
    calls_per_turn = [
        _search_calls(t)
        for r in traced
        for t in r["trace"]["turns"]
        if t["phase"] == "tools" and not any(c["name"] == "finish" for c in t["calls"])
    ]
    total_calls = [sum(_search_calls(t) for t in r["trace"]["turns"]) for r in traced]
    violations = sum(r["trace"]["budget_violations"] for r in traced)
    all_calls = sum(total_calls)
    errors = sum(
        c["status"] == "error" for r in traced for t in r["trace"]["turns"] for c in t["calls"]
    )
    first_seen: list[str] = []
    for r in traced:
        hit = next(
            (
                t["index"]
                for t in r["trace"]["turns"]
                if set(t["files_seen"]) & gold_paths[r["instance_id"]]
            ),
            None,
        )
        first_seen.append(str(hit) if hit is not None else "nigdy")
    seen = sum(r["trace"]["answer_lines_seen"] for r in traced)
    total = sum(r["trace"]["answer_lines_total"] for r in traced)
    model_s = [sum(t["seconds_model"] for t in r["trace"]["turns"]) for r in traced]
    tools_s = [sum(t["seconds_tools"] for t in r["trace"]["turns"]) for r in traced]
    prompt_tokens = [
        t["prompt_tokens"]
        for r in traced
        for t in r["trace"]["turns"]
        if t["prompt_tokens"] is not None
    ]
    out = ["", "## Przebieg agenta (D-014, D-015, D-020)", ""]
    out.append(
        f"- tury z narzędziami na zadanie: mediana {median(tool_turns)}; {_dist(tool_turns)}"
    )
    if calls_per_turn:
        out.append(
            f"- wywołania na turę: mediana {median(calls_per_turn)}; {_dist(calls_per_turn)}"
        )
    out.append(f"- wywołania na zadanie: mediana {median(total_calls)}, łącznie {all_calls}")
    out.append(
        f"- naruszenia budżetu: {violations} (zadań z naruszeniem: "
        f"{sum(r['trace']['budget_violations'] > 0 for r in traced)} z {len(traced)})"
    )
    out.append(f"- wywołania zakończone błędem narzędzia: {errors}")
    statuses = Counter(c["status"] for r in traced for t in r["trace"]["turns"] for c in t["calls"])
    out.append(
        f"- powtórzone identyczne wywołania (niewykonane, D-035): {statuses['duplicate']}; "
        f"nieczytelne odpowiedzi modelu: {statuses['malformed']}"
    )
    truncated = sum(c["truncated"] for r in traced for t in r["trace"]["turns"] for c in t["calls"])
    out.append(f"- wyniki narzędzi ucięte limitem (D-032): {truncated} z {all_calls} wywołań")
    out.append(
        f"- tura, w której wynik narzędzia pierwszy raz pokazał plik wzorca: "
        f"{_dist_str(first_seen)}"
    )
    share = f"{seen / total:.1%}" if total else "brak linii w odpowiedziach"
    out.append(
        f"- linie odpowiedzi widziane wcześniej w wynikach narzędzi: {seen} z {total} ({share})"
    )
    out.append(
        f"- czas modelu na zadanie: mediana {median(model_s):.2f} s; "
        f"czas narzędzi: mediana {median(tools_s):.2f} s"
    )
    if prompt_tokens:
        out.append(
            f"- tokeny promptu na turę: mediana {median(prompt_tokens)}, maks. {max(prompt_tokens)}"
        )
    out += _timing_lines(traced)
    return out


def _timing_lines(traced: list[dict]) -> list[str]:
    """Prefill i dekodowanie z `timings` llama.cpp (synteza 2026-12-07, §1.4)."""
    turns = [t for r in traced for t in r["trace"]["turns"]]
    timed = [t for t in turns if t.get("timings")]
    if not timed:
        return []
    if len(timed) != len([t for t in turns if t.get("prompt_tokens") is not None]):
        raise ScoringError("część tur z tokenami nie ma `timings` serwera")
    prefill = [
        sum(t["timings"]["prompt_ms"] for t in r["trace"]["turns"] if t.get("timings"))
        for r in traced
    ]
    decode = [
        sum(t["timings"]["predicted_ms"] for t in r["trace"]["turns"] if t.get("timings"))
        for r in traced
    ]
    cached = sum(t["timings"].get("cache_n", 0) for t in timed)
    computed = sum(t["timings"]["prompt_n"] for t in timed)
    share = cached / (cached + computed) if cached + computed else 0.0
    return [
        f"- prefill na zadanie: mediana {median(prefill) / 1000:.1f} s; dekodowanie: mediana "
        f"{median(decode) / 1000:.1f} s (czasy z maszyny z `.meta.json`, nie z M2 Pro)",
        f"- tokeny promptu wzięte z cache prefiksu: {cached} z {cached + computed} ({share:.1%})",
    ]


def _search_calls(turn: dict) -> int:
    skip = {"ignored_with_finish", "malformed"}
    return sum(c["name"] != "finish" and c["status"] not in skip for c in turn["calls"])


def _dist_str(values: list[str]) -> str:
    counts = Counter(values)
    keys = sorted(counts, key=lambda k: (k == "nigdy", k))
    return ", ".join(f"{k}: {counts[k]}" for k in keys)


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
    skipped = [r for r in records if r["status"] == "skipped"]
    if skipped:
        lines.append(f"- pominięte, niepróbowane (liczone jako 0): {len(skipped)} z {len(records)}")
        for r in skipped:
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
    lines += trace_stats(records, tasks)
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
