"""Przycina końcową odpowiedź przebiegów do pozycji, które trafiają we wzorzec (D-051).

Nauczyciel znajduje właściwe miejsca, ale dokłada zbędne pliki i zakresy, więc `select`
odrzuca prawie wszystkie jego przebiegi. Tutaj wyszukiwanie zostaje bez zmian, a z
argumentów `finish` znikają pozycje spoza zmienionych linii wzorca. Niczego nie dopisujemy:
każda pozostawiona pozycja jest wprost od modelu. Metryki liczymy od nowa, więc przebieg
z brakującym plikiem dalej odpada w `select`.

Wolno tak robić tylko na zadaniach treningowych, bo przycinanie używa wzorca.

Użycie:

    uv run python -m anna_grep.train.trim --in eval/cache/teacher.jsonl \\
        --gold eval/cache/train-gold.jsonl --out eval/cache/teacher-trimmed.jsonl
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from anna_grep.agent.loop import FINISH
from anna_grep.answer import Location
from anna_grep.harness.scoring import GoldTask, score_task
from anna_grep.train.collect import load_training_tasks
from anna_grep.train.select import load_samples


def hits_gold(location: Location, gold: GoldTask) -> bool:
    """Plik jest we wzorcu, a zakres obejmuje zmienioną linię (jeśli plik ma ocenę linii)."""
    for file in gold.files:
        if file.path == location.path:
            return not file.line_scored or score_task([location], gold).n_units_hit > 0
    return False


def trim_record(record: Mapping[str, Any], gold: GoldTask) -> dict[str, Any]:
    """Kopia przebiegu z przyciętą odpowiedzią i metrykami policzonymi od nowa.

    Bez trafionych pozycji rekord wraca bez zmian: jego F1 i tak odrzuci `select`.
    """
    out = copy.deepcopy(dict(record))
    kept = [loc for loc in (Location(*x) for x in out["locations"]) if hits_gold(loc, gold)]
    if out["status"] != "ok" or not kept:
        return out
    call = next(c for c in out["messages"][-1]["tool_calls"] if c["function"]["name"] == FINISH)
    call["function"]["arguments"] = json.dumps(
        {
            "locations": [
                {"path": loc.path, "start_line": loc.start_line, "end_line": loc.end_line}
                for loc in kept
            ]
        },
        ensure_ascii=False,
    )
    score = score_task(kept, gold)
    out["locations"] = [[loc.path, loc.start_line, loc.end_line] for loc in kept]
    out["rejected"] = []  # odrzuconych pozycji nie ma już w `finish`
    out["file_f1"] = score.files.f1
    out["line_f1"] = None if score.lines is None else score.lines.f1
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--in", dest="inp", required=True, type=Path, help="przebiegi (jsonl)")
    parser.add_argument("--gold", required=True, type=Path, help="zadania treningowe (jsonl)")
    parser.add_argument("--out", required=True, type=Path, help="przycięte przebiegi (jsonl)")
    args = parser.parse_args(argv)
    gold = {task.instance_id: task.gold for task in load_training_tasks(args.gold)}
    records = [trim_record(r, gold[r["instance_id"]]) for r in load_samples(args.inp)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"zapisano: {args.out} ({len(records)} przebiegów)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
