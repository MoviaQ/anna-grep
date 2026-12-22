"""Przycina końcową odpowiedź przebiegów do pozycji, które trafiają we wzorzec (D-051).

Nauczyciel znajduje właściwe miejsca, ale dokłada zbędne pliki i zakresy, więc `select`
odrzuca prawie wszystkie jego przebiegi. Tutaj wyszukiwanie zostaje bez zmian, a z
argumentów `finish` znikają pozycje spoza zmienionych linii wzorca. Niczego nie dopisujemy:
każda pozostawiona pozycja jest wprost od modelu. Metryki liczymy od nowa, więc przebieg
z brakującym plikiem dalej odpada w `select`. Liczniki widzianych linii (D-055) też liczymy od
nowa dla przyciętej odpowiedzi, na drzewie zadania (`--work-dir`).

Wolno tak robić tylko na zadaniach treningowych, bo przycinanie używa wzorca: `main`
sprawdza blokadę przecieku D-005 (`--cache`) tak samo jak `collect`.

Użycie:

    uv run python -m anna_grep.train.trim --in eval/cache/teacher.jsonl \\
        --gold eval/cache/train-gold.jsonl --out eval/cache/teacher-trimmed.jsonl
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import posixpath
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from anna_grep.agent.loop import FINISH
from anna_grep.answer import Location
from anna_grep.harness.checkout import checkout
from anna_grep.harness.scoring import GoldTask, score_task
from anna_grep.limits import AGENT_LIMITS
from anna_grep.tools import RepoTools
from anna_grep.train.common import (
    ROOT,
    TrainingDataError,
    check_no_leak,
    load_training_tasks,
    scored_fields,
)
from anna_grep.train.migrate_seen import count_seen
from anna_grep.train.select import load_samples
from anna_grep.train.tasks import load_verified_index

log = logging.getLogger("trim")


def hits_gold(location: Location, gold: GoldTask) -> bool:
    """Plik jest we wzorcu, a zakres obejmuje zmienioną linię (jeśli plik ma ocenę linii)."""
    for file in gold.files:
        if file.path == location.path:
            return not file.line_scored or score_task([location], gold).n_units_hit > 0
    return False


# (rekord z nową odpowiedzią) -> (linie widziane w narzędziach, wszystkie linie), D-055.
Recount = Callable[[Mapping[str, Any]], tuple[int, int]]


def trim_record(record: Mapping[str, Any], gold: GoldTask, recount: Recount) -> dict[str, Any]:
    """Kopia przebiegu z przyciętą odpowiedzią i metrykami policzonymi od nowa.

    Bez trafionych pozycji rekord wraca bez zmian: jego F1 i tak odrzuci `select`. Tak samo,
    gdy ostatnia wiadomość nie ma dokładnie jednego `finish`: nie da się wtedy przyciąć
    odpowiedzi tak, by `messages` i `locations` mówiły to samo.
    """
    out = copy.deepcopy(dict(record))
    kept = [loc for loc in (Location(*x) for x in out["locations"]) if hits_gold(loc, gold)]
    if out["status"] != "ok" or not kept:
        return out
    calls = [c for c in out["messages"][-1]["tool_calls"] if c["function"]["name"] == FINISH]
    if len(calls) != 1:
        log.warning(
            "%s próba %s: %d wywołań finish w ostatniej wiadomości, bez przycinania",
            out["instance_id"],
            out.get("sample"),
            len(calls),
        )
        return out
    raw_args = json.loads(calls[0]["function"]["arguments"])
    if not isinstance(raw_args, dict):
        raise ValueError("finish.arguments musi być obiektem JSON")
    raw_locations = raw_args.get("locations")
    if not isinstance(raw_locations, list):
        raise ValueError("finish.arguments.locations musi być listą")
    kept_set = set(kept)
    kept_entries: list[dict[str, Any]] = []
    for entry in raw_locations:
        if not isinstance(entry, dict):
            continue
        path, start, end = entry.get("path"), entry.get("start_line"), entry.get("end_line")
        if (
            isinstance(path, str)
            and isinstance(start, int)
            and not isinstance(start, bool)
            and isinstance(end, int)
            and not isinstance(end, bool)
            and Location(posixpath.normpath(path), start, end) in kept_set
        ):
            kept_entries.append(entry)
    if len(kept_entries) != len(kept):
        return out
    raw_args["locations"] = kept_entries
    calls[0]["function"]["arguments"] = json.dumps(raw_args, ensure_ascii=False)
    out.update(scored_fields(kept, gold))
    out["rejected"] = []  # odrzuconych pozycji nie ma już w `finish`
    out["answer_lines_seen"], out["answer_lines_total"] = recount(out)
    return out


def trim_file(
    inp: Path,
    gold: Mapping[str, GoldTask],
    out: Path,
    recount_for: Callable[[str], Recount],
) -> int:
    """Przycina wszystkie przebiegi z `inp`; zapis atomowy. Zwraca liczbę rekordów."""
    records = []
    for number, record in enumerate(load_samples(inp), start=1):
        instance_id = record.get("instance_id")
        if not isinstance(instance_id, str) or instance_id not in gold:
            raise TrainingDataError(
                f"{inp}: rekord {number}: instance_id {instance_id!r} nie ma w zadaniach --gold"
            )
        try:
            records.append(trim_record(record, gold[instance_id], recount_for(instance_id)))
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise TrainingDataError(
                f"{inp}: rekord {number}: zły format przebiegu ({type(exc).__name__}: {exc})"
            ) from None
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_name(out.name + ".part")
    with partial.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    partial.replace(out)
    return len(records)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--in", dest="inp", required=True, type=Path, help="przebiegi (jsonl)")
    parser.add_argument("--gold", required=True, type=Path, help="zadania treningowe (jsonl)")
    parser.add_argument("--out", required=True, type=Path, help="przycięte przebiegi (jsonl)")
    parser.add_argument("--work-dir", type=Path, default=ROOT / "eval" / "work")
    parser.add_argument(
        "--cache", type=Path, default=ROOT / "eval" / "cache", help="przypięte zbiory (Verified)"
    )
    args = parser.parse_args(argv)
    for flag, source in (("--in", args.inp), ("--gold", args.gold)):
        # `samefile` łapie też dowiązania i inną wielkość liter na macOS.
        if args.out.resolve() == source.resolve() or (
            args.out.exists() and source.exists() and args.out.samefile(source)
        ):
            parser.error(f"--out nie może nadpisać {flag}")
    tasks = load_training_tasks(args.gold)
    # D-005: wzorzec wolno wykorzystać tylko na zadaniach rozłącznych z Verified.
    check_no_leak(tasks, load_verified_index(args.cache))
    by_id = {task.instance_id: task for task in tasks}
    trees: dict[str, RepoTools] = {}

    def recount_for(instance_id: str) -> Recount:
        def recount(record: Mapping[str, Any]) -> tuple[int, int]:
            # Drzewo zadania tylko dla rekordów, które faktycznie przycinamy.
            if instance_id not in trees:
                task = by_id[instance_id]
                tree = checkout(args.work_dir, task.gold.repo, task.base_commit)
                trees[instance_id] = RepoTools(tree, AGENT_LIMITS)
            return count_seen(record, trees[instance_id])

        return recount

    gold = {task.instance_id: task.gold for task in tasks}
    count = trim_file(args.inp, gold, args.out, recount_for)
    print(f"zapisano: {args.out} ({count} przebiegów)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
