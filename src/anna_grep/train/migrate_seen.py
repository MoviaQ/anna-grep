"""Migracja przebiegów sprzed D-055: dopisuje `answer_lines_seen` i `answer_lines_total`.

`select` nie czyta historii sam, tylko bierze liczniki z rekordu. Stare pliki z `collect`
ich nie mają, więc odtwarzamy je tą samą klasą `SeenLines`, której używa pętla. Ścieżkę
z wywołania `read` rozwiązujemy w drzewie zadania (jak narzędzie, także przez dowiązania),
dlatego potrzebne są repozytoria i plik gold.

Użycie:

    uv run python -m anna_grep.train.migrate_seen --in stare.jsonl --gold train-gold.jsonl \\
        --out nowe.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from anna_grep.agent.loop import SeenLines
from anna_grep.answer import Location
from anna_grep.harness.checkout import checkout
from anna_grep.limits import AGENT_LIMITS
from anna_grep.tools import RepoTools, ToolResult
from anna_grep.train.collect import load_training_tasks
from anna_grep.train.select import load_samples

ROOT = Path(__file__).resolve().parents[3]


def count_seen(record: Mapping[str, Any], tools: RepoTools) -> tuple[int, int]:
    """(linie odpowiedzi widziane w wynikach narzędzi, wszystkie linie odpowiedzi).

    Wynik należy do wywołania według pozycji w turze, bo id nie są unikalne w rozmowie.
    """
    seen = SeenLines()
    pending: list[Mapping[str, Any]] = []
    for message in record["messages"]:
        if message["role"] == "assistant":
            pending = [call["function"] for call in message.get("tool_calls") or ()]
        elif message["role"] == "tool":
            function = pending.pop(0)
            name, text = function["name"], message["content"]
            path = None
            # Nieudany `read` nie ma numerowanych linii, więc jego ścieżki nie rozwiązujemy.
            if name == "read" and text.partition(":")[0].isdigit():
                argument = json.loads(function["arguments"])["path"]
                path = tools.resolve(argument).relative_to(tools.root).as_posix()
            elif name == "read":
                continue
            seen.record(name, ToolResult(text, truncated=False, omitted=0, resolved_path=path))
    locations = [Location(path, start, end) for path, start, end in record["locations"]]
    return seen.count(locations)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--in", dest="inp", required=True, type=Path, help="stare przebiegi")
    parser.add_argument("--gold", required=True, nargs="+", type=Path, help="zadania (jsonl)")
    parser.add_argument("--out", required=True, type=Path, help="nowy plik przebiegów")
    parser.add_argument("--work-dir", type=Path, default=ROOT / "eval" / "work")
    args = parser.parse_args(argv)
    if args.out.resolve() in {path.resolve() for path in (args.inp, *args.gold)}:
        parser.error("--out musi być innym plikiem niż --in i --gold")
    # Przed pobieraniem repozytoriów, żeby brak katalogu nie zmarnował całej pracy.
    args.out.parent.mkdir(parents=True, exist_ok=True)

    tasks = {t.instance_id: t for path in args.gold for t in load_training_tasks(path)}
    by_task: dict[str, list[dict[str, Any]]] = {}
    records = load_samples(args.inp)
    for record in records:
        if record["instance_id"] not in tasks:
            parser.error(f"{record['instance_id']}: brak zadania w --gold")
        by_task.setdefault(record["instance_id"], []).append(record)

    for instance_id, group in by_task.items():
        task = tasks[instance_id]
        tools = RepoTools(checkout(args.work_dir, task.gold.repo, task.base_commit), AGENT_LIMITS)
        for record in group:
            record["answer_lines_seen"], record["answer_lines_total"] = count_seen(record, tools)

    partial = args.out.with_name(args.out.name + ".part")
    with partial.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    partial.replace(args.out)
    print(f"przebiegi: {len(records)}, zadania: {len(by_task)}, zapisano: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
