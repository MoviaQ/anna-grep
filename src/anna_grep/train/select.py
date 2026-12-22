"""Wybór przebiegów rejection sampling do SFT: zostają tylko pełne trafienia.

Wejście to plik z `anna_grep.train.collect`. Próba nadaje się na trening tylko wtedy,
gdy model sam doszedł do poprawnej odpowiedzi i zmieścił się w budżecie D020: status
`ok`, zero naruszeń budżetu, brak odrzuconych lokalizacji, F1 plików = 1,0, F1 linii
nie niżej niż `--min-line-f1`, najwyżej 4 tury z narzędziami oraz czysta droga do odpowiedzi:
żadnej tury asystenta bez wywołania narzędzia (`empty_turn`), żadnego powtórzonego
wywołania (`repeated_call`) i najwyżej 20% podanych linii, których model nie widział
(`unseen_lines`). Te trzy filtry działają przed limitem na zadanie. Z zadania zostają
najwyżej `--max-per-task` przebiegi, żeby jedno łatwe zadanie nie zdominowało zbioru.

Wyjście: jeden rekord SFT na linię, `{"instance_id", "messages", "tools"}`. Zgodnie
z D-045 argumenty wywołań narzędzi w `messages` są SŁOWNIKAMI, nie napisem JSON:
szablon czatu MiniCPM5 woła `arguments.items()` i na napisie kończy się `UndefinedError`.
Konwersję robi czysta `sft_messages`, więc da się ją sprawdzić bez modelu.

Użycie:

    uv run python -m anna_grep.train.select --in eval/results/rejection-samples.jsonl \\
        --out eval/results/sft.jsonl
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from anna_grep.agent.loop import D020, REQUIRED_ARGS, SAME_CALL_PREFIX, answer_lines
from anna_grep.agent.prompts import tool_specs
from anna_grep.answer import Location

# Powody odrzucenia w kolejności sprawdzania; pierwszy pasujący wygrywa i trafia do statystyki.
REASONS = (
    "status",
    "budget",
    "rejected_locations",
    "file_f1",
    "line_f1",
    "tool_turns",
    "tool_arguments",
    "empty_turn",
    "repeated_call",
    "unseen_lines",
    "duplicate",
    "limit",
)
MAX_TOOL_TURNS = D020.max_tool_turns
# Jaką część podanych linii model musiał zobaczyć w wynikach `grep` i `read` (D-055).
MIN_SEEN_SHARE = 0.8
REQUIRED_FIELDS = (
    "instance_id",
    "sample",
    "status",
    "budget_violations",
    "tool_turns",
    "file_f1",
    "line_f1",
    "locations",
    "rejected",
    "answer_lines_seen",
    "answer_lines_total",
    "messages",
)
# Pola, których nie mają przebiegi zebrane przed D-055; dopisuje je `train.migrate_seen`.
_MIGRATED_FIELDS = ("answer_lines_seen", "answer_lines_total")


class SelectError(Exception):
    """Rekord wejściowy nie ma wymaganych danych; odmawiamy, nie domyślamy się."""


class SFTFormatError(ValueError):
    """Argumenty wywołania narzędzia nie są obiektem JSON, więc szablon czatu ich nie przyjmie."""


def _require(record: Mapping[str, Any], key: str, where: str) -> Any:
    if key not in record:
        hint = ""
        if key in _MIGRATED_FIELDS:
            hint = "; uzupełnij plik przez `python -m anna_grep.train.migrate_seen`"
        raise SelectError(f"{where}: brak pola {key!r}{hint}")
    return record[key]


def _sft_arguments(raw: Any, where: str) -> dict[str, Any]:
    """Argumenty z historii: napis JSON -> słownik (D-045). Inny kształt to błąd danych."""
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str):
        raise SFTFormatError(f"{where}: argumenty mają typ {type(raw).__name__}, nie napis JSON")
    try:
        parsed = json.loads(raw) if raw.strip() else {}
    except json.JSONDecodeError as exc:
        raise SFTFormatError(f"{where}: argumenty nie są poprawnym JSON: {exc.msg}") from None
    if not isinstance(parsed, dict):
        raise SFTFormatError(f"{where}: argumenty muszą być obiektem JSON")
    return parsed


def sft_messages(
    messages: Sequence[Mapping[str, Any]], where: str = "historia"
) -> list[dict[str, Any]]:
    """Historia przebiegu w formacie treningowym: argumenty narzędzi jako słowniki.

    Wejście zostaje nietknięte (kopia), bo ten sam przebieg może trafić do dwóch zadań.
    """
    out = copy.deepcopy([dict(message) for message in messages])
    for index, message in enumerate(out):
        calls = message.get("tool_calls")
        if not calls:
            continue
        for call_index, call in enumerate(calls):
            place = f"{where}, wiadomość {index}, wywołanie {call_index}"
            function = call.get("function")
            if not isinstance(function, dict) or "arguments" not in function:
                raise SFTFormatError(f"{place}: brak funkcji albo jej argumentów")
            function["arguments"] = _sft_arguments(function["arguments"], place)
    return out


def _has_incomplete_call(messages: Sequence[Mapping[str, Any]]) -> bool:
    """Wywołanie narzędzia bez wymaganych pól: pętla wstawia `{}` za ucięty JSON (D-035).

    Model takiego wywołania nie napisał, więc nie może być wzorem w danych SFT.
    """
    for message in messages:
        for call in message.get("tool_calls") or ():
            function = call["function"]
            required = REQUIRED_ARGS.get(function["name"], set())
            if not required <= set(function["arguments"]):
                return True
    return False


def _has_empty_turn(messages: Sequence[Mapping[str, Any]]) -> bool:
    """Tura asystenta bez żadnego wywołania narzędzia (długi tekst, często ucięty)."""
    return any(m.get("role") == "assistant" and not m.get("tool_calls") for m in messages)


def _has_repeated_call(messages: Sequence[Mapping[str, Any]]) -> bool:
    """To samo wywołanie (nazwa i argumenty, bez względu na kolejność kluczy) drugi raz.

    Liczy się także powtórka po błędzie oraz wynik z pętli „Same call as in turn ...”,
    bo oba uczą model powtarzania wywołań (D-048, D-049).
    """
    seen: set[tuple[str, str]] = set()
    for message in messages:
        if message.get("role") == "tool":
            content = message.get("content")
            if isinstance(content, str) and content.startswith(SAME_CALL_PREFIX):
                return True
        for call in message.get("tool_calls") or ():
            function = call["function"]
            key = (function["name"], json.dumps(function["arguments"], sort_keys=True))
            if key in seen:
                return True
            seen.add(key)
    return False


def _guessed_lines(candidate: Candidate) -> bool:
    """Odpowiedź podaje linie, z których model widział mniej niż `MIN_SEEN_SHARE`.

    Liczniki pochodzą z pętli (`Episode`, D-015), więc nie parsujemy historii drugi raz.
    """
    return candidate.lines_seen < MIN_SEEN_SHARE * candidate.lines_total


@dataclass(frozen=True)
class Candidate:
    """Próba, która przeszła filtry; `locations` to tożsamość odpowiedzi (deduplikacja)."""

    instance_id: str
    sample: int
    line_f1: float
    tool_turns: int
    locations: tuple[tuple[str, int, int], ...]
    messages: list[dict[str, Any]]
    lines_seen: int
    lines_total: int


@dataclass(frozen=True)
class Rejection:
    instance_id: str
    sample: int
    reason: str


@dataclass(frozen=True)
class Selection:
    kept: list[dict[str, Any]]
    rejections: list[Rejection]
    n_input: int
    tasks_with_examples: int
    counts: Counter[str] = field(default_factory=Counter)

    def report(self) -> str:
        rejected = ", ".join(f"{reason} {self.counts.get(reason, 0)}" for reason in REASONS)
        return (
            f"przebiegi wejściowe: {self.n_input}\n"
            f"odrzucone: {rejected}\n"
            f"zadania z co najmniej jednym przykładem: {self.tasks_with_examples}\n"
            f"przykłady SFT: {len(self.kept)}"
        )


def _locations(raw: Any, where: str) -> tuple[tuple[str, int, int], ...]:
    if not isinstance(raw, list):
        raise SelectError(f"{where}: locations musi być listą")
    out: list[tuple[str, int, int]] = []
    for index, item in enumerate(raw):
        if not isinstance(item, (list, tuple)) or len(item) != 3:
            raise SelectError(f"{where}: locations[{index}] nie jest trójką [path, start, end]")
        out.append((str(item[0]), int(item[1]), int(item[2])))
    return tuple(out)


def _line_counts(
    record: Mapping[str, Any], locations: tuple[tuple[str, int, int], ...], where: str
) -> tuple[int, int]:
    """Liczniki z rekordu; `total` niezgodne z `locations` znaczy, że są nieaktualne."""
    seen, total = (record[key] for key in _MIGRATED_FIELDS)
    expected = len(answer_lines([Location(*location) for location in locations]))
    if (
        type(seen) is not int
        or type(total) is not int
        or total != expected
        or not 0 <= seen <= total
    ):
        raise SelectError(
            f"{where}: złe albo nieaktualne liczniki linii ({seen!r}/{total!r}, odpowiedź ma "
            f"{expected}); przelicz plik przez `python -m anna_grep.train.migrate_seen`"
        )
    return seen, total


def _candidate(record: Mapping[str, Any], where: str) -> Candidate | Rejection:
    """Kandydat na trening albo odrzucenie z powodem (pierwszy pasujący w `REASONS`)."""
    for key in REQUIRED_FIELDS:
        _require(record, key, where)
    instance_id = str(record["instance_id"])
    sample = int(record["sample"])
    if str(record["status"]) != "ok":
        return Rejection(instance_id, sample, "status")
    if int(record["budget_violations"]) != 0:
        return Rejection(instance_id, sample, "budget")
    if record["rejected"]:
        return Rejection(instance_id, sample, "rejected_locations")
    if float(record["file_f1"]) != 1.0:
        return Rejection(instance_id, sample, "file_f1")
    line_f1 = record["line_f1"]
    if not isinstance(line_f1, (int, float)) or isinstance(line_f1, bool):
        # Brak metryki linii to zadanie bez jednostek linii; nie da się go porównać z progiem.
        return Rejection(instance_id, sample, "line_f1")
    where = f"{instance_id} sample={sample}"
    messages = sft_messages(record["messages"], where)
    locations = _locations(record["locations"], where)
    lines_seen, lines_total = _line_counts(record, locations, where)
    return Candidate(
        instance_id=instance_id,
        sample=sample,
        line_f1=float(line_f1),
        tool_turns=int(record["tool_turns"]),
        locations=locations,
        messages=messages,
        lines_seen=lines_seen,
        lines_total=lines_total,
    )


def select(
    records: Iterable[Mapping[str, Any]], min_line_f1: float = 0.8, max_per_task: int = 2
) -> Selection:
    """Filtry, deduplikacja i limit na zadanie; zwraca rekordy SFT i statystykę odrzuceń."""
    if not 0.0 <= min_line_f1 <= 1.0:
        raise ValueError("--min-line-f1 musi być w [0, 1]")
    if max_per_task < 1:
        raise ValueError("--max-per-task musi być >= 1")
    tools = tool_specs(None)
    counts: Counter[str] = Counter()
    rejections: list[Rejection] = []
    passed: list[Candidate] = []
    by_task: dict[str, int] = {}
    seen: set[tuple[str, tuple[tuple[str, int, int], ...]]] = set()
    kept: list[dict[str, Any]] = []
    n_input = 0
    for record in records:
        n_input += 1
        outcome = _candidate(record, f"rekord {n_input}")
        if isinstance(outcome, Rejection):
            rejections.append(outcome)
            counts[outcome.reason] += 1
            continue
        candidate = outcome
        # `not >=` zamiast `<`: NaN też jest odrzucane, a nie przechodzi jako „nie mniejsze”.
        if not candidate.line_f1 >= min_line_f1:
            rejections.append(Rejection(candidate.instance_id, candidate.sample, "line_f1"))
            counts["line_f1"] += 1
            continue
        if candidate.tool_turns > MAX_TOOL_TURNS:
            rejections.append(Rejection(candidate.instance_id, candidate.sample, "tool_turns"))
            counts["tool_turns"] += 1
            continue
        if _has_incomplete_call(candidate.messages):
            rejections.append(Rejection(candidate.instance_id, candidate.sample, "tool_arguments"))
            counts["tool_arguments"] += 1
            continue
        # Droga do odpowiedzi: odrzucamy tu, przed limitem na zadanie, żeby zły przebieg
        # nie zajął miejsca dobremu.
        if _has_empty_turn(candidate.messages):
            rejections.append(Rejection(candidate.instance_id, candidate.sample, "empty_turn"))
            counts["empty_turn"] += 1
            continue
        if _has_repeated_call(candidate.messages):
            rejections.append(Rejection(candidate.instance_id, candidate.sample, "repeated_call"))
            counts["repeated_call"] += 1
            continue
        if _guessed_lines(candidate):
            rejections.append(Rejection(candidate.instance_id, candidate.sample, "unseen_lines"))
            counts["unseen_lines"] += 1
            continue
        passed.append(candidate)

    # Najlepszy pierwszy: wyższy F1 linii, potem mniej tur, potem niższy numer próby.
    passed.sort(key=lambda c: (c.instance_id, -c.line_f1, c.tool_turns, c.sample))
    for candidate in passed:
        key = (candidate.instance_id, candidate.locations)
        if key in seen:
            rejections.append(Rejection(candidate.instance_id, candidate.sample, "duplicate"))
            counts["duplicate"] += 1
            continue
        if by_task.get(candidate.instance_id, 0) >= max_per_task:
            rejections.append(Rejection(candidate.instance_id, candidate.sample, "limit"))
            counts["limit"] += 1
            continue
        seen.add(key)
        by_task[candidate.instance_id] = by_task.get(candidate.instance_id, 0) + 1
        kept.append(
            {
                "instance_id": candidate.instance_id,
                "messages": candidate.messages,
                "tools": tools,
            }
        )
    return Selection(
        kept=kept,
        rejections=rejections,
        n_input=n_input,
        tasks_with_examples=len(by_task),
        counts=counts,
    )


def load_samples(path: Path) -> list[dict[str, Any]]:
    """Rekordy pliku przebiegów; zły JSON kończy się wyjątkiem z numerem linii."""
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for line_number, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SelectError(f"{path}:{line_number}: zły JSON: {exc.msg}") from None
            if not isinstance(record, dict):
                raise SelectError(f"{path}:{line_number}: rekord nie jest obiektem")
            records.append(record)
    if not records:
        raise SelectError(f"brak przebiegów w {path}")
    return records


def write_sft(selection: Selection, out: Path) -> None:
    """Zapis atomowy: plik częściowy zmienia nazwę dopiero po zapisaniu wszystkich rekordów."""
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_name(out.name + ".part")
    with partial.open("w", encoding="utf-8") as fh:
        for record in selection.kept:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    partial.replace(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--in", dest="inp", required=True, type=Path, help="przebiegi (jsonl)")
    parser.add_argument("--out", required=True, type=Path, help="dane SFT (jsonl)")
    parser.add_argument("--min-line-f1", type=float, default=0.8)
    parser.add_argument("--max-per-task", type=int, default=2)
    args = parser.parse_args(argv)

    selection = select(load_samples(args.inp), args.min_line_f1, args.max_per_task)
    write_sft(selection, args.out)
    print(selection.report())
    print(f"zapisano: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
