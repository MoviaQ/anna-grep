"""Wspólne pomocnicze dla skryptów treningowych (`collect`, `teacher`, `trim`, `migrate_seen`).

Wydzielone z `collect.py`, żeby `trim` i `migrate_seen` nie ciągnęły zależności klienta
llama.cpp ani uruchamiania ewaluacji.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from anna_grep.answer import Location
from anna_grep.harness.scoring import GoldTask, ScoringError, gold_task_from_record, score_task
from anna_grep.train.tasks import VerifiedIndex, assert_no_overlap

log = logging.getLogger("train_common")
ROOT = Path(__file__).resolve().parents[3]
TRAIN_DATASET = "swegym"  # D-005: zbiór treningowy to SWE-Gym, rozłączny z Verified


class TrainingDataError(Exception):
    """Plik zadań treningowych nie ma wymaganych danych; odmawiamy, nie zgadujemy."""


@dataclass(frozen=True)
class TrainingTask:
    """Zadanie treningowe: wzorzec do punktacji i commit, na którym zgłoszenie występuje.

    Treść zgłoszenia nie jest częścią rekordu gold (ten sam schemat co Verified), więc
    `collect` dostaje ją osobno jako mapę `instance_id -> problem_statement` ze zbioru.
    """

    gold: GoldTask
    base_commit: str

    @property
    def instance_id(self) -> str:
        return self.gold.instance_id


def load_training_tasks(path: Path) -> list[TrainingTask]:
    """Zadania z pliku w formacie `gold.jsonl` (ten sam, który czyta `scoring.load_gold`).

    Rekordy niekwalifikowane (`eligible: false`) są pomijane jak w `load_gold`: wzorzec
    bez 1–5 plików nie da się punktować. Brak `base_commit` to błąd danych.
    """
    tasks: list[TrainingTask] = []
    skipped = 0
    with path.open(encoding="utf-8") as fh:
        for line_number, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise TrainingDataError(f"{path}:{line_number}: zły JSON: {exc.msg}") from None
            instance_id = record.get("instance_id")
            if not isinstance(instance_id, str) or not instance_id:
                raise TrainingDataError(f"{path}:{line_number}: brak instance_id")
            if not record.get("eligible", False):
                skipped += 1
                continue
            commit = record.get("base_commit")
            if not isinstance(commit, str) or not commit:
                raise TrainingDataError(f"{instance_id}: brak base_commit")
            try:
                gold = gold_task_from_record(record)
            except ScoringError as exc:
                raise TrainingDataError(str(exc)) from None
            tasks.append(TrainingTask(gold, commit))
    if not tasks:
        raise TrainingDataError(f"brak kwalifikowanych zadań w {path}")
    if skipped:
        log.warning("%s: pominięto %d niekwalifikowanych rekordów", path, skipped)
    return tasks


def check_no_leak(tasks: Sequence[TrainingTask], verified: VerifiedIndex) -> None:
    """`OverlapError`, gdy zadanie albo jego repozytorium jest w Verified (D-005, D-026).

    Ta sama reguła co przy budowaniu zbioru (`tasks.assert_no_overlap`), więc ręcznie
    złożony plik `--gold` nie przejdzie przez słabszą kontrolę.
    """
    assert_no_overlap(
        [{"instance_id": t.instance_id, "repo": t.gold.repo} for t in tasks], verified
    )


def scored_fields(locations: Sequence[Location], gold: GoldTask) -> dict[str, Any]:
    """Pola rekordu zależne od odpowiedzi: F1 i pozycje. Wspólne dla `collect` i `trim`."""
    score = score_task(locations, gold)
    return {
        "file_f1": score.files.f1,
        "line_f1": None if score.lines is None else score.lines.f1,
        "locations": [[x.path, x.start_line, x.end_line] for x in locations],
    }
