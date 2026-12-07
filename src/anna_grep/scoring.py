"""Punktacja jednego zadania: pliki i linie (D-006, D-021).

Konwencje (jawne, bo literatura różni się w szczegółach):
- Wzorzec nie może być pusty: zadanie bez wzorca to błąd zbioru, a nie zero.
- Pusta odpowiedź (także awaria modelu, D-015) daje precyzję, kompletność i F1 równe 0.
- Nakładające się zakresy w odpowiedzi liczą się raz (suma zbiorów linii).
- Ciasność (SHERLOC) = |linie wzorca| / |linie zwrócone|, najwyżej 1;
  0 przy pustej odpowiedzi.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from anna_grep.answer import Location

Gold = Mapping[str, list[tuple[int, int]]]  # ścieżka -> zakresy domknięte, od 1


@dataclass(frozen=True)
class PRF:
    precision: float
    recall: float
    f1: float


@dataclass(frozen=True)
class TaskScore:
    files: PRF
    lines: PRF
    tightness: float
    n_pred_lines: int
    n_gold_lines: int


def prf(predicted: set, gold: set) -> PRF:
    if not gold:
        raise ValueError("zbiór wzorcowy jest pusty")
    if not predicted:
        return PRF(0.0, 0.0, 0.0)
    hit = len(predicted & gold)
    p = hit / len(predicted)
    r = hit / len(gold)
    f1 = 0.0 if hit == 0 else 2 * p * r / (p + r)
    return PRF(p, r, f1)


def _line_set(ranges: Iterable[tuple[str, int, int]]) -> set[tuple[str, int]]:
    out: set[tuple[str, int]] = set()
    for path, start, end in ranges:
        if start < 1 or end < start:
            raise ValueError(f"zły zakres {path}:{start}-{end}")
        out.update((path, i) for i in range(start, end + 1))
    return out


def score_task(predicted: list[Location], gold: Gold) -> TaskScore:
    if not gold:
        raise ValueError("wzorzec jest pusty")
    gold_files = set(gold)
    gold_lines = _line_set((p, s, e) for p, rs in gold.items() for s, e in rs)
    if not gold_lines:
        raise ValueError("wzorzec nie zawiera żadnych linii")
    pred_files = {loc.path for loc in predicted}
    pred_lines = _line_set((loc.path, loc.start_line, loc.end_line) for loc in predicted)
    tightness = min(1.0, len(gold_lines) / len(pred_lines)) if pred_lines else 0.0
    return TaskScore(
        files=prf(pred_files, gold_files),
        lines=prf(pred_lines, gold_lines),
        tightness=tightness,
        n_pred_lines=len(pred_lines),
        n_gold_lines=len(gold_lines),
    )
