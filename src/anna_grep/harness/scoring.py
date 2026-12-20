"""Punktacja odpowiedzi względem `gold.jsonl` (D-006, D-021, D-025, D-028, D-029).

Pliki: precyzja, kompletność i F1 zbioru ścieżek. Wzorzec plików to wszystkie pliki rekordu,
także usunięte i te bez metryki linii.

Linie (D-025, hybryda):
- **kompletność** po jednostkach: każda zmieniona linia starej strony to jednostka trafiona,
  gdy odpowiedź ją zawiera; każde miejsce samego dopisania to jedna jednostka, trafiona, gdy
  odpowiedź zawiera którąkolwiek z kotwic (linię tuż przed albo tuż po);
- **precyzja** po regionach (D-028): zwrócona linia jest poprawna, gdy leży w regionie wzorca
  tego pliku, a błędna, gdy leży poza regionami albo w pliku spoza wzorca;
- linie zwrócone w pliku wzorca bez metryki linii (`line_scored: false`, np. plik usunięty)
  nie są ani poprawne, ani błędne: liczymy je osobno (`n_lines_unscored`), bo D-006 każe
  punktować takie pliki tylko na poziomie pliku;
- **ciasność** (SHERLOC) = linie regionów wzorca / linie zwrócone w punktowanych plikach,
  najwyżej 1.

Konwencje:
- pusta odpowiedź i awaria modelu (D-015) dają 0 we wszystkich metrykach i zostają w średniej;
- zadanie bez jednostek linii ma metryki linii `None` (a nie 0): agregacja podaje, ile takich
  zadań było, zamiast wliczać je do średniej jako zero albo jedynkę.
"""

from __future__ import annotations

import json
import random
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean
from typing import Any

from anna_grep.answer import Location, truncate
from anna_grep.limits import MAX_FILES

LINE_THRESHOLDS = (100, 200, 300)  # D-029


class ScoringError(Exception):
    """Dane wejściowe punktacji są niespójne (np. brak odpowiedzi dla zadania)."""


# --- wzorzec ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GoldFile:
    path: str
    line_scored: bool
    changed_lines: tuple[int, ...]
    insertions: tuple[tuple[int | None, int | None], ...]  # kotwice (przed, po)
    regions: tuple[tuple[int, int], ...]  # domknięte, od 1

    def region_lines(self) -> set[int]:
        return {i for start, end in self.regions for i in range(start, end + 1)}


@dataclass(frozen=True)
class GoldTask:
    instance_id: str
    repo: str
    split: str
    files: tuple[GoldFile, ...]

    @property
    def paths(self) -> frozenset[str]:
        return frozenset(f.path for f in self.files)

    @property
    def n_units(self) -> int:
        return sum(len(f.changed_lines) + len(f.insertions) for f in self.files if f.line_scored)


def gold_task_from_record(record: dict[str, Any]) -> GoldTask:
    """Rekord `gold.jsonl` -> GoldTask. Zadanie niekwalifikowane jest odrzucane z powodem."""
    if not record["eligible"]:
        raise ScoringError(
            f"{record['instance_id']}: zadanie niekwalifikowane ({record['ineligible_reason']})"
        )
    files: list[GoldFile] = []
    for f in record["files"]:
        insertions = tuple((i["before"], i["after"]) for i in f["insertions"])
        if any(before is None and after is None for before, after in insertions):
            raise ScoringError(f"{record['instance_id']}: dopisanie bez kotwic w {f['path']}")
        files.append(
            GoldFile(
                path=f["path"],
                line_scored=f["line_scored"],
                changed_lines=tuple(f["changed_lines"]),
                insertions=insertions,
                regions=tuple((r["start"], r["end"]) for r in f["regions"]),
            )
        )
    if not files:
        raise ScoringError(f"{record['instance_id']}: wzorzec bez plików")
    return GoldTask(record["instance_id"], record["repo"], record["split"], tuple(files))


def load_gold(path: Path, split: str | None = None) -> list[GoldTask]:
    """Kwalifikowane zadania z `gold.jsonl`, opcjonalnie z jednego podziału (D-026)."""
    tasks: list[GoldTask] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            record = json.loads(line)
            if not record["eligible"]:
                continue  # D-015: egzamin obejmuje zadania z 1–5 plikami; powód jest w rekordzie
            if split is None or record["split"] == split:
                tasks.append(gold_task_from_record(record))
    if not tasks:
        raise ScoringError(f"brak zadań w {path} dla podziału {split!r}")
    return tasks


def oracle_answer(task: GoldTask) -> list[Location]:
    """Odpowiedź idealna: regiony wzorca. Służy do sprawdzenia, że metryki dają na niej 1."""
    out: list[Location] = []
    for f in task.files:
        if f.line_scored:
            out.extend(Location(f.path, s, e) for s, e in f.regions)
        else:
            out.append(Location(f.path, 1, 1))
    return out


# --- jedno zadanie ---------------------------------------------------------------------


@dataclass(frozen=True)
class PRF:
    precision: float
    recall: float
    f1: float


ZERO = PRF(0.0, 0.0, 0.0)


def _prf(precision: float, recall: float) -> PRF:
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    return PRF(precision, recall, f1)


@dataclass(frozen=True)
class TaskScore:
    files: PRF
    lines: PRF | None  # None: zadanie bez jednostek linii
    tightness: float | None
    n_units: int
    n_units_hit: int
    n_lines_correct: int
    n_lines_wrong: int
    n_lines_unscored: int
    n_lines_repeated: int  # linie zwrócone więcej niż raz (D-031): zjadają budżet, nic nie dają


def score_task(predicted: Sequence[Location], gold: GoldTask) -> TaskScore:
    pred_files = {loc.path for loc in predicted}
    gold_files = gold.paths
    if pred_files:
        hit = len(pred_files & gold_files)
        files = _prf(hit / len(pred_files), hit / len(gold_files))
    else:
        files = ZERO

    pred_lines: dict[str, set[int]] = {}
    for loc in predicted:
        pred_lines.setdefault(loc.path, set()).update(range(loc.start_line, loc.end_line + 1))

    by_path = {f.path: f for f in gold.files}
    correct = wrong = unscored = 0
    region_total = 0
    units = units_hit = 0
    for f in gold.files:
        if not f.line_scored:
            continue
        region_total += sum(e - s + 1 for s, e in f.regions)
        seen = pred_lines.get(f.path, set())
        units += len(f.changed_lines) + len(f.insertions)
        units_hit += sum(1 for line in f.changed_lines if line in seen)
        units_hit += sum(1 for b, a in f.insertions if b in seen or a in seen)
    for path, lines in pred_lines.items():
        gf = by_path.get(path)
        if gf is None:
            wrong += len(lines)
        elif not gf.line_scored:
            unscored += len(lines)
        else:
            inside = len(lines & gf.region_lines())
            correct += inside
            wrong += len(lines) - inside

    if units == 0:
        lines_prf, tightness = None, None
    else:
        scored = correct + wrong
        precision = correct / scored if scored else 0.0
        lines_prf = _prf(precision, units_hit / units)
        tightness = min(1.0, region_total / scored) if scored else 0.0
    return TaskScore(
        files=files,
        lines=lines_prf,
        tightness=tightness,
        n_units=units,
        n_units_hit=units_hit,
        n_lines_correct=correct,
        n_lines_wrong=wrong,
        n_lines_unscored=unscored,
        n_lines_repeated=sum(loc.n_lines for loc in predicted)
        - sum(len(lines) for lines in pred_lines.values()),
    )


def score_at_thresholds(
    predicted: Sequence[Location], gold: GoldTask, thresholds: Iterable[int] = LINE_THRESHOLDS
) -> dict[int | None, TaskScore]:
    """Wynik po ucięciu odpowiedzi do 5 plików i progu linii (D-029); `None` = bez progu linii."""
    out: dict[int | None, TaskScore] = {}
    for limit in (*thresholds, None):
        kept = truncate(list(predicted), max_files=MAX_FILES, max_lines=limit).locations
        out[limit] = score_task(kept, gold)
    return out


# --- przebieg i agregacja --------------------------------------------------------------


@dataclass(frozen=True)
class Failed:
    """Jawna awaria systemu dla zadania (D-015). Liczy się jako pusta odpowiedź."""

    reason: str


Prediction = list[Location] | Failed


def score_run(
    predictions: Mapping[str, Prediction],
    tasks: Sequence[GoldTask],
    thresholds: Iterable[int] = LINE_THRESHOLDS,
) -> dict[str, dict[int | None, TaskScore]]:
    """Punktuje wszystkie zadania. Brak odpowiedzi albo odpowiedź spoza zbioru to błąd."""
    expected = {t.instance_id for t in tasks}
    missing = sorted(expected - predictions.keys())
    extra = sorted(predictions.keys() - expected)
    if missing or extra:
        raise ScoringError(f"odpowiedzi nie pasują do zadań: brak {missing}, nadmiarowe {extra}")
    thresholds = tuple(thresholds)
    out: dict[str, dict[int | None, TaskScore]] = {}
    for task in tasks:
        pred = predictions[task.instance_id]
        locations = [] if isinstance(pred, Failed) else pred
        out[task.instance_id] = score_at_thresholds(locations, task, thresholds)
    return out


@dataclass(frozen=True)
class Summary:
    mean: float
    ci_low: float  # 95%, bootstrap grupowy po repozytoriach
    ci_high: float
    n: int  # zadania z wartością metryki
    n_missing: int  # zadania, dla których metryka jest None
    per_repo: dict[str, tuple[float, int]]  # repo -> (średnia, liczba zadań)


def cluster_bootstrap_ci(
    values_by_cluster: dict[str, list[float]], n_resamples: int = 2000, seed: int = 0
) -> tuple[float, float]:
    """95% przedział percentylowy; losujemy repozytoria ze zwracaniem, nie zadania.

    Zadania z jednego repozytorium są skorelowane, więc naiwny bootstrap po zadaniach
    zaniża niepewność (raport 2026-12-03, poradnik Anthropic o słupkach błędu).
    """
    clusters = [v for v in values_by_cluster.values() if v]
    if not clusters:
        raise ScoringError("brak wartości do bootstrapu")
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(n_resamples):
        sample = [x for _ in clusters for x in rng.choice(clusters)]
        means.append(fmean(sample))
    means.sort()
    return means[int(0.025 * (n_resamples - 1))], means[int(0.975 * (n_resamples - 1))]


def summarize(
    scores: Mapping[str, TaskScore],
    tasks: Sequence[GoldTask],
    metric: Callable[[TaskScore], float | None],
) -> Summary:
    repo_of = {t.instance_id: t.repo for t in tasks}
    if scores.keys() != repo_of.keys():
        raise ScoringError("wyniki i zadania dotyczą różnych zbiorów")
    by_repo: dict[str, list[float]] = {}
    missing = 0
    for iid, score in scores.items():
        value = metric(score)
        if value is None:
            missing += 1
            continue
        by_repo.setdefault(repo_of[iid], []).append(value)
    values = [v for vs in by_repo.values() for v in vs]
    if not values:
        raise ScoringError("metryka nie ma żadnej wartości")
    low, high = cluster_bootstrap_ci(by_repo)
    return Summary(
        mean=fmean(values),
        ci_low=low,
        ci_high=high,
        n=len(values),
        n_missing=missing,
        per_repo={r: (fmean(vs), len(vs)) for r, vs in sorted(by_repo.items())},
    )
