"""Buduje gold treningowy z `SWE-Gym/SWE-Gym` w tym samym formacie co `eval/tasks/gold.jsonl`.

Użycie (z katalogu repozytorium):

    uv run python -m anna_grep.train.tasks --out eval/cache/train-gold.jsonl --max-tasks 50

Zasady:
- zbiór treningowy nie może przeciekać do ewaluacji (D-005): zadanie, którego
  `instance_id` albo `repo` występuje w SWE-bench Verified, jest pomijane, a powód
  trafia do logu i do pliku `.meta.json`; gotowy plik przechodzi `assert_no_overlap`;
- rekordy buduje ten sam kod co Verified (`build_gold.build_all`), więc schemat jest
  wspólny i `scoring.load_gold` czyta wynik bez zmian;
- zadanie, którego patch się nie nakłada, jest pomijane (inaczej niż w Verified, gdzie
  przerywa budowanie); lista idzie do logu i do `.meta.json`. Budowanie przerywa
  dopiero brak jakiegokolwiek poprawnego rekordu.
"""

import argparse
import hashlib
import json
import logging
import sys
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from anna_grep.harness.build_gold import build_all
from anna_grep.harness.dataset import PINS, Task, fetch, load_tasks
from anna_grep.harness.fingerprint import source_fingerprint
from anna_grep.harness.git_repo import GitError

log = logging.getLogger("train_tasks")

TRAIN_SPLIT = "train"


class OverlapError(Exception):
    """Zadanie treningowe pokrywa się z SWE-bench Verified (przeciek do ewaluacji)."""


class TrainingBuildError(Exception):
    """Nie udało się zbudować wzorca; nic nie zapisano."""


# Cokolwiek, co ma `instance_id` i `repo`: `Task` ze zbioru albo rekord gold z pliku.
Identified = Task | dict[str, Any]


@dataclass(frozen=True)
class VerifiedIndex:
    """Identyfikatory i repozytoria wszystkich zadań SWE-bench Verified (500, D-026)."""

    instance_ids: frozenset[str]
    repos: frozenset[str]

    def __post_init__(self) -> None:
        object.__setattr__(self, "instance_ids", frozenset(i.casefold() for i in self.instance_ids))
        object.__setattr__(self, "repos", frozenset(r.casefold() for r in self.repos))


@dataclass(frozen=True)
class Skip:
    """Zadanie pominięte przy budowaniu, z jawnym powodem."""

    instance_id: str
    repo: str
    reason: str


def load_verified_index(cache_dir: Path) -> VerifiedIndex:
    """Wczytuje `instance_id` i `repo` z przypiętego zbioru Verified (bez klonów)."""
    path = fetch(PINS["verified"], cache_dir)
    rows = pq.read_table(path, columns=["instance_id", "repo"]).to_pylist()
    if not rows:
        raise TrainingBuildError(f"zbiór Verified w {path} jest pusty")
    return VerifiedIndex(
        instance_ids=frozenset(row["instance_id"] for row in rows),
        repos=frozenset(row["repo"] for row in rows),
    )


def _identity(task: Identified) -> tuple[str, str]:
    if isinstance(task, dict):
        return str(task["instance_id"]), str(task["repo"])
    return task.instance_id, task.repo


def overlap_reason(task: Identified, verified: VerifiedIndex) -> str | None:
    """Powód przecieku albo None, gdy zadanie jest rozłączne ze zbiorem Verified."""
    instance_id, repo = _identity(task)
    hits = []
    if instance_id.casefold() in verified.instance_ids:
        hits.append("instance_id")
    if repo.casefold() in verified.repos:
        hits.append("repo")
    return f"{' i '.join(hits)} w SWE-bench Verified" if hits else None


def assert_no_overlap(tasks: Iterable[Identified], verified: VerifiedIndex) -> None:
    """Zgłasza wyjątek, gdy któreś zadanie pokrywa się z Verified. Nie ostrzega — przerywa."""
    leaked: list[str] = []
    for task in tasks:
        reason = overlap_reason(task, verified)
        if reason is not None:
            instance_id, repo = _identity(task)
            leaked.append(f"{instance_id} ({repo}): {reason}")
    if leaked:
        raise OverlapError(
            f"{len(leaked)} zadań treningowych przecieka do SWE-bench Verified: "
            + "; ".join(sorted(leaked))
        )


def filter_overlap(tasks: Sequence[Task], verified: VerifiedIndex) -> tuple[list[Task], list[Skip]]:
    """Dzieli zadania na rozłączne z Verified i pominięte z powodem (D-005)."""
    kept: list[Task] = []
    skipped: list[Skip] = []
    for task in tasks:
        reason = overlap_reason(task, verified)
        if reason is None:
            kept.append(task)
        else:
            skipped.append(Skip(task.instance_id, task.repo, reason))
    return kept, skipped


def _write_text(path: Path, text: str) -> None:
    """Zapis przez plik tymczasowy: przerwany proces nie zostawia niepełnego wzorca."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    partial.write_text(text, encoding="utf-8")
    partial.replace(path)


def _log_skipped(skipped: Sequence[Skip]) -> None:
    if not skipped:
        log.info("pominięto 0 zadań: zbiór jest rozłączny z SWE-bench Verified")
        return
    by_repo = Counter(skip.repo for skip in skipped)
    log.info(
        "pominięto %d zadań pokrywających się z SWE-bench Verified (repozytoria: %s)",
        len(skipped),
        ", ".join(f"{repo} ({n})" for repo, n in sorted(by_repo.items())),
    )
    for skip in skipped:
        log.info("  pominięte %s: %s", skip.instance_id, skip.reason)


def split_failures(failures: Sequence[str], repos: dict[str, str]) -> list[Skip]:
    """Błędy z `build_all` (`"<id>: powód"`) jako pominięcia; nieznane id to błąd danych."""
    skips: list[Skip] = []
    for failure in failures:
        instance_id, _, reason = failure.partition(": ")
        if instance_id not in repos:
            raise TrainingBuildError(f"błąd budowania bez znanego zadania: {failure[:120]}")
        skips.append(Skip(instance_id, repos[instance_id], reason))
    return skips


def build_training_gold(
    out: Path,
    *,
    cache_dir: Path,
    repos_dir: Path,
    max_tasks: int | None = None,
) -> dict[str, Any]:
    """Buduje gold treningowy, zapisuje `out` i `.meta.json`; zwraca metadane."""
    if max_tasks is not None and max_tasks < 1:
        raise TrainingBuildError(f"--max-tasks musi być dodatnie, a jest {max_tasks}")
    pin = PINS["swegym"]
    tasks = load_tasks(fetch(pin, cache_dir))
    verified = load_verified_index(cache_dir)

    kept, skipped = filter_overlap(tasks, verified)
    _log_skipped(skipped)

    kept.sort(key=lambda task: task.instance_id)
    if max_tasks is not None:
        kept = kept[:max_tasks]
        log.info("limit --max-tasks: zostaje %d zadań", len(kept))
    if not kept:
        raise TrainingBuildError(
            f"po odfiltrowaniu nie zostało żadne zadanie (pominięto {len(skipped)})"
        )

    # Blokada przed budowaniem: nie klonujemy i nie liczymy patcha zadania, które przecieka.
    assert_no_overlap(kept, verified)

    repos_dir.mkdir(parents=True, exist_ok=True)
    splits = {task.instance_id: TRAIN_SPLIT for task in kept}
    records, failures = build_all(kept, repos_dir, pin.label, splits)
    # Inaczej niż Verified (tam każdy błąd przerywa): zbiór treningowy jest duży i część
    # patchy z SWE-Gym się nie nakłada (12 z 2438). Pomijamy je jawnie, z listą w logu
    # i liczbą w metadanych; zbiór treningowy nie musi być kompletny.
    build_skips = split_failures(failures, {t.instance_id: t.repo for t in kept})
    for skip in build_skips:
        log.warning("pominięte przy budowaniu %s: %s", skip.instance_id, skip.reason[:120])
    if not records:
        raise TrainingBuildError("żadne zadanie nie zbudowało się poprawnie")

    lines = [json.dumps(record, ensure_ascii=False, sort_keys=False) + "\n" for record in records]
    text = "".join(lines)
    _write_text(out, text)

    # Blokada na gotowym pliku: czytamy to, co faktycznie trafi na dysk.
    written = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert_no_overlap(written, verified)

    meta: dict[str, Any] = {
        "dataset": pin.label,
        "dataset_key": "swegym",
        "records": len(written),
        "splits": dict(sorted(Counter(r["split"] for r in written).items())),
        "eligible": sum(1 for r in written if r["eligible"]),
        "repos": len({r["repo"] for r in written}),
        "skipped_overlap": len(skipped),
        "skipped_reasons": dict(sorted(Counter(s.reason for s in skipped).items())),
        "skipped_build": [s.instance_id for s in build_skips],
        "fingerprint": source_fingerprint(Path(__file__).resolve().parents[1] / "harness"),
        "gold_sha256": hashlib.sha256(text.encode()).hexdigest(),
    }
    _write_text(
        out.with_suffix(".meta.json"),
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
    )
    log.info(
        "zapisano %d rekordów do %s (%d zadań w zbiorze, %d pominiętych)",
        len(written),
        out,
        len(tasks),
        len(skipped),
    )
    return meta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=Path("eval/cache/train-gold.jsonl"))
    parser.add_argument("--cache", type=Path, default=Path("eval/cache"))
    parser.add_argument("--repos", type=Path, default=Path("eval/repos"))
    parser.add_argument("--max-tasks", type=int, default=None)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    try:
        build_training_gold(
            args.out,
            cache_dir=args.cache,
            repos_dir=args.repos,
            max_tasks=args.max_tasks,
        )
    except OverlapError as exc:
        log.error("przeciek do ewaluacji: %s", exc)
        return 1
    except TrainingBuildError as exc:
        log.error("%s", exc)
        return 1
    except GitError as exc:
        log.error("błąd gita: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
