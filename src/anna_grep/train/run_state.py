"""Stan długiego treningu na dysku: punkty kontrolne, dzienniki i decyzja o zatrzymaniu.

Punkt kontrolny liczy się dopiero z plikiem `complete.json` (rozmiary i sumy), bo maszyna może
zniknąć w połowie zapisu na Dysk Google.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import fmean
from typing import Any

from anna_grep.harness.scoring import cluster_bootstrap_ci
from anna_grep.train.common import TrainingDataError

log = logging.getLogger("run_state")

SEAL = "complete.json"
METRICS = ("file_f1", "line_f1")
Row = Mapping[str, Any]


def _digest(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _digests(checkpoint: Path) -> dict[str, str]:
    return {
        str(p.relative_to(checkpoint)): _digest(p)
        for p in sorted(checkpoint.rglob("*"))
        if p.is_file() and p.name != SEAL
    }


def seal_checkpoint(checkpoint: Path) -> None:
    (checkpoint / SEAL).write_text(json.dumps(_digests(checkpoint), indent=2) + "\n", "utf-8")


def _is_complete(checkpoint: Path) -> bool:
    seal = checkpoint / SEAL
    if not seal.is_file():
        return False
    try:
        expected = json.loads(seal.read_text("utf-8"))
    except ValueError:
        return False
    return bool(expected) and expected == _digests(checkpoint)


def checkpoint_step(checkpoint: Path) -> int:
    return int(checkpoint.name.removeprefix("checkpoint-"))


def last_checkpoint(directory: Path) -> Path | None:
    found = sorted(directory.glob("checkpoint-*"), key=checkpoint_step, reverse=True)
    for checkpoint in found:
        if _is_complete(checkpoint):
            return checkpoint
        log.warning("%s: pominięty, zapis niepełny", checkpoint)
    if len(found) > 1:
        raise TrainingDataError(
            f"{directory}: żaden z {len(found)} punktów kontrolnych nie jest pełny"
        )
    return None


def read_rows(path: Path, max_step: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    lines = path.read_text("utf-8").splitlines()
    for number, line in enumerate(lines, start=1):
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            if number == len(lines):
                log.warning("%s: ostatni wiersz urwany, pominięty", path)
                break
            raise TrainingDataError(f"{path}:{number}: zły JSON: {exc.msg}") from exc
        if row["step"] <= max_step:
            rows.append(row)
    return rows


def write_rows(path: Path, rows: Sequence[Row]) -> None:
    draft = path.with_name(f"{path.name}.tmp")
    draft.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8")
    draft.replace(path)


def check_same_order(rows: Sequence[Row], order: Sequence[str], per_step: int, step: int) -> None:
    done: dict[int, set[str]] = {}
    for row in rows:
        done.setdefault(row["step"], set()).add(row["instance_id"])
    for i in range(step):
        expected = set(order[i * per_step : (i + 1) * per_step])
        if done.get(i) != expected:
            raise TrainingDataError(
                f"krok {i} był na zadaniach {sorted(done.get(i, set()))}, a teraz wypadają "
                f"{sorted(expected)}; uruchom ponownie, gdy wszystkie repozytoria się pobiorą"
            )


def _by_task(rows: Sequence[Row], step: int, metric: str) -> dict[str, float]:
    values: dict[str, list[float]] = {}
    for row in rows:
        if row["step"] == step and row[metric] is not None:
            values.setdefault(row["instance_id"], []).append(row[metric])
    return {task: fmean(v) for task, v in values.items()}


def compare(
    rows: Sequence[Row], reference: int, step: int, repo_of: Mapping[str, str]
) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for metric in METRICS:
        before, now = _by_task(rows, reference, metric), _by_task(rows, step, metric)
        if not before or before.keys() != now.keys():
            raise TrainingDataError(f"pomiary w krokach {reference} i {step} mają różne zadania")
        by_repo: dict[str, list[float]] = {}
        for task, value in now.items():
            by_repo.setdefault(repo_of[task], []).append(value - before[task])
        low, high = cluster_bootstrap_ci(by_repo)
        out[metric] = {
            "mean": round(fmean(now.values()), 4),
            "delta": round(fmean(now[t] - before[t] for t in now), 4),
            "ci_low": round(low, 4),
            "ci_high": round(high, 4),
        }
    return out


def compare_to_start(
    rows: Sequence[Row], step: int, repo_of: Mapping[str, str]
) -> dict[str, dict[str, float]]:
    return compare(rows, 0, step, repo_of)


def measured_steps(rows: Sequence[Row]) -> list[int]:
    return sorted({row["step"] for row in rows})


def _best(rows: Sequence[Row], steps: Sequence[int]) -> int:
    return max(steps, key=lambda s: fmean(r["reward"] for r in rows if r["step"] == s))


def confirmed_drop(rows: Sequence[Row], repo_of: Mapping[str, str]) -> list[str]:
    steps = measured_steps(rows)
    earlier, recent = steps[:-2], steps[-2:]
    if not earlier:
        return []
    reference = _best(rows, earlier)
    results = [compare(rows, reference, s, repo_of) for s in recent]
    return [m for m in METRICS if all(r[m]["ci_high"] < 0 for r in results)]


def best_step(rows: Sequence[Row]) -> int:
    steps = [s for s in measured_steps(rows) if s > 0]
    if not steps:
        raise TrainingDataError("brak pomiarów po kroku 0")
    return _best(rows, steps)
