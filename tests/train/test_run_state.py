"""Stan długiego treningu: punkty kontrolne, dzienniki, porównanie ze startem."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from anna_grep.train.common import TrainingDataError
from anna_grep.train.run_state import (
    best_step,
    check_same_order,
    compare_to_start,
    confirmed_drop,
    last_checkpoint,
    read_rows,
    seal_checkpoint,
    write_rows,
)


def _checkpoint(root: Path, step: int, *, sealed: bool = True) -> Path:
    path = root / f"checkpoint-{step}"
    path.mkdir(parents=True)
    (path / "optimizer.pt").write_bytes(b"stan" * step)
    if sealed:
        seal_checkpoint(path)
    return path


def test_najnowszy_pelny_punkt_kontrolny(tmp_path: Path) -> None:
    good = _checkpoint(tmp_path, 90)
    truncated = _checkpoint(tmp_path, 100)
    (truncated / "optimizer.pt").write_bytes(b"stan")
    _checkpoint(tmp_path, 200, sealed=False)
    assert last_checkpoint(tmp_path) == good


def test_urwany_pierwszy_zapis_to_brak_punktu_a_wiecej_to_blad(tmp_path: Path) -> None:
    assert last_checkpoint(tmp_path / "brak") is None
    _checkpoint(tmp_path, 10, sealed=False)
    assert last_checkpoint(tmp_path) is None
    _checkpoint(tmp_path, 20, sealed=False)
    with pytest.raises(TrainingDataError, match="żaden z 2 punktów"):
        last_checkpoint(tmp_path)


def test_dziennik_pomija_urwany_koniec_ale_nie_zly_srodek(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    write_rows(path, [{"step": 0}, {"step": 1}, {"step": 2}])
    assert read_rows(path, 1) == [{"step": 0}, {"step": 1}]
    path.write_text('{"step": 0}\n{"ste', "utf-8")
    assert read_rows(path, 9) == [{"step": 0}]
    path.write_text('{"ste\n{"step": 0}\n', "utf-8")
    with pytest.raises(TrainingDataError, match="zły JSON"):
        read_rows(path, 9)


def test_inna_kolejnosc_zadan_blokuje_wznowienie() -> None:
    rows = [{"step": s, "instance_id": i} for s, i in ((0, "a"), (0, "b"), (1, "c"), (1, "d"))]
    check_same_order(rows, ["a", "b", "c", "d", "e"], 2, 2)
    with pytest.raises(TrainingDataError, match="krok 1"):
        check_same_order(rows, ["a", "b", "d", "e"], 2, 2)


REPOS = {f"t{i}": f"r{i}" for i in range(12)}


def _measure(step: int, file_f1: float, line_f1: float | None) -> list[dict[str, Any]]:
    return [
        {"step": step, "instance_id": t, "reward": file_f1, "file_f1": file_f1, "line_f1": line_f1}
        for t in REPOS
    ]


def test_spadek_wymaga_dwoch_pomiarow_z_rzedu_w_tej_samej_mierze() -> None:
    start = _measure(0, 0.6, 0.4)
    once = [*start, *_measure(100, 0.5, 0.4)]
    assert confirmed_drop(once, REPOS) == []
    assert confirmed_drop([*once, *_measure(200, 0.6, 0.3)], REPOS) == []
    assert confirmed_drop([*once, *_measure(200, 0.5, 0.5)], REPOS) == ["file_f1"]


def test_spadek_liczy_sie_od_najlepszego_wczesniejszego_pomiaru() -> None:
    rows = [*_measure(0, 0.6, 0.4), *_measure(100, 0.8, 0.5), *_measure(200, 0.7, 0.5)]
    assert confirmed_drop(rows, REPOS) == []
    assert confirmed_drop([*rows, *_measure(300, 0.7, 0.5)], REPOS) == ["file_f1"]
    assert confirmed_drop([*rows, *_measure(300, 0.8, 0.5)], REPOS) == []


def test_porownanie_ze_startem_i_najlepszy_krok() -> None:
    rows = [*_measure(0, 0.9, 0.4), *_measure(100, 0.7, 0.5), *_measure(200, 0.6, 0.5)]
    change = compare_to_start(rows, 100, REPOS)
    assert change["line_f1"] == {"mean": 0.5, "delta": 0.1, "ci_low": 0.1, "ci_high": 0.1}
    assert best_step(rows) == 100
    with pytest.raises(TrainingDataError, match="różne zadania"):
        compare_to_start(rows[:-1], 200, REPOS)
    with pytest.raises(TrainingDataError, match="brak pomiarów"):
        best_step(rows[: len(REPOS)])
