"""Wybór zadań do GRPO: sygnał, wykluczenia i przeplatanie projektów."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from anna_grep.harness.scoring import gold_task_from_record
from anna_grep.train import rl_tasks
from anna_grep.train.common import TrainingDataError
from anna_grep.train.rl_tasks import interleave, main, sampled_rewards, select_tasks, signal_stats
from anna_grep.train.rollout import RewardWeights
from anna_grep.train.tasks import OverlapError, VerifiedIndex


def _task(instance_id: str, repo: str = "o/a", *, eligible: bool = True) -> dict[str, Any]:
    gold_file = {
        "path": "a.py",
        "line_scored": True,
        "changed_lines": [1],
        "insertions": [],
        "regions": [{"start": 1, "end": 1}],
    }
    return {
        "instance_id": instance_id,
        "repo": repo,
        "split": "train",
        "eligible": eligible,
        "files": [gold_file],
    }


def _rollouts(instance_id: str, hits: list[bool]) -> list[dict[str, Any]]:
    return [
        {"instance_id": instance_id, "sample": k, "locations": [["a.py" if hit else "b.py", 1, 1]]}
        for k, hit in enumerate(hits)
    ]


def test_proba_zachlanna_nie_liczy_sie_do_rozrzutu() -> None:
    gold = {"t": gold_task_from_record(_task("t"))}
    rewards = sampled_rewards(_rollouts("t", [True, False, False]), gold, RewardWeights())
    assert rewards == {"t": [0.0, 0.0]}
    assert signal_stats(rewards) == {"tasks": 1, "reward_mean": 0.0, "no_signal": 1.0}


def test_powody_odrzucenia() -> None:
    records = [_task(i) for i in ("ok", "ok", "test", "flat", "new")] + [
        _task("bad", eligible=False)
    ]
    rewards = {"ok": [0.0, 1.0], "test": [0.0, 1.0], "flat": [0.3, 0.3], "bad": [0.0, 1.0]}
    tasks, reasons = select_tasks(records, rewards, {"test"}, seed=0)
    assert [t["instance_id"] for t in tasks] == ["ok"]
    assert reasons == {
        "duplicate": 1,
        "held_out": 1,
        "no_signal": 1,
        "no_rollouts": 1,
        "ineligible": 1,
    }


def test_brak_zadan_to_blad() -> None:
    with pytest.raises(TrainingDataError, match="nie zostało żadne"):
        select_tasks([_task("t")], {"t": [0.0, 0.0]}, set(), seed=0)
    with pytest.raises(TrainingDataError, match="k >= 1"):
        signal_stats({})


def test_przeplatanie_daje_kazdy_projekt_w_rundzie_i_jest_powtarzalne() -> None:
    records = [_task(f"{r}{i}", f"o/{r}") for r in "abc" for i in range(3)] + [_task("a9", "o/a")]
    order = interleave(records, seed=1)
    assert order == interleave(records[::-1], seed=1)
    assert {t["repo"] for t in order[:3]} == {"o/a", "o/b", "o/c"}
    assert sorted(t["instance_id"] for t in order) == sorted(t["instance_id"] for t in records)


@pytest.mark.parametrize("leak", [False, True])
def test_main_zapisuje_zadania_i_odmawia_przy_przecieku(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, leak: bool
) -> None:
    verified = VerifiedIndex(frozenset(), frozenset({"o/a"} if leak else {"x/y"}))
    monkeypatch.setattr(rl_tasks, "load_verified_index", lambda _: verified)
    files = {
        "gold": [_task("t1"), _task("t2")],
        "rollouts": _rollouts("t1", [False, False, True]) + _rollouts("t2", [False, False, True]),
        "exclude": [_task("t2")],
    }
    argv: list[str] = []
    for name, rows in files.items():
        path = tmp_path / f"{name}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), "utf-8")
        argv += [f"--{name}", str(path)]
    out = tmp_path / "rl.jsonl"
    argv += ["--out", str(out)]
    if leak:
        with pytest.raises(OverlapError):
            main(argv)
        assert not out.exists()
        return
    assert main(argv) == 0
    assert [json.loads(line)["instance_id"] for line in out.read_text().splitlines()] == ["t1"]
    meta = json.loads(out.with_suffix(".meta.json").read_text())
    assert meta["rejected"] == {"held_out": 1}
