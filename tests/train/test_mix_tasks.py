"""Łączenie zbiorów zadań GRPO."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from anna_grep.train import mix_tasks
from anna_grep.train.common import ROOT, TrainingDataError
from anna_grep.train.mix_tasks import main, mix
from anna_grep.train.tasks import VerifiedIndex


def _records(prefix: str, n: int) -> list[dict[str, Any]]:
    return [
        {"instance_id": f"{prefix}{i}", "repo": f"{prefix}/{i}", "dataset": prefix}
        for i in range(n)
    ]


def test_kolejnosc_jest_losowa_i_stala() -> None:
    records = [*_records("a", 50), *_records("b", 50)]
    mixed = mix(records, set(), set(), seed=0)
    assert mixed == mix(records[::-1], set(), set(), seed=0)
    assert sorted(r["instance_id"] for r in mixed) == sorted(r["instance_id"] for r in records)
    assert 5 < sum(r["dataset"] == "a" for r in mixed[:30]) < 25


@pytest.mark.parametrize(
    ("records", "excluded", "val_repos", "message"),
    [
        (_records("a", 1) * 2, set(), set(), "powtórzone"),
        (_records("a", 2), {"a1"}, set(), "odłożone"),
        (_records("a", 2), set(), {"A/1"}, "wspólne z walidacją"),
    ],
)
def test_odmawia_przeciekow(
    records: list[dict[str, Any]], excluded: set[str], val_repos: set[str], message: str
) -> None:
    with pytest.raises(TrainingDataError, match=message):
        mix(records, excluded, val_repos, seed=0)


def test_main_zapisuje_plik_i_sume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        mix_tasks, "load_verified_index", lambda _: VerifiedIndex(frozenset(), frozenset({"x/y"}))
    )
    paths = {}
    for name in ("a", "b", "held", "val"):
        paths[name] = tmp_path / f"{name}.jsonl"
        paths[name].write_text("".join(json.dumps(r) + "\n" for r in _records(name, 2)), "utf-8")
    out = tmp_path / "mixed.jsonl"
    inputs = ["--tasks", str(paths["a"]), str(paths["b"]), "--exclude", str(paths["held"])]
    assert main([*inputs, "--val", str(paths["val"]), "--out", str(out)]) == 0
    meta = json.loads(out.with_suffix(".meta.json").read_text("utf-8"))
    assert meta["datasets"] == {"a": 2, "b": 2}
    assert meta["sha256"] == hashlib.sha256(out.read_bytes()).hexdigest()


@pytest.mark.parametrize(
    ("name", "file"),
    [("TASKS_SHA256", "rl_mixed.jsonl"), ("VAL_SHA256", "rebench_val.jsonl")],
)
def test_notatnik_ma_sumy_obecnych_plikow(name: str, file: str) -> None:
    notebook = json.loads((ROOT / "notebooks" / "grpo_colab.ipynb").read_text("utf-8"))
    source = "".join(line for cell in notebook["cells"] for line in cell["source"])
    digest = hashlib.sha256((ROOT / "eval" / "tasks" / file).read_bytes()).hexdigest()
    assert f'{name} = "{digest}"' in source


def test_wspolny_plik_powstal_z_obecnych_zbiorow() -> None:
    tasks = ROOT / "eval" / "tasks"
    sources = json.loads((tasks / "rl_mixed.meta.json").read_text("utf-8"))["sources"]
    for file in ("rl_train.jsonl", "rebench_train.jsonl", "rebench_val.jsonl"):
        assert sources[file] == hashlib.sha256((tasks / file).read_bytes()).hexdigest()
