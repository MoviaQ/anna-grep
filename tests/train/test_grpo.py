"""Trening GRPO bez PyTorcha: przygotowanie zadań, `rollout_func` i odmowy `main`."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from anna_grep.harness.checkout import AccessRefusedError, CheckoutError
from anna_grep.harness.dataset import PINS
from anna_grep.harness.scoring import gold_task_from_record
from anna_grep.tools import RepoTools
from anna_grep.train import grpo
from anna_grep.train.common import TrainingDataError, TrainingTask
from anna_grep.train.grpo import (
    ReadyTask,
    Rollouts,
    Validation,
    main,
    prepare_tasks,
    rollout_reward,
    trainer_generate,
)
from anna_grep.train.rollout import RewardWeights, Sampled
from anna_grep.train.run_state import read_rows, seal_checkpoint, write_rows
from anna_grep.train.tasks import VerifiedIndex
from anna_grep.train.trl_step import make_synthetic_task

FINISH = (
    '<function name="finish"><param name="locations">'
    '[{"path": "src/app.py", "start_line": 3, "end_line": 6}]</param></function><|im_end|>'
)


class CharTokenizer:
    """Token to znak; szablon łączy role i treść, a wywołania podaje jako JSON."""

    def apply_chat_template(
        self, messages: list[dict[str, Any]], *, add_generation_prompt: bool, **_: Any
    ) -> str:
        text = "".join(
            f"<|im_start|>{m['role']}\n{m['content']}{json.dumps(m.get('tool_calls', ''))}"
            "<|im_end|>\n"
            for m in messages
        )
        return text + ("<|im_start|>assistant\n" if add_generation_prompt else "")

    def __call__(self, text: str, **_: Any) -> dict[str, list[int]]:
        return {"input_ids": [ord(c) for c in text]}

    def decode(self, ids: list[int], **_: Any) -> str:
        return "".join(map(chr, ids))


def _tasks(tmp_path: Path, n: int = 1) -> list[TrainingTask]:
    record, _ = make_synthetic_task(tmp_path / "tree")
    return [
        TrainingTask(gold_task_from_record({**record, "instance_id": f"t{i}"}), "a" * 40)
        for i in range(n)
    ]


def test_nieudane_drzewo_zastepuje_nastepne_zadanie(tmp_path: Path) -> None:
    tasks = _tasks(tmp_path, 4)

    def fake(work: Path, _repo: str, _commit: str) -> Path:
        if work.name == "t0":
            raise CheckoutError("brak sieci")
        return work

    statements = {t.instance_id: "opis" for t in tasks}
    ready, failed = prepare_tasks(tasks, statements, tmp_path / "w", 2, checkout_fn=fake)
    assert [r.task.instance_id for r in ready] == ["t1", "t2"]
    assert failed == {"t0": "brak sieci"}
    with pytest.raises(TrainingDataError, match="gotowych zadań 3, potrzeba 4"):
        prepare_tasks(tasks, statements, tmp_path / "w", 4, checkout_fn=fake)


def test_odmowa_githuba_jest_ponawiana_i_nie_zmienia_kolejnosci(tmp_path: Path) -> None:
    tasks = _tasks(tmp_path, 60)
    waits: list[float] = []
    attempts: list[str] = []

    def throttled(work: Path, _repo: str, _commit: str) -> Path:
        attempts.append(work.name)
        if not waits and int(work.name[1:]) >= 5:
            raise AccessRefusedError("odmowa")
        return work

    statements = {t.instance_id: "opis" for t in tasks}
    ready, failed = prepare_tasks(
        tasks, statements, tmp_path / "w", 60, checkout_fn=throttled, sleep=waits.append
    )
    assert [r.task.instance_id for r in ready] == [f"t{i}" for i in range(60)]
    assert failed == {}
    assert waits == [60]
    assert len(attempts) < 100


def test_trwala_odmowa_konczy_sie_pominieciem_zadania(tmp_path: Path) -> None:
    tasks = _tasks(tmp_path, 3)
    waits: list[float] = []

    def private(work: Path, _repo: str, _commit: str) -> Path:
        if work.name == "t0":
            raise AccessRefusedError("odmowa")
        return work

    statements = {t.instance_id: "opis" for t in tasks}
    ready, failed = prepare_tasks(
        tasks, statements, tmp_path / "w", 2, checkout_fn=private, sleep=waits.append
    )
    assert [r.task.instance_id for r in ready] == ["t1", "t2"]
    assert failed == {"t0": "odmowa"}
    assert waits == [60, 120, 300, 600]


def test_brak_zgloszenia_to_blad(tmp_path: Path) -> None:
    with pytest.raises(TrainingDataError, match="brak treści"):
        prepare_tasks(_tasks(tmp_path), {}, tmp_path, 1, checkout_fn=lambda *_: tmp_path)


def _rollouts(tmp_path: Path, replies: list[str], logprobs: bool = True) -> Rollouts:
    def generate(prompts: list[list[int]]) -> list[Sampled]:
        out = [[ord(c) for c in replies.pop(0)] for _ in prompts]
        return [Sampled(ids, [-1.0] * len(ids) if logprobs else None) for ids in out]

    return Rollouts(
        [ReadyTask(_tasks(tmp_path)[0], "opis", tmp_path / "tree")],
        CharTokenizer(),
        tmp_path / "rollouts.jsonl",
        weights=RewardWeights(),
        grep_rank=False,
        grep_scope=False,
        generate=lambda _trainer: generate,
    )


TRAINER = SimpleNamespace(state=SimpleNamespace(global_step=3))


def test_rollout_func_zwraca_pola_trl_i_zapisuje_dziennik(tmp_path: Path) -> None:
    out = _rollouts(tmp_path, [FINISH, FINISH.replace("src/app.py", "README.md")])(
        ["t0", "t0"], TRAINER
    )
    assert out["rollout_reward"] == [1.0, 0.0]
    assert rollout_reward(prompts=[], completions=[], rollout_reward=[1.0]) == [1.0]
    for ids, mask, logprobs in zip(
        out["completion_ids"], out["env_mask"], out["logprobs"], strict=True
    ):
        assert len(ids) == len(mask) == len(logprobs)
        assert set(mask) == {1}
    rows = [json.loads(x) for x in (tmp_path / "rollouts.jsonl").read_text().splitlines()]
    assert [r["reward"] for r in rows] == [1.0, 0.0]
    assert {r["step"] for r in rows} == {3}
    assert {(r["rejected_answers"], r["blocked_answer"]) for r in rows} == {(0, False)}


@pytest.mark.parametrize("flag", ["grep_rank", "grep_scope"])
def test_wariant_narzedzi_dociera_do_przebiegu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flag: str
) -> None:
    seen = []

    def spy(*args: Any, **kwargs: Any) -> RepoTools:
        seen.append(kwargs)
        return RepoTools(*args, **kwargs)

    monkeypatch.setattr(grpo, "RepoTools", spy)
    rollouts = _rollouts(tmp_path, [FINISH])
    setattr(rollouts, flag, True)
    rollouts(["t0"], TRAINER)
    assert seen == [{"grep_rank": False, "grep_scope": False, flag: True}]


def test_silnik_bez_logprobow(tmp_path: Path) -> None:
    assert _rollouts(tmp_path, [FINISH], logprobs=False)(["t0"], TRAINER)["logprobs"] is None


def test_silnik_trl_zachowuje_tokeny_i_logproby() -> None:
    with_lp = SimpleNamespace(_generate_single_turn=lambda p, *_: ([[1, 2]], [[-0.1, None]], None))
    assert trainer_generate(with_lp)([[0]]) == [Sampled([1, 2], [-0.1, None])]
    without = SimpleNamespace(_generate_single_turn=lambda p, *_: ([[1, 2]], None, None))
    assert trainer_generate(without)([[0]]) == [Sampled([1, 2])]


@pytest.fixture
def argv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    record, _ = make_synthetic_task(tmp_path / "tree")
    tasks = tmp_path / "tasks.jsonl"
    label = PINS["swegym"].label
    rows = [
        {**record, "instance_id": f"t{i}", "base_commit": "a" * 40, "dataset": label}
        for i in range(2)
    ]
    write_rows(tasks, rows)
    monkeypatch.setattr(
        grpo, "load_verified_index", lambda _: VerifiedIndex(frozenset(), frozenset({"x/y"}))
    )
    monkeypatch.setattr(grpo, "problem_statements", lambda _: {"t0": "opis", "t1": "opis"})
    monkeypatch.setattr(
        grpo, "prepare_tasks", lambda tasks, st, work, n: prepare_tasks(
            tasks, st, work, n, checkout_fn=lambda *_: tmp_path / "tree"
        )
    )  # fmt: skip
    digest = hashlib.sha256(tasks.read_bytes()).hexdigest()
    steps = ["--max-steps", "2", "--prompts-per-step", "1"]
    return ["--tasks", str(tasks), "--tasks-sha256", digest, "--out", str(tmp_path / "out"), *steps]


def test_prepare_only_zapisuje_meta_bez_gpu(argv: list[str], tmp_path: Path) -> None:
    assert main([*argv, "--prepare-only"]) == 0
    meta = json.loads((tmp_path / "out" / "grpo.meta.json").read_text())
    assert meta["tasks_used"] == 2
    assert meta["settings"]["reward_weights"] == {"file": 0.5, "line": 0.5}


@pytest.mark.parametrize("journal", ["rollouts.jsonl", "validation.jsonl"])
def test_main_odmawia_innych_danych_i_nadpisania(
    argv: list[str], tmp_path: Path, journal: str
) -> None:
    bad = [*argv]
    bad[3] = "0" * 64
    with pytest.raises(TrainingDataError, match="oczekiwana"):
        main(bad)
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / journal).touch()
    with pytest.raises(TrainingDataError, match="użyj innego --out"):
        main(argv)


def test_main_odmawia_bez_ripgrepa(argv: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(grpo.shutil, "which", lambda _: None)
    with pytest.raises(SystemExit, match="ripgrep"):
        main(argv)


def test_tresc_zgloszenia_pochodzi_ze_zbioru_zadania(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = {"swegym": {"t0": "gym", "t1": "gym"}, "rebench": {"t0": "rebench", "t1": "rebench"}}
    monkeypatch.setattr(grpo, "problem_statements", lambda key: data[key])
    first, second = _tasks(tmp_path, 2)
    tasks = [
        replace(first, dataset=PINS["swegym"].label),
        replace(second, dataset=PINS["rebench"].label),
    ]
    assert grpo.load_statements(tasks) == {"t0": "gym", "t1": "rebench"}
    with pytest.raises(TrainingDataError, match="nieznany zbiór"):
        grpo.load_statements([replace(first, dataset="inny@1")])


def _resume_dir(argv: list[str], tmp_path: Path, step: int) -> Path:
    main([*argv, "--prepare-only"])
    out = tmp_path / "out"
    checkpoint = out / "checkpoints" / f"checkpoint-{step}"
    checkpoint.mkdir(parents=True)
    (checkpoint / "adapter_model.safetensors").write_bytes(b"wagi")
    seal_checkpoint(checkpoint)
    rows = [{"step": s, "instance_id": f"t{s}"} for s in range(step + 1)]
    write_rows(out / "rollouts.jsonl", rows)
    return out


def test_wznowienie_przycina_dziennik_i_uruchamia_od_punktu(
    argv: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = _resume_dir(argv, tmp_path, 1)
    seen = []

    def train(*args: Any) -> dict[str, Any]:
        seen.append(args[-1])
        return {"to_step": 2}

    monkeypatch.setattr(grpo, "_train", train)
    assert main([*argv, "--resume"]) == 0
    assert seen == [out / "checkpoints" / "checkpoint-1"]
    assert [r["step"] for r in read_rows(out / "rollouts.jsonl", 99)] == [0]
    meta = json.loads((out / "grpo.meta.json").read_text())
    assert [(r["from_step"], r["to_step"]) for r in meta["runs"]] == [(1, 2)]


def test_wznowienie_moze_zmienic_korekte_i_zapisuje_ja_w_przebiegu(
    argv: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = _resume_dir(argv, tmp_path, 1)
    monkeypatch.setattr(grpo, "_train", lambda *args: {"to_step": 2})
    assert main([*argv, "--resume", "--is-mode", "sequence_mask"]) == 0
    meta = json.loads((out / "grpo.meta.json").read_text())
    assert [r["is_mode"] for r in meta["runs"]] == ["sequence_mask"]
    assert "is_mode" not in meta["settings"]


def test_wznowienie_odmawia_innych_ustawien_i_konca(argv: list[str], tmp_path: Path) -> None:
    _resume_dir(argv, tmp_path, 1)
    with pytest.raises(TrainingDataError, match="innymi ustawieniami: lr"):
        main([*argv, "--resume", "--lr", "0.1"])
    with pytest.raises(TrainingDataError, match="już na końcu"):
        main([*argv, "--resume", "--max-steps", "1"])


def test_przerwanie_przed_pierwszym_punktem_zaczyna_od_zera(
    argv: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "out"
    (out / "checkpoints" / "checkpoint-1").mkdir(parents=True)
    for name in ("rollouts.jsonl", "validation.jsonl"):
        write_rows(out / name, [{"step": 0, "instance_id": "t0"}])
    monkeypatch.setattr(grpo, "_train", lambda *args: {"checkpoint": args[-1]})
    assert main([*argv, "--resume"]) == 0
    meta = json.loads((out / "grpo.meta.json").read_text())
    assert [(r["from_step"], r["checkpoint"]) for r in meta["runs"]] == [(0, None)]
    assert read_rows(out / "rollouts.jsonl", 99) == read_rows(out / "validation.jsonl", 99) == []


def test_main_odmawia_za_malo_zadan(argv: list[str]) -> None:
    with pytest.raises(TrainingDataError, match="potrzeba 3 różnych zadań, jest 2"):
        main([*argv, "--max-steps", "3"])


def test_urwany_pomiar_jest_powtarzany_w_calosci(tmp_path: Path) -> None:
    replies = [FINISH] * 2
    rollouts = _rollouts(tmp_path, replies)
    write_rows(rollouts.journal, [{"step": 0, "instance_id": "t0", "reward": 0.0}])
    trainer = SimpleNamespace(state=SimpleNamespace(global_step=0))
    Validation(rollouts, samples=2).measure(trainer)
    assert [r["reward"] for r in read_rows(rollouts.journal, 0)] == [1.0, 1.0]
    assert replies == []


def test_walidacja_mierzy_raz_i_zglasza_spadek_po_dwoch_pomiarach(tmp_path: Path) -> None:
    wrong = FINISH.replace("src/app.py", "README.md")
    replies = [FINISH, FINISH, wrong, wrong, wrong, wrong]
    validation = Validation(_rollouts(tmp_path, replies), samples=2)

    def measure(step: int) -> list[str]:
        return validation.measure(SimpleNamespace(state=SimpleNamespace(global_step=step)))

    assert measure(0) == []
    assert measure(10) == []
    assert measure(20) == ["file_f1", "line_f1"]
    assert measure(20) == ["file_f1", "line_f1"]
    assert replies == []
