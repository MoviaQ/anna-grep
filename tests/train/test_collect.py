"""Zbieranie przebiegów (rejection sampling) bez sieci i bez serwera llama.

Polityki są podstawiane: `OraclePolicy` (odpowiedź idealna) oraz własne fałszywe
(taka, która nigdy nie woła `finish`, i taka z błędnym JSON). `checkout` jest
podmieniony na zwrot gotowego katalogu, więc testy nie potrzebują gita ani sieci.
"""

import json
from pathlib import Path
from typing import Any

import pytest

from anna_grep.agent.loop import D020, AssistantTurn, ToolCall
from anna_grep.agent.oracle import OraclePolicy
from anna_grep.harness.scoring import gold_task_from_record
from anna_grep.train import collect as collect_module
from anna_grep.train.collect import (
    MAX_REJECTED_IN_A_ROW,
    TrainingDataError,
    TrainingTask,
    check_no_leak,
    collect,
    common_meta,
    load_training_tasks,
    main,
    sampling_error,
    write_or_check_meta,
)
from anna_grep.train.tasks import OverlapError, VerifiedIndex

MODEL = "test-model"
VERIFIED = VerifiedIndex(
    instance_ids=frozenset({"astropy__astropy-12907"}), repos=frozenset({"astropy/astropy"})
)

REPO_FILES = {
    "pkg/mod.py": "def foo():\n    return 1\n\n\ndef bar():\n    return 2\n",
    "pkg/other.py": "def baz():\n    return 3\n\n\ndef qux():\n    return 4\n",
}


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    for name, text in REPO_FILES.items():
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text(text, encoding="utf-8")
    return repo


def _gold_record(
    instance_id: str, path: str, start: int, end: int, line: int, *, line_scored: bool = True
) -> dict[str, Any]:
    return {
        "instance_id": instance_id,
        "repo": "owner/project",
        "base_commit": "a" * 40,
        "split": "train",
        "eligible": True,
        "ineligible_reason": None,
        "files": [
            {
                "path": path,
                "status": "modified",
                "line_scored": line_scored,
                "n_lines": 6,
                "changed_lines": [line] if line_scored else [],
                "insertions": [],
                "unit_kinds": {"function": 1},
                "regions": [{"start": start, "end": end, "kind": "function", "name": "f"}],
            }
        ],
    }


def _tasks() -> list[TrainingTask]:
    return [
        TrainingTask(
            gold_task_from_record(_gold_record("train__a-1", "pkg/mod.py", 5, 6, 5)),
            "a" * 40,
        ),
        TrainingTask(
            gold_task_from_record(_gold_record("train__b-2", "pkg/other.py", 1, 2, 1)),
            "a" * 40,
        ),
    ]


def _statements(tasks: list[TrainingTask]) -> dict[str, str]:
    return {task.instance_id: f"Zgłoszenie do {task.instance_id}" for task in tasks}


def _write_gold(path: Path, records: list[dict[str, Any]]) -> Path:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), "utf-8")
    return path


def _read_lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]


def _oracle_factory(tasks: list[TrainingTask], calls: list[tuple[int, float]], repo: Path):
    """Polityka dla zadania, które `checkout` właśnie przygotował (kolejność pętli collect)."""
    current = {"index": -1}

    def checkout_fn(work_dir: Path, name: str, commit: str) -> Path:
        current["index"] += 1
        return repo

    def policy_for(seed: int, temperature: float):
        calls.append((seed, temperature))
        inner = OraclePolicy(tasks[current["index"]].gold, D020.max_calls_per_turn)

        def policy(messages, tools, tool_choice) -> AssistantTurn:
            return inner(messages, tools, tool_choice)

        return policy

    return policy_for, checkout_fn


def _run_collect(
    tasks: list[TrainingTask],
    repo: Path,
    out: Path,
    samples: int,
    temperature: float = 0.8,
    seed_base: int = 7,
) -> tuple[list[tuple[int, float]], dict[str, int]]:
    calls: list[tuple[int, float]] = []
    policy_for, checkout_fn = _oracle_factory(tasks, calls, repo)
    result = collect(
        tasks,
        _statements(tasks),
        policy_for,
        out.parent,
        out,
        samples,
        temperature,
        seed_base,
        model=MODEL,
        checkout_fn=checkout_fn,
    )
    return calls, result


def test_zbieranie_zapisuje_pelny_rekord(tmp_path: Path) -> None:
    tasks = _tasks()
    out = tmp_path / "samples.jsonl"
    calls, result = _run_collect(tasks, _repo(tmp_path), out, samples=2)
    assert result == {"new": 4, "skipped": 0, "rejected": 0}
    assert calls == [(7, 0.0), (8, 0.8), (7, 0.0), (8, 0.8)]
    records = _read_lines(out)
    assert [(r["instance_id"], r["sample"]) for r in records] == [
        ("train__a-1", 0),
        ("train__a-1", 1),
        ("train__b-2", 0),
        ("train__b-2", 1),
    ]
    first = records[0]
    assert first["status"] == "ok" and first["reason"] is None
    assert first["tool_turns"] == 1 and first["budget_violations"] == 0
    assert first["file_f1"] == pytest.approx(1.0) and first["line_f1"] == pytest.approx(1.0)
    assert first["answer_lines_seen"] == first["answer_lines_total"] > 0
    assert first["locations"] == [["pkg/mod.py", 5, 6]]
    assert first["rejected"] == []
    assert first["messages"][0]["role"] == "system"
    assert first["messages"][1]["content"].startswith("Budget: at most 4 turns")
    assert "<issue>\nZgłoszenie do train__a-1\n</issue>" in first["messages"][1]["content"]
    # próba 0 jest deterministyczna, kolejne mają temperaturę z CLI; seed rośnie z numerem
    assert [(r["seed"], r["temperature"]) for r in records] == [
        (7, 0.0),
        (8, 0.8),
        (7, 0.0),
        (8, 0.8),
    ]


def test_wznowienie_pomija_zapisane_pary(tmp_path: Path) -> None:
    tasks = _tasks()
    repo = _repo(tmp_path)
    out = tmp_path / "samples.jsonl"
    _run_collect(tasks, repo, out, samples=2)
    before = out.read_text("utf-8")
    result = collect(
        tasks,
        _statements(tasks),
        lambda seed, temperature: pytest.fail("model nie powinien być wołany"),
        tmp_path,
        out,
        samples=2,
        temperature=0.8,
        seed_base=7,
        model=MODEL,
        checkout_fn=lambda work_dir, name, commit: repo,
    )
    assert result == {"new": 0, "skipped": 4, "rejected": 0}
    assert out.read_text("utf-8") == before


def test_dopisuje_tylko_brakujaca_probe(tmp_path: Path) -> None:
    tasks = _tasks()
    repo = _repo(tmp_path)
    out = tmp_path / "samples.jsonl"
    _run_collect(tasks, repo, out, samples=1)
    assert len(_read_lines(out)) == 2
    calls, result = _run_collect(tasks, repo, out, samples=2)
    assert result == {"new": 2, "skipped": 2, "rejected": 0}
    assert calls == [(8, 0.8), (8, 0.8)]
    records = _read_lines(out)
    assert len(records) == 4
    assert [(r["instance_id"], r["sample"]) for r in records] == [
        ("train__a-1", 0),
        ("train__b-2", 0),
        ("train__a-1", 1),
        ("train__b-2", 1),
    ]


def test_polityka_bez_finish_konczy_sie_awaria(tmp_path: Path) -> None:
    tasks = _tasks()
    out = tmp_path / "samples.jsonl"

    def no_finish(messages, tools, tool_choice) -> AssistantTurn:
        return AssistantTurn(
            content=None,
            tool_calls=[ToolCall("grep-0", "grep", '{"pattern": "def"}')],
        )

    collect(
        tasks[:1],
        _statements(tasks),
        lambda seed, temperature: no_finish,
        tmp_path,
        out,
        samples=1,
        temperature=0.0,
        seed_base=0,
        model=MODEL,
        checkout_fn=lambda work_dir, name, commit: _repo(tmp_path),
    )
    record = _read_lines(out)[0]
    assert record["status"] == "failed"
    assert "brak finish" in (record["reason"] or "")
    assert record["tool_turns"] == D020.max_tool_turns
    assert record["budget_violations"] == 1
    assert record["file_f1"] == 0.0 and record["line_f1"] == pytest.approx(0.0)


def test_polityka_z_blednym_json_daje_awarie(tmp_path: Path) -> None:
    tasks = _tasks()
    out = tmp_path / "samples.jsonl"

    def broken(messages, tools, tool_choice) -> AssistantTurn:
        return AssistantTurn(content=None, tool_calls=[ToolCall("f", "finish", "{nie json")])

    collect(
        tasks[:1],
        _statements(tasks),
        lambda seed, temperature: broken,
        tmp_path,
        out,
        samples=1,
        temperature=0.0,
        seed_base=0,
        model=MODEL,
        checkout_fn=lambda work_dir, name, commit: _repo(tmp_path),
    )
    record = _read_lines(out)[0]
    assert record["status"] == "failed" and "finish" in (record["reason"] or "")
    assert record["locations"] == []


def test_zadanie_bez_jednostek_linii_ma_line_f1_none(tmp_path: Path) -> None:
    record = _gold_record("train__c-3", "pkg/mod.py", 1, 2, 1, line_scored=False)
    task = TrainingTask(gold_task_from_record(record), "a" * 40)
    out = tmp_path / "samples.jsonl"
    collect(
        [task],
        {task.instance_id: "zgłoszenie"},
        lambda seed, temperature: OraclePolicy(task.gold, D020.max_calls_per_turn),
        tmp_path,
        out,
        samples=1,
        temperature=0.0,
        seed_base=0,
        model=MODEL,
        checkout_fn=lambda work_dir, name, commit: _repo(tmp_path),
    )
    assert _read_lines(out)[0]["line_f1"] is None


def test_brak_zgloszenia_w_zbiorze_to_blad_danych(tmp_path: Path) -> None:
    tasks = _tasks()
    with pytest.raises(TrainingDataError, match="brak treści zgłoszenia"):
        collect(
            tasks,
            {},
            lambda seed, temperature: pytest.fail("brak zgłoszenia ma wyprzedzić model"),
            tmp_path,
            tmp_path / "o.jsonl",
            1,
            0.0,
            0,
            model=MODEL,
            checkout_fn=lambda work_dir, name, commit: _repo(tmp_path),
        )


def test_temperatura_zero_przy_wielu_probach_jest_odrzucana(tmp_path: Path) -> None:
    def never(seed: int, temperature: float) -> Any:
        raise AssertionError("walidacja musi wyprzedzić budowę polityki")

    with pytest.raises(ValueError, match="temperatura > 0"):
        collect(
            _tasks(),
            _statements(_tasks()),
            never,
            tmp_path,
            tmp_path / "o.jsonl",
            2,
            0.0,
            0,
            model=MODEL,
        )


# --- blokada przecieku -------------------------------------------------------------------


def test_przeciek_z_verified_konczy_sie_wyjatkiem() -> None:
    record = _gold_record("astropy__astropy-12907", "pkg/mod.py", 1, 2, 1)
    task = TrainingTask(gold_task_from_record(record), "a" * 40)
    with pytest.raises(OverlapError, match="Verified"):
        check_no_leak([task], VERIFIED)


def test_repozytorium_z_verified_to_tez_przeciek() -> None:
    """D-005: trening z innych repozytoriów niż ewaluacja, nie tylko z innych zadań."""
    record = {**_gold_record("astropy__astropy-99999", "pkg/mod.py", 1, 2, 1)}
    record["repo"] = "astropy/astropy"
    task = TrainingTask(gold_task_from_record(record), "a" * 40)
    with pytest.raises(OverlapError, match="repo"):
        check_no_leak([task], VERIFIED)


def test_przeciek_nie_rusza_modelu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    gold = _write_gold(
        tmp_path / "gold.jsonl",
        [_gold_record("astropy__astropy-12907", "pkg/mod.py", 1, 2, 1)],
    )

    def never_fetch(*args: Any, **kwargs: Any) -> Path:
        raise AssertionError("model nie powinien być pobierany przed sprawdzeniem przecieku")

    monkeypatch.setattr(collect_module, "fetch_model", never_fetch)
    monkeypatch.setattr(collect_module, "load_verified_index", lambda cache_dir: VERIFIED)
    out = tmp_path / "samples.jsonl"
    with pytest.raises(OverlapError):
        main(["--model", "minicpm5-1b-q4_k_m", "--gold", str(gold), "--out", str(out)])
    assert not out.exists()


# --- wznawianie i pochodzenie próbek ------------------------------------------------------


def test_rekord_ma_model(tmp_path: Path) -> None:
    out = tmp_path / "samples.jsonl"
    _run_collect(_tasks(), _repo(tmp_path), out, samples=1)
    assert {r["model"] for r in _read_lines(out)} == {MODEL}


def test_wznowienie_innym_modelem_to_blad(tmp_path: Path) -> None:
    tasks, repo, out = _tasks(), _repo(tmp_path), tmp_path / "samples.jsonl"
    _run_collect(tasks, repo, out, samples=1)
    with pytest.raises(TrainingDataError, match="model"):
        collect(
            tasks,
            _statements(tasks),
            lambda seed, temperature: None,  # type: ignore[arg-type,return-value]
            tmp_path,
            out,
            2,
            0.8,
            7,
            model="inny-model",
            checkout_fn=lambda work_dir, name, commit: repo,
        )


def test_wznowienie_po_ucietej_ostatniej_linii(tmp_path: Path) -> None:
    """Przerwany zapis zostawia uciętą linię; wznowienie ją odcina i liczy tę parę od nowa."""
    tasks, repo, out = _tasks(), _repo(tmp_path), tmp_path / "samples.jsonl"
    _run_collect(tasks, repo, out, samples=1)
    lines = out.read_text("utf-8").splitlines(keepends=True)
    out.write_text(lines[0] + lines[1][: len(lines[1]) // 2], "utf-8")
    _calls, result = _run_collect(tasks, repo, out, samples=1)
    assert result == {"new": 1, "skipped": 1, "rejected": 0}
    assert [(r["instance_id"], r["sample"]) for r in _read_lines(out)] == [
        ("train__a-1", 0),
        ("train__b-2", 0),
    ]


def test_zly_json_w_srodku_pliku_to_blad_i_plik_zostaje(tmp_path: Path) -> None:
    tasks, repo, out = _tasks(), _repo(tmp_path), tmp_path / "samples.jsonl"
    _run_collect(tasks, repo, out, samples=1)
    lines = out.read_text("utf-8").splitlines(keepends=True)
    broken = "{zepsute\n" + lines[0] + lines[1][:10]
    out.write_text(broken, "utf-8")
    with pytest.raises(TrainingDataError, match=":1: zły JSON"):
        _run_collect(tasks, repo, out, samples=1)
    assert out.read_text("utf-8") == broken  # nic nie ucięte, skoro plik jest odrzucony


def test_plik_bez_pola_model_ma_jasny_komunikat(tmp_path: Path) -> None:
    out = tmp_path / "samples.jsonl"
    out.write_text(json.dumps({"instance_id": "train__a-1", "sample": 0}) + "\n", "utf-8")
    with pytest.raises(TrainingDataError, match="bez pola `model`"):
        _run_collect(_tasks(), _repo(tmp_path), out, samples=1)


def _meta(**overrides: Any) -> dict[str, Any]:
    meta = {"model": {"key": "m"}, "gold": "g.jsonl", "temperature": 0.8, "seed_base": 0}
    return {**meta, "samples": 1, "anna_grep_commit": "abc", **overrides}


def test_meta_powstaje_przy_pierwszym_przebiegu(tmp_path: Path) -> None:
    path = tmp_path / "s.jsonl.meta.json"
    write_or_check_meta(path, _meta())
    assert json.loads(path.read_text("utf-8"))["gold"] == "g.jsonl"


def test_meta_wznowienie_z_wieksza_liczba_prob_i_nowym_commitem_jest_dozwolone(
    tmp_path: Path,
) -> None:
    path = tmp_path / "s.jsonl.meta.json"
    write_or_check_meta(path, _meta())
    write_or_check_meta(path, _meta(samples=4, anna_grep_commit="def"))
    assert json.loads(path.read_text("utf-8"))["samples"] == 1  # pierwszy zapis zostaje


def test_meta_wznowienie_z_krotka_w_ustawieniach_jest_dozwolone(tmp_path: Path) -> None:
    # `asdict(D033_SERVER)` ma krotkę `extra_args`; JSON zapisuje ją jako listę.
    path = tmp_path / "s.jsonl.meta.json"
    server = {"context": 32768, "threads": 12, "extra_args": ()}
    write_or_check_meta(path, _meta(server=server))
    write_or_check_meta(path, _meta(server=server))


@pytest.mark.parametrize(
    "change", [{"model": {"key": "inny"}}, {"temperature": 0.5}, {"seed_base": 3}, {"gold": "x"}]
)
def test_meta_wznowienie_z_innymi_ustawieniami_to_blad(
    tmp_path: Path, change: dict[str, Any]
) -> None:
    path = tmp_path / "s.jsonl.meta.json"
    write_or_check_meta(path, _meta())
    before = path.read_text("utf-8")
    with pytest.raises(TrainingDataError, match=next(iter(change))):
        write_or_check_meta(path, _meta(**change))
    assert path.read_text("utf-8") == before


def _common(samples: int, temperature: float) -> dict[str, Any]:
    return common_meta(Path("g.jsonl"), "swegym", samples, temperature, 0)


def test_meta_records_temperature_of_sample_zero() -> None:
    meta = _common(4, 0.8)
    assert (meta["temperature"], meta["temperature_sample0"]) == (0.8, 0.0)


def test_meta_keeps_temperature_from_the_first_run(tmp_path: Path) -> None:
    path = tmp_path / "s.jsonl.meta.json"
    write_or_check_meta(path, _common(1, 0.8))
    write_or_check_meta(path, _common(3, 0.8))
    with pytest.raises(TrainingDataError, match="temperature"):
        write_or_check_meta(path, _common(5, 0.5))


@pytest.mark.parametrize(
    ("samples", "temperature"), [(0, 0.8), (2, 0.0), (2, float("nan")), (1, float("inf"))]
)
def test_sampling_error(samples: int, temperature: float) -> None:
    assert sampling_error(samples, temperature)


# --- dane treningowe ----------------------------------------------------------------------


def test_brak_base_commit_to_blad_danych(tmp_path: Path) -> None:
    record = _gold_record("train__a-1", "pkg/mod.py", 1, 2, 1)
    del record["base_commit"]
    gold = _write_gold(tmp_path / "gold.jsonl", [record])
    with pytest.raises(TrainingDataError, match="base_commit"):
        load_training_tasks(gold)


def test_niekwalifikowane_rekordy_sa_pomijane(tmp_path: Path) -> None:
    eligible = _gold_record("train__a-1", "pkg/mod.py", 1, 2, 1)
    skipped = {**_gold_record("train__b-2", "pkg/mod.py", 1, 2, 1), "eligible": False}
    gold = _write_gold(tmp_path / "gold.jsonl", [skipped, eligible])
    assert [t.instance_id for t in load_training_tasks(gold)] == ["train__a-1"]


def test_pusty_plik_gold_to_blad(tmp_path: Path) -> None:
    gold = _write_gold(tmp_path / "gold.jsonl", [])
    with pytest.raises(TrainingDataError, match="brak kwalifikowanych"):
        load_training_tasks(gold)


class _Refused(Exception):
    pass


def _collect_refusing(
    tmp_path: Path, refused: set[int], count: int, samples: int = 1
) -> dict[str, int]:
    base = _tasks()[0]
    tasks = [
        TrainingTask(
            gold_task_from_record(_gold_record(f"train__t-{i}", "pkg/mod.py", 5, 6, 5)),
            base.base_commit,
        )
        for i in range(count)
    ]
    started: list[int] = []

    def checkout_fn(work_dir: Path, name: str, commit: str) -> Path:
        started.append(len(started))
        return tmp_path

    def policy_for(seed: int, temperature: float):
        def policy(messages, tools, tool_choice) -> AssistantTurn:
            if started[-1] in refused:
                raise _Refused("HTTP 400")
            return AssistantTurn(content="nie wiem", tool_calls=[])

        return policy

    return collect(
        tasks,
        _statements(tasks),
        policy_for,
        tmp_path,
        tmp_path / "out.jsonl",
        samples,
        0.8,
        0,
        model=MODEL,
        checkout_fn=checkout_fn,
        task_errors=(_Refused,),
    )


def test_refused_task_is_skipped_without_a_record(tmp_path: Path) -> None:
    assert _collect_refusing(tmp_path, {0}, 2) == {"new": 1, "skipped": 0, "rejected": 1}
    assert [r["instance_id"] for r in _read_lines(tmp_path / "out.jsonl")] == ["train__t-1"]


def test_refusals_in_a_row_stop_the_run(tmp_path: Path) -> None:
    with pytest.raises(_Refused):
        _collect_refusing(tmp_path, set(range(MAX_REJECTED_IN_A_ROW)), MAX_REJECTED_IN_A_ROW + 2)


def test_one_refused_task_with_many_samples_does_not_stop_the_run(tmp_path: Path) -> None:
    result = _collect_refusing(tmp_path, {0}, 2, samples=MAX_REJECTED_IN_A_ROW + 1)
    assert result == {"new": MAX_REJECTED_IN_A_ROW + 1, "skipped": 0, "rejected": 1}


def test_resume_is_not_stopped_by_refusals_between_saved_tasks(tmp_path: Path) -> None:
    count = 2 * MAX_REJECTED_IN_A_ROW
    refused = set(range(0, count, 2))
    _collect_refusing(tmp_path, refused, count)
    result = _collect_refusing(tmp_path, set(range(len(refused))), count)
    assert result == {"new": 0, "skipped": count - len(refused), "rejected": len(refused)}
