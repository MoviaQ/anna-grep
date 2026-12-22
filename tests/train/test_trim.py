"""Przycinanie odpowiedzi do pozycji trafiających we wzorzec."""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from anna_grep.harness.scoring import GoldFile, GoldTask
from anna_grep.limits import AGENT_LIMITS
from anna_grep.tools import RepoTools
from anna_grep.train import trim
from anna_grep.train.collect import TrainingDataError
from anna_grep.train.migrate_seen import count_seen
from anna_grep.train.select import select
from anna_grep.train.trim import trim_file, trim_record

GOLD = GoldTask("t-1", "o/r", "train", (GoldFile("a.py", True, (5,), (), ((4, 6),)),))


def _recount(record: Mapping[str, Any]) -> tuple[int, int]:
    total = sum(end - start + 1 for _, start, end in record["locations"])
    return total, total


def _record(locations: list[list[Any]]) -> dict[str, Any]:
    args = {"locations": [{"path": p, "start_line": s, "end_line": e} for p, s, e in locations]}
    call = {"id": "f", "function": {"name": "finish", "arguments": json.dumps(args)}}
    return {
        "instance_id": "t-1",
        "sample": 0,
        "status": "ok",
        "budget_violations": 0,
        "tool_turns": 1,
        "file_f1": 0.5,
        "line_f1": 0.1,
        "locations": locations,
        "answer_lines_seen": 999,  # liczniki pełnej odpowiedzi, po przycięciu nieaktualne
        "answer_lines_total": 999,
        "rejected": [{"index": 3, "reason": "x"}],
        "messages": [{"role": "assistant", "content": "", "tool_calls": [call]}],
    }


def test_drops_other_files_and_ranges_that_miss_the_change() -> None:
    record = _record([["a.py", 4, 6], ["b.py", 1, 9], ["a.py", 50, 90]])
    out = trim_record(record, GOLD, _recount)
    finish = json.loads(out["messages"][0]["tool_calls"][0]["function"]["arguments"])
    assert finish == {"locations": [{"path": "a.py", "start_line": 4, "end_line": 6}]}
    assert (out["file_f1"], out["line_f1"], out["rejected"]) == (1.0, 1.0, [])
    assert len(select([out]).kept) == 1
    assert len(record["locations"]) == 3  # wejście nietknięte


def test_run_without_hits_is_unchanged() -> None:
    record = _record([["b.py", 1, 9]])
    assert trim_record(record, GOLD, _recount) == record


def test_missing_gold_file_still_fails_selection() -> None:
    gold = GoldTask("t-1", "o/r", "train", (*GOLD.files, GoldFile("c.py", False, (), (), ())))
    out = trim_record(_record([["a.py", 4, 6]]), gold, _recount)
    assert out["file_f1"] < 1
    assert select([out]).kept == []


def test_file_without_line_scoring_is_kept() -> None:
    gold = GoldTask("t-1", "o/r", "train", (GoldFile("c.py", False, (), (), ()),))
    assert trim_record(_record([["c.py", 1, 3]]), gold, _recount)["locations"] == [["c.py", 1, 3]]


def test_several_finish_calls_leave_the_record_unchanged() -> None:
    record = _record([["a.py", 4, 6], ["b.py", 1, 9]])
    record["messages"][-1]["tool_calls"].append(
        {"id": "g", "function": {"name": "finish", "arguments": "{}"}}
    )
    assert trim_record(record, GOLD, _recount) == record


def test_preserves_models_own_finish_entries_and_extra_fields() -> None:
    record = _record([["a.py", 4, 6], ["b.py", 1, 9]])
    args = {
        "note": "kept-note",
        "locations": [
            {"path": "a.py", "start_line": 4, "end_line": 6, "reason": "hit"},
            {"path": "b.py", "start_line": 1, "end_line": 9, "reason": "miss"},
        ],
    }
    record["messages"][0]["tool_calls"][0]["function"]["arguments"] = json.dumps(args)
    out = trim_record(record, GOLD, _recount)
    finish = json.loads(out["messages"][0]["tool_calls"][0]["function"]["arguments"])
    assert finish == {
        "note": "kept-note",
        "locations": [{"path": "a.py", "start_line": 4, "end_line": 6, "reason": "hit"}],
    }


def test_matches_relative_dot_slash_path_in_finish() -> None:
    record = _record([["a.py", 4, 6], ["b.py", 1, 9]])
    args = {
        "locations": [
            {"path": "./a.py", "start_line": 4, "end_line": 6},
            {"path": "b.py", "start_line": 1, "end_line": 9},
        ]
    }
    record["messages"][0]["tool_calls"][0]["function"]["arguments"] = json.dumps(args)
    out = trim_record(record, GOLD, _recount)
    finish = json.loads(out["messages"][0]["tool_calls"][0]["function"]["arguments"])
    assert finish == {"locations": [{"path": "./a.py", "start_line": 4, "end_line": 6}]}


def test_non_object_finish_arguments_is_a_data_error(tmp_path: Path) -> None:
    record = _record([["a.py", 4, 6]])
    record["messages"][0]["tool_calls"][0]["function"]["arguments"] = "[]"
    _write(tmp_path / "in.jsonl", record)
    with pytest.raises(TrainingDataError, match=r"in\.jsonl.*rekord 1"):
        trim_file(tmp_path / "in.jsonl", {"t-1": GOLD}, tmp_path / "out.jsonl", lambda _: _recount)


def _write(path: Path, *records: dict[str, Any]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in records), "utf-8")


def test_unknown_instance_is_a_data_error_with_position(tmp_path: Path) -> None:
    record = _record([["a.py", 4, 6]])
    record["instance_id"] = "inny"
    _write(tmp_path / "in.jsonl", record)
    with pytest.raises(TrainingDataError, match=r"in\.jsonl.*rekord 1.*inny"):
        trim_file(tmp_path / "in.jsonl", {"t-1": GOLD}, tmp_path / "out.jsonl", lambda _: _recount)
    assert not (tmp_path / "out.jsonl").exists()


def test_trim_file_writes_atomically(tmp_path: Path) -> None:
    _write(tmp_path / "in.jsonl", _record([["a.py", 4, 6], ["b.py", 1, 9]]))
    assert (
        trim_file(tmp_path / "in.jsonl", {"t-1": GOLD}, tmp_path / "out.jsonl", lambda _: _recount)
        == 1
    )
    assert json.loads((tmp_path / "out.jsonl").read_text())["locations"] == [["a.py", 4, 6]]
    assert not (tmp_path / "out.jsonl.part").exists()


def test_main_checks_leak_before_using_the_pattern(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Leak(Exception):
        pass

    def refuse(*args: Any) -> None:
        raise Leak

    monkeypatch.setattr(trim, "load_training_tasks", lambda path: [])
    monkeypatch.setattr(trim, "load_verified_index", lambda path: None)
    monkeypatch.setattr(trim, "check_no_leak", refuse)
    with pytest.raises(Leak):
        trim.main(["--in", "i", "--gold", "g", "--out", str(tmp_path / "o"), "--cache", "c"])
    assert not (tmp_path / "o").exists()


@pytest.mark.parametrize(
    "broken",
    [
        {"locations": None},
        {"locations": [["a.py"]]},
        {"messages": []},
        {"messages": [{"role": "assistant"}]},
        {"status": None, "locations": 5},
    ],
)
def test_broken_record_is_a_data_error_with_position(
    tmp_path: Path, broken: dict[str, Any]
) -> None:
    _write(tmp_path / "in.jsonl", {**_record([["a.py", 4, 6]]), **broken})
    with pytest.raises(TrainingDataError, match=r"in\.jsonl.*rekord 1"):
        trim_file(tmp_path / "in.jsonl", {"t-1": GOLD}, tmp_path / "out.jsonl", lambda _: _recount)


def test_main_refuses_to_overwrite_the_input(tmp_path: Path) -> None:
    path = str(tmp_path / "in.jsonl")
    with pytest.raises(SystemExit):
        trim.main(["--in", path, "--gold", "g", "--out", path])


def test_main_refuses_to_overwrite_the_input_through_a_link(tmp_path: Path) -> None:
    (tmp_path / "in.jsonl").write_text("x", "utf-8")
    (tmp_path / "out.jsonl").hardlink_to(tmp_path / "in.jsonl")
    with pytest.raises(SystemExit):
        trim.main(
            [
                "--in",
                str(tmp_path / "in.jsonl"),
                "--gold",
                "g",
                "--out",
                str(tmp_path / "out.jsonl"),
            ]
        )


def test_main_refuses_to_overwrite_the_gold(tmp_path: Path) -> None:
    gold = tmp_path / "gold.jsonl"
    with pytest.raises(SystemExit):
        trim.main(["--in", str(tmp_path / "in.jsonl"), "--gold", str(gold), "--out", str(gold)])


def test_trimmed_answer_gets_its_own_seen_line_counts(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("x\n" * 9, "utf-8")
    record = _record([["a.py", 4, 6], ["b.py", 1, 9]])
    read = {"id": "r", "function": {"name": "read", "arguments": '{"path": "a.py"}'}}
    record["messages"] = [
        {"role": "assistant", "content": "", "tool_calls": [read]},
        {"role": "tool", "tool_call_id": "r", "content": "4: x\n5: x"},
        *record["messages"],
    ]
    tools = RepoTools(tmp_path, AGENT_LIMITS)
    out = trim_record(record, GOLD, lambda r: count_seen(r, tools))
    assert (out["answer_lines_seen"], out["answer_lines_total"]) == (2, 3)
