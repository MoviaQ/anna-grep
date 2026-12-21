"""Przycinanie odpowiedzi do pozycji trafiających we wzorzec."""

import json
from typing import Any

from anna_grep.harness.scoring import GoldFile, GoldTask
from anna_grep.train.select import select
from anna_grep.train.trim import trim_record

GOLD = GoldTask("t-1", "o/r", "train", (GoldFile("a.py", True, (5,), (), ((4, 6),)),))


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
        "rejected": [{"index": 3, "reason": "x"}],
        "messages": [{"role": "assistant", "content": "", "tool_calls": [call]}],
    }


def test_drops_other_files_and_ranges_that_miss_the_change() -> None:
    record = _record([["a.py", 4, 6], ["b.py", 1, 9], ["a.py", 50, 90]])
    out = trim_record(record, GOLD)
    finish = json.loads(out["messages"][0]["tool_calls"][0]["function"]["arguments"])
    assert finish == {"locations": [{"path": "a.py", "start_line": 4, "end_line": 6}]}
    assert (out["file_f1"], out["line_f1"], out["rejected"]) == (1.0, 1.0, [])
    assert len(select([out]).kept) == 1
    assert len(record["locations"]) == 3  # wejście nietknięte


def test_run_without_hits_is_unchanged() -> None:
    record = _record([["b.py", 1, 9]])
    assert trim_record(record, GOLD) == record


def test_missing_gold_file_still_fails_selection() -> None:
    gold = GoldTask("t-1", "o/r", "train", (*GOLD.files, GoldFile("c.py", False, (), (), ())))
    out = trim_record(_record([["a.py", 4, 6]]), gold)
    assert out["file_f1"] < 1
    assert select([out]).kept == []


def test_file_without_line_scoring_is_kept() -> None:
    gold = GoldTask("t-1", "o/r", "train", (GoldFile("c.py", False, (), (), ()),))
    assert trim_record(_record([["c.py", 1, 3]]), gold)["locations"] == [["c.py", 1, 3]]
