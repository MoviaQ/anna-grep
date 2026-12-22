"""Liczniki „co model widział” w rekordach: z pętli i z migracji starych przebiegów."""

import json
from pathlib import Path
from typing import Any

import pytest

from anna_grep.agent.loop import D020, AssistantTurn, Episode, ToolCall, run_episode
from anna_grep.tools import Limits, RepoTools
from anna_grep.train.migrate_seen import count_seen
from anna_grep.train.select import select

LIMITS = Limits(200, 50, 100, 300, 10.0, 10.0)


@pytest.fixture
def tools(tmp_path: Path) -> RepoTools:
    (tmp_path / "real.py").write_text("".join(f"x{n} = {n}\n" for n in range(1, 11)))
    (tmp_path / "other.py").write_text("y = 1\n")
    (tmp_path / "link.py").symlink_to("real.py")
    return RepoTools(tmp_path, LIMITS)


def _call(name: str, call_id: str, **args: Any) -> ToolCall:
    return ToolCall(id=call_id, name=name, arguments=json.dumps(args))


def _episode(tools: RepoTools, *calls: ToolCall, answer: list[tuple[str, int, int]]) -> Episode:
    locations = [{"path": p, "start_line": s, "end_line": e} for p, s, e in answer]
    turns = iter(
        [
            AssistantTurn(content=None, tool_calls=list(calls)),
            AssistantTurn(content=None, tool_calls=[_call("finish", "f", locations=locations)]),
        ]
    )

    def policy(
        messages: list[dict[str, Any]], tools: list[dict[str, Any]], tool_choice: str | dict
    ) -> AssistantTurn:
        return next(turns)

    return run_episode(policy, tools, "bug", D020)


def _record(episode: Episode) -> dict[str, Any]:
    return {
        "instance_id": "train__a-1",
        "locations": [[x.path, x.start_line, x.end_line] for x in episode.locations],
        "messages": episode.messages,
    }


@pytest.mark.parametrize(
    ("calls", "answer"),
    [
        ([("read", {"path": "link.py"})], [("link.py", 1, 10)]),
        ([("read", {"path": "./real.py", "end_line": 4})], [("real.py", 1, 10)]),
        (
            [("grep", {"pattern": "x3 "}), ("read", {"path": "other.py"})],
            [("real.py", 1, 3), ("other.py", 1, 1)],
        ),
        ([("read", {"path": "brak.py"})], [("real.py", 1, 2)]),
    ],
)
def test_migracja_liczy_tak_samo_jak_petla(
    tools: RepoTools, calls: list[tuple[str, dict[str, Any]]], answer: list[tuple[str, int, int]]
) -> None:
    made = [_call(name, f"c{i}", **args) for i, (name, args) in enumerate(calls)]
    episode = _episode(tools, *made, answer=answer)
    assert count_seen(_record(episode), tools) == (
        episode.answer_lines_seen,
        episode.answer_lines_total,
    )


def test_odczyt_przez_dowiazanie_przechodzi_selekcje(tools: RepoTools) -> None:
    episode = _episode(tools, _call("read", "r", path="link.py"), answer=[("link.py", 1, 10)])
    assert (episode.answer_lines_seen, episode.answer_lines_total) == (10, 10)
    record = {
        **_record(episode),
        "sample": 0,
        "status": episode.status,
        "tool_turns": episode.tool_turns,
        "budget_violations": 0,
        "file_f1": 1.0,
        "line_f1": 1.0,
        "rejected": [],
        "answer_lines_seen": episode.answer_lines_seen,
        "answer_lines_total": episode.answer_lines_total,
    }
    assert len(select([record]).kept) == 1


def test_powtorzone_zakresy_licza_sie_raz(tools: RepoTools) -> None:
    answer = [("real.py", 1, 4)] * 3 + [("real.py", 5, 6)]
    episode = _episode(tools, _call("read", "r", path="real.py", end_line=4), answer=answer)
    assert (episode.answer_lines_seen, episode.answer_lines_total) == (4, 6)
    assert count_seen(_record(episode), tools) == (4, 6)
