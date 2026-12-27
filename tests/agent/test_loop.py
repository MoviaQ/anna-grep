import copy
import json
from pathlib import Path
from typing import Any

import pytest

from anna_grep.agent.loop import (
    D020,
    FINISH_CHOICE,
    AssistantTurn,
    Budget,
    MalformedReply,
    PolicyError,
    ToolCall,
    episode_record,
    run_episode,
)
from anna_grep.answer import Location
from anna_grep.harness.score import trace_stats
from anna_grep.harness.scoring import GoldTask
from anna_grep.tools import Limits, RepoTools

LIMITS = Limits(200, 50, 100, 300, 10.0, 10.0)


class Scripted:
    """Model z góry zapisanym scenariuszem. Zapamiętuje, co dostał w każdej turze."""

    def __init__(self, turns: list[AssistantTurn | Exception]) -> None:
        self.turns = turns
        self.seen_messages: list[list[dict[str, Any]]] = []
        self.seen_tools: list[list[str]] = []
        self.seen_choice: list[str] = []

    def __call__(self, messages, tools, tool_choice) -> AssistantTurn:
        self.seen_choice.append(tool_choice)
        self.seen_messages.append(copy.deepcopy(messages))
        self.seen_tools.append([t["function"]["name"] for t in tools])
        step = self.turns[len(self.seen_messages) - 1]
        if isinstance(step, Exception):
            raise step
        return step


def call(name: str, i: int = 0, **args: Any) -> ToolCall:
    return ToolCall(id=f"{name}-{i}", name=name, arguments=json.dumps(args))


def turn(*calls: ToolCall) -> AssistantTurn:
    return AssistantTurn(content=None, tool_calls=list(calls))


def finish(*locs: tuple[str, int, int]) -> AssistantTurn:
    return turn(
        call("finish", locations=[{"path": p, "start_line": s, "end_line": e} for p, s, e in locs])
    )


@pytest.fixture
def tools(tmp_path: Path) -> RepoTools:
    outside = tmp_path / "secret.txt"
    outside.write_text("TOKEN=abc\n")
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "mod.py").write_text("def foo():\n    return 1\n\n\ndef bar():\n    return 2\n")
    return RepoTools(repo, LIMITS)


def test_happy_path_logs_and_answer(tools: RepoTools) -> None:
    policy = Scripted(
        [
            turn(
                call("grep", 0, pattern="def bar"),
                call("read", 1, path="pkg/mod.py", end_line=2),
            ),
            finish(("pkg/mod.py", 5, 6), ("pkg/mod.py", 1, 2)),
        ]
    )
    ep = run_episode(policy, tools, "bar returns the wrong value", D020)
    assert ep.status == "ok" and ep.reason is None
    assert ep.locations == [Location("pkg/mod.py", 5, 6), Location("pkg/mod.py", 1, 2)]
    assert ep.tool_turns == 1 and len(ep.turns) == 2
    assert [c.status for c in ep.turns[0].calls] == ["ok", "ok"]
    assert ep.turns[0].files_seen == ["pkg/mod.py"]
    assert (ep.answer_lines_seen, ep.answer_lines_total) == (3, 4)
    tool_msgs = [m for m in policy.seen_messages[1] if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_msgs] == ["grep-0", "read-1"]
    assert tool_msgs[0]["content"] == "pkg/mod.py:5:def bar():"
    assert tool_msgs[1]["content"] == "1: def foo():\n2:     return 1"


def test_history_is_append_only(tools: RepoTools) -> None:
    policy = Scripted(
        [turn(call("glob", 0, pattern="**/*.py")), turn(call("grep", 0, pattern="foo")), finish()]
    )
    run_episode(policy, tools, "x", D020)
    first, second, third = policy.seen_messages
    assert second[: len(first)] == first and third[: len(second)] == second


def test_calls_over_turn_limit_are_rejected_not_run(tools: RepoTools) -> None:
    calls = [call("grep", i, pattern=f"def{i}") for i in range(10)]
    policy = Scripted([turn(*calls), finish(("pkg/mod.py", 1, 2))])
    ep = run_episode(policy, tools, "x", Budget(max_tool_turns=4, max_calls_per_turn=8))
    statuses = [c.status for c in ep.turns[0].calls]
    assert statuses == ["ok"] * 8 + ["rejected_budget"] * 2
    assert ep.budget_violations == 2
    rejected = [m for m in policy.seen_messages[1] if m["role"] == "tool"][8:]
    assert all(m["content"].startswith("Odrzucone") for m in rejected)


def test_answer_only_step_after_budget(tools: RepoTools) -> None:
    grep = turn(call("grep", 0, pattern="foo"))
    policy = Scripted([grep, grep, finish(("pkg/mod.py", 1, 2))])
    ep = run_episode(policy, tools, "x", Budget(max_tool_turns=2, max_calls_per_turn=8))
    assert policy.seen_tools[1] == policy.seen_tools[2] == ["grep", "glob", "read", "finish"]
    assert policy.seen_choice == ["auto", "auto", FINISH_CHOICE]
    assert policy.seen_messages[2][-1]["content"] == "No tool turns left. Call `finish` now."
    assert ep.status == "ok" and ep.tool_turns == 2 and ep.turns[-1].phase == "answer"


def test_tool_call_in_answer_step_fails_episode(tools: RepoTools) -> None:
    grep = turn(call("grep", 0, pattern="foo"))
    policy = Scripted([grep, grep])
    ep = run_episode(policy, tools, "x", Budget(max_tool_turns=1, max_calls_per_turn=8))
    assert ep.status == "failed" and "tylko-odpowiedź" in (ep.reason or "")
    assert ep.budget_violations == 1 and ep.locations == []


def test_bad_calls_are_reported_to_model_and_count(tools: RepoTools) -> None:
    bad = [
        ToolCall("a", "shell", '{"cmd": "ls"}'),
        ToolCall("b", "grep", "{not json"),
        ToolCall("c", "read", '{"path": "pkg/mod.py", "start_line": true}'),
        ToolCall("d", "read", '{"path": "pkg/mod.py", "mode": "w"}'),
        ToolCall("e", "read", '{"path": "../secret.txt"}'),
    ]
    policy = Scripted([turn(*bad), finish(("pkg/mod.py", 1, 1))])
    ep = run_episode(policy, tools, "x", D020)
    assert [c.status for c in ep.turns[0].calls] == ["error"] * 5
    contents = [m["content"] for m in policy.seen_messages[1] if m["role"] == "tool"]
    assert all(c.startswith("Błąd") for c in contents)
    assert not any("TOKEN" in c for c in contents)
    assert ep.tool_turns == 1


def test_turn_without_calls_uses_budget(tools: RepoTools) -> None:
    talk = AssistantTurn(content="Let me think.", tool_calls=[])
    policy = Scripted([talk, finish(("pkg/mod.py", 1, 1))])
    ep = run_episode(policy, tools, "x", Budget(max_tool_turns=1, max_calls_per_turn=8))
    assert ep.tool_turns == 1 and policy.seen_choice == ["auto", FINISH_CHOICE]
    assert policy.seen_messages[1][-1]["content"].startswith("Nie wywołano")


def test_invalid_answer_items_are_rejected(tools: RepoTools) -> None:
    policy = Scripted([finish(("pkg/mod.py", 1, 2), ("pkg/mod.py", 5, 99), ("nope.py", 1, 1))])
    ep = run_episode(policy, tools, "x", D020)
    assert ep.status == "ok" and ep.locations == [Location("pkg/mod.py", 1, 2)]
    assert [r["index"] for r in ep.rejected] == [1, 2]
    assert ep.answer_lines_seen == 0


def test_all_invalid_answer_fails(tools: RepoTools) -> None:
    ep = run_episode(Scripted([finish(("nope.py", 1, 1))]), tools, "x", D020)
    assert ep.status == "failed" and ep.reason == "odpowiedź bez poprawnych pozycji"


@pytest.mark.parametrize("args", ['{"locations": "a.py"}', '{"answer": []}', "nie json"])
def test_malformed_finish_fails(tools: RepoTools, args: str) -> None:
    ep = run_episode(Scripted([turn(ToolCall("f", "finish", args))]), tools, "x", D020)
    assert ep.status == "failed" and "finish" in (ep.reason or "")


def test_calls_next_to_finish_are_ignored_and_logged(tools: RepoTools) -> None:
    both = turn(call("grep", 0, pattern="foo"), finish(("pkg/mod.py", 1, 2)).tool_calls[0])
    ep = run_episode(Scripted([both]), tools, "x", D020)
    assert ep.status == "ok"
    assert [c.status for c in ep.turns[0].calls] == ["ignored_with_finish", "ok"]


def test_policy_error_is_explicit_failure(tools: RepoTools) -> None:
    policy = Scripted([turn(call("grep", 0, pattern="foo")), PolicyError("server 500")])
    ep = run_episode(policy, tools, "x", D020)
    assert ep.status == "failed" and ep.reason == "błąd modelu: server 500"
    assert len(ep.turns) == 2


def test_truncation_is_visible_to_model(tools: RepoTools, tmp_path: Path) -> None:
    small = RepoTools(tools.root, Limits(1, 50, 100, 300, 10.0, 10.0))
    policy = Scripted([turn(call("read", 0, path="pkg/mod.py")), finish(("pkg/mod.py", 1, 1))])
    ep = run_episode(policy, small, "x", D020)
    content = next(m for m in policy.seen_messages[1] if m["role"] == "tool")["content"]
    assert content.endswith("[ucięto: pominięto 5 pozycji; zawęź zapytanie]")
    assert ep.turns[0].calls[0].truncated


def test_first_message_lists_top_level_entries(tools: RepoTools) -> None:
    (tools.root / "setup.py").write_text("")
    (tools.root / ".git").mkdir()
    policy = Scripted([finish(("pkg/mod.py", 1, 1))])
    run_episode(policy, tools, "bug", D020)
    first_user = policy.seen_messages[0][1]["content"]
    assert "Top-level entries of the repository:\npkg/\nsetup.py\n\n" in first_user
    assert "<repository_root>" not in first_user
    assert ".git" not in first_user


def test_repeated_identical_call_is_not_rerun(tools: RepoTools) -> None:
    same = call("grep", 0, pattern="def bar")
    again = ToolCall("grep-1", "grep", '{"pattern":  "def bar"}')
    policy = Scripted([turn(same), turn(again), finish(("pkg/mod.py", 5, 6))])
    ep = run_episode(policy, tools, "x", D020)
    assert [c.status for c in ep.turns[1].calls] == ["duplicate"]
    content = [m for m in policy.seen_messages[2] if m["role"] == "tool"][-1]["content"]
    assert content == "Same call as in turn 1; the result is unchanged (see above)."
    assert ep.tool_turns == 2


def test_failed_call_can_be_repeated(tools: RepoTools) -> None:
    bad = call("read", 0, path="missing.py")
    policy = Scripted([turn(bad), turn(bad), finish(("pkg/mod.py", 1, 1))])
    ep = run_episode(policy, tools, "x", D020)
    assert [c.status for c in ep.turns[1].calls] == ["error"]


def test_malformed_reply_costs_a_turn_not_the_episode(tools: RepoTools) -> None:
    policy = Scripted([MalformedReply("bad JSON"), finish(("pkg/mod.py", 1, 1))])
    ep = run_episode(policy, tools, "x", D020)
    assert ep.status == "ok" and ep.tool_turns == 1
    assert [c.status for c in ep.turns[0].calls] == ["malformed"]
    last = policy.seen_messages[1][-1]
    assert last["role"] == "user" and last["content"].startswith("Your previous reply")
    assert policy.seen_messages[1][: len(policy.seen_messages[0])] == policy.seen_messages[0]


def test_malformed_reply_in_answer_step_fails(tools: RepoTools) -> None:
    grep = turn(call("grep", 0, pattern="foo"))
    policy = Scripted([grep, MalformedReply("bad JSON")])
    ep = run_episode(policy, tools, "x", Budget(max_tool_turns=1, max_calls_per_turn=8))
    assert ep.status == "failed" and "finish" in (ep.reason or "")


def cut_finish() -> AssistantTurn:
    broken = ToolCall("f", "finish", '{"locations": [{"path": "pkg/mo')
    return AssistantTurn(content="analiza", tool_calls=[broken], finish_reason="length")


def test_finish_cut_by_the_token_limit_costs_a_turn_not_the_episode(tools: RepoTools) -> None:
    policy = Scripted([cut_finish(), finish(("pkg/mod.py", 1, 1))])
    ep = run_episode(policy, tools, "x", Budget(max_tool_turns=1, max_calls_per_turn=8))
    assert ep.status == "ok" and ep.tool_turns == 1
    assert policy.seen_choice == ["auto", FINISH_CHOICE]
    assert [c.status for c in ep.turns[0].calls] == ["malformed"]
    assert policy.seen_messages[1][:-1] == policy.seen_messages[0]
    assert policy.seen_messages[1][-1]["content"].startswith("Your previous reply")


def test_report_counts_the_same_tool_turns_as_the_episode(tools: RepoTools) -> None:
    grep = turn(call("grep", 0, pattern="foo"))
    policy = Scripted([grep, cut_finish(), finish(("pkg/mod.py", 1, 1))])
    ep = run_episode(policy, tools, "x", Budget(max_tool_turns=4, max_calls_per_turn=8))
    report = trace_stats(
        [{"instance_id": "a", **episode_record(ep)}], [GoldTask("a", "r", "dev", ())]
    )
    assert ep.tool_turns == 2
    assert "- wywołania na turę: mediana 0.5; 0: 1, 1: 1" in report


def test_finish_cut_in_the_answer_step_fails(tools: RepoTools) -> None:
    grep = turn(call("grep", 0, pattern="foo"))
    policy = Scripted([grep, cut_finish()])
    ep = run_episode(policy, tools, "x", Budget(max_tool_turns=1, max_calls_per_turn=8))
    assert ep.status == "failed" and "finish" in (ep.reason or "")


def test_answer_step_forces_finish_by_name(tools: RepoTools) -> None:
    grep = turn(call("grep", 0, pattern="foo"))
    policy = Scripted([grep, finish(("pkg/mod.py", 1, 1))])
    run_episode(policy, tools, "x", Budget(max_tool_turns=1, max_calls_per_turn=8))
    assert policy.seen_choice == ["auto", FINISH_CHOICE]
    assert FINISH_CHOICE == {"type": "function", "function": {"name": "finish"}}


def test_history_never_carries_invalid_json_arguments(tools: RepoTools) -> None:
    cut = ToolCall("c", "grep", '{"pattern": "foo", "pa')
    listy = ToolCall("d", "grep", '["foo"]')
    policy = Scripted([turn(cut, listy), finish(("pkg/mod.py", 1, 1))])
    ep = run_episode(policy, tools, "x", D020)
    assistant = next(m for m in policy.seen_messages[1] if m["role"] == "assistant")
    args = [c["function"]["arguments"] for c in assistant["tool_calls"]]
    assert args == ["{}", "{}"]
    assert [c.arguments for c in ep.turns[0].calls] == [cut.arguments, listy.arguments]
    assert all(c.status == "error" for c in ep.turns[0].calls)


def test_model_text_is_kept_in_the_trace(tools: RepoTools) -> None:
    cut = AssistantTurn(
        content='<tool_call>{"name": "finish", "argu', tool_calls=[], finish_reason="length"
    )
    policy = Scripted([turn(call("grep", 0, pattern="foo")), cut])
    ep = run_episode(policy, tools, "x", Budget(max_tool_turns=1, max_calls_per_turn=8))
    record = episode_record(ep)
    assert ep.status == "failed"
    assert record["trace"]["turns"][-1]["content"] == '<tool_call>{"name": "finish", "argu'
    assert record["trace"]["turns"][-1]["finish_reason"] == "length"
    assert record["trace"]["turns"][0]["content"] is None


def test_finish_schema_and_prompt_bound_locations() -> None:
    from anna_grep.agent.prompts import MAX_LOCATIONS, SYSTEM_PROMPT, TOOL_SPECS

    spec = next(t for t in TOOL_SPECS if t["function"]["name"] == "finish")
    locations = spec["function"]["parameters"]["properties"]["locations"]
    assert locations["maxItems"] == MAX_LOCATIONS == 10
    assert f"at most {MAX_LOCATIONS} " in SYSTEM_PROMPT
    assert "src/app.py" not in json.dumps(TOOL_SPECS) + SYSTEM_PROMPT


def test_finish_over_location_limit_is_refused(tools: RepoTools) -> None:
    policy = Scripted([finish(*[("pkg/mod.py", 1, 1)] * 11)])
    ep = run_episode(policy, tools, "bug", D020)
    assert ep.status == "failed" and "limit 10" in (ep.reason or "")
    assert ep.locations == []


def test_budget_rejects_bool_and_nan() -> None:
    with pytest.raises(ValueError, match="całkowitą"):
        Budget(True, 1)
    with pytest.raises(ValueError, match="całkowitą"):
        Budget(float("nan"), 1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="całkowitą"):
        Budget(1, False)


def test_seen_record_uses_resolved_path_without_re_resolving(
    tools: RepoTools, monkeypatch: pytest.MonkeyPatch
) -> None:
    from anna_grep.agent.loop import SeenLines
    from anna_grep.tools import ToolError, ToolResult

    def _boom(self: RepoTools, rel_path: str) -> Path:
        raise AssertionError("tools.resolve nie powinno być wołane drugi raz")

    monkeypatch.setattr(RepoTools, "resolve", _boom)
    seen = SeenLines()
    files = seen.record(
        "read",
        ToolResult(text="1: x\n2: y", truncated=False, omitted=0, resolved_path="pkg/mod.py"),
    )
    assert files == {"pkg/mod.py"}
    assert seen.lines == {"pkg/mod.py": {1, 2}}

    with pytest.raises(ToolError, match="brak rozwiązanej ścieżki"):
        seen.record("read", ToolResult(text="1: x", truncated=False, omitted=0))


def test_wyniki_petli_rozpoznaja_filtr_danych_i_maska_sft(tools: RepoTools) -> None:
    """Wiąże komunikaty pętli ze stałymi, po których `select` i `sft` je rozpoznają."""
    from anna_grep.agent.loop import SAME_CALL_PREFIX, TOOL_ERROR_PREFIX
    from anna_grep.train.select import _has_repeated_call
    from anna_grep.train.sft import masked_turns

    same = call("grep", 0, pattern="def bar")
    bad = ToolCall("bad", "shell", '{"cmd": "ls"}')
    policy = Scripted([turn(same), turn(same), turn(bad), finish(("pkg/mod.py", 5, 6))])
    run_episode(policy, tools, "x", D020)
    history = policy.seen_messages[-1]
    tool_results = [m["content"] for m in history if m["role"] == "tool"]
    assert any(c.startswith(SAME_CALL_PREFIX) for c in tool_results)
    assert any(c.startswith(TOOL_ERROR_PREFIX) for c in tool_results)
    assert _has_repeated_call(history)
    assert masked_turns(history)
