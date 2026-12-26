"""D-042: przykład ścieżki w prompcie systemowym i opisach `path`."""

import json
from pathlib import Path
from typing import Any

import pytest

from anna_grep.agent.loop import D020, AssistantTurn, ToolCall, ToolChoice, run_episode
from anna_grep.agent.prompts import SYSTEM_PROMPT, TOOL_SPECS, system_prompt, tool_specs
from anna_grep.tools import Limits, RepoTools

LIMITS = Limits(200, 50, 100, 300, 10.0, 10.0)

PINNED_SYSTEM_PROMPT = "\n\n".join(
    [
        "You are a code localization agent. Given an issue report and a repository checked out "
        "at the commit where the issue exists, find the files and line ranges a developer must "
        "read to fix it. You do not write the fix.",
        "Tools are read-only, idempotent and have no side effects. Paths are relative to the "
        "repository root; the root itself is `.`. Use several tool calls in one turn when they "
        "are independent.",
        'When done, call `finish` with `locations`: a list of at most 10 {"path", "start_line", '
        '"end_line"} objects (1-based, inclusive), most important first. Prefer precise ranges '
        "(the function or statement to change) over whole files. Only report ranges you have "
        "seen in tool results. Do not include tests or documentation.",
    ]
)


def _path_descriptions(specs: list[dict[str, Any]]) -> dict[str, str]:
    return {
        t["function"]["name"]: t["function"]["parameters"]["properties"]["path"]["description"]
        for t in specs
        if "path" in t["function"]["parameters"]["properties"]
    }


def _without_path_descriptions(specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    for spec in specs:
        spec["function"]["parameters"]["properties"].get("path", {}).pop("description", None)
    return specs


def test_none_variant_is_the_pinned_prompt() -> None:
    assert SYSTEM_PROMPT == system_prompt(None) == PINNED_SYSTEM_PROMPT
    assert tool_specs(None) == TOOL_SPECS
    assert _path_descriptions(TOOL_SPECS) == {
        "grep": "File or directory, relative to the repository root; `.` is the root. "
        "Default: `.`.",
        "read": "File, relative to the repository root.",
    }


@pytest.mark.parametrize("example", ["src/app.py", "setup.py"])
def test_example_restores_pre_d041_wording_and_nothing_else(example: str) -> None:
    assert system_prompt(example) == PINNED_SYSTEM_PROMPT.replace(
        "repository root;", f"repository root, e.g. `{example}`;"
    )
    assert _path_descriptions(tool_specs(example)) == {
        "grep": f"File or directory, relative, e.g. `{example}`; use `.` for the root. "
        "Default: `.`.",
        "read": f"File, relative, e.g. `{example}`.",
    }
    assert _without_path_descriptions(tool_specs(example)) == _without_path_descriptions(
        tool_specs(None)
    )


def test_run_episode_sends_the_example_to_the_model(tmp_path: Path) -> None:
    (tmp_path / "setup.py").write_text("x = 1\n")
    tools = RepoTools(tmp_path, LIMITS)
    seen: list[tuple[list[dict[str, Any]], list[dict[str, Any]]]] = []

    def policy(
        messages: list[dict[str, Any]], tools: list[dict[str, Any]], tool_choice: ToolChoice
    ) -> AssistantTurn:
        seen.append((messages, tools))
        args = json.dumps({"locations": [{"path": "setup.py", "start_line": 1, "end_line": 1}]})
        return AssistantTurn(content=None, tool_calls=[ToolCall("c1", "finish", args)])

    ep = run_episode(policy, tools, "bug", D020, path_example="setup.py")
    assert ep.status == "ok"
    messages, specs = seen[0]
    assert messages[0]["content"] == system_prompt("setup.py")
    assert specs == tool_specs("setup.py")

    seen.clear()
    run_episode(policy, tools, "bug", D020)
    assert seen[0][0][0]["content"] == PINNED_SYSTEM_PROMPT and seen[0][1] == TOOL_SPECS


def test_finish_now_adds_one_instruction_and_nothing_else() -> None:
    before, sep, after = PINNED_SYSTEM_PROMPT.partition("When done, call `finish`")
    assert system_prompt(None, finish_now=True) == (
        f"{before}As soon as you have seen the relevant code, call `finish` immediately. Do not "
        f"explain, summarize or analyze the issue in text.\n\n{sep}{after}"
    )


def test_run_episode_passes_finish_now_to_the_prompt(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("x = 1\n")
    systems: list[str] = []

    def policy(
        messages: list[dict[str, Any]], tools: Any, tool_choice: ToolChoice
    ) -> AssistantTurn:
        systems.append(messages[0]["content"])
        args = '{"locations": [{"path": "a.py", "start_line": 1, "end_line": 1}]}'
        return AssistantTurn(content="", tool_calls=[ToolCall("f", "finish", args)])

    run_episode(policy, RepoTools(tmp_path, LIMITS), "bug", D020, finish_now=True)
    assert systems == [system_prompt(None, finish_now=True)]
