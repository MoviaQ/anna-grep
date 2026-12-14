"""D-042: warianty przykładu ścieżki w prompcie (bez, stały, realistyczny z repozytorium)."""

import json
from pathlib import Path

import pytest

from anna_grep.agent.loop import D020, AssistantTurn, ToolCall, run_episode
from anna_grep.agent.prompts import (
    FIXED_PATH_EXAMPLE,
    SYSTEM_PROMPT,
    TOOL_SPECS,
    PathExampleError,
    path_example,
    system_prompt,
    tool_specs,
)
from anna_grep.tools import Limits, RepoTools

LIMITS = Limits(200, 50, 100, 300, 10.0)


def _path_descriptions(specs) -> dict[str, str]:
    return {
        t["function"]["name"]: t["function"]["parameters"]["properties"]["path"]["description"]
        for t in specs
        if "path" in t["function"]["parameters"]["properties"]
    }


def _repo(tmp_path: Path, files: list[str], dirs: list[str] = ()) -> RepoTools:
    root = tmp_path / "repo"
    root.mkdir()
    for d in dirs:
        (root / d).mkdir()
    for f in files:
        (root / f).write_text("x = 1\n")
    return RepoTools(root, LIMITS)


def test_none_variant_is_the_current_prompt() -> None:
    assert system_prompt(None) == SYSTEM_PROMPT
    assert tool_specs(None) == TOOL_SPECS
    assert _path_descriptions(TOOL_SPECS) == {
        "grep": "File or directory, relative to the repository root; `.` is the root. "
        "Default: `.`.",
        "read": "File, relative to the repository root.",
    }


@pytest.mark.parametrize("example", [FIXED_PATH_EXAMPLE, "setup.py"])
def test_example_variant_restores_pre_d041_wording(example: str) -> None:
    # Stan sprzed D-041 (58e61b6^): przykład w zdaniu promptu i w obu opisach `path`.
    sentence = f"Paths are relative to the repository root, e.g. `{example}`; the root itself"
    assert sentence in system_prompt(example)
    assert _path_descriptions(tool_specs(example)) == {
        "grep": f"File or directory, relative, e.g. `{example}`; use `.` for the root. "
        "Default: `.`.",
        "read": f"File, relative, e.g. `{example}`.",
    }


def test_example_variant_keeps_everything_else() -> None:
    # Zmienia się tylko przykład: limit `finish` (D-041) i reszta schematów zostają.
    with_example = tool_specs("setup.py")
    for spec in with_example:
        spec["function"]["parameters"]["properties"].get("path", {}).pop("description", None)
    without = tool_specs(None)
    for spec in without:
        spec["function"]["parameters"]["properties"].get("path", {}).pop("description", None)
    assert with_example == without
    assert system_prompt("setup.py").replace(", e.g. `setup.py`", "") == SYSTEM_PROMPT
    assert "at most 10 " in system_prompt("setup.py")


def test_tool_specs_returns_fresh_copies() -> None:
    tool_specs("a.py")[0]["function"]["name"] = "zepsute"
    assert TOOL_SPECS[0]["function"]["name"] == "grep"


def test_path_example_modes(tmp_path: Path) -> None:
    tools = _repo(tmp_path, ["setup.py", "conftest.py", "README.rst"], dirs=["aaa.py", "pkg"])
    assert path_example("none", tools) is None
    assert path_example("fixed", tools) == FIXED_PATH_EXAMPLE == "src/app.py"
    # Pierwszy plik .py z listy, którą widzi model (posortowanej); katalog `aaa.py/` się nie liczy.
    assert path_example("repo", tools) == "conftest.py"


def test_repo_mode_without_root_py_file_is_refused(tmp_path: Path) -> None:
    tools = _repo(tmp_path, ["README.rst"], dirs=["pkg.py"])
    with pytest.raises(PathExampleError, match="brak pliku .py") as exc:
        path_example("repo", tools)
    # Komunikat trafia do pliku wyników w publicznym repo: bez lokalnej ścieżki.
    assert str(tmp_path) not in str(exc.value)


def test_unknown_mode_is_refused(tmp_path: Path) -> None:
    with pytest.raises(PathExampleError, match="nieznany wariant"):
        path_example("inny", _repo(tmp_path, ["a.py"]))


def test_run_episode_sends_the_example_to_the_model(tmp_path: Path) -> None:
    tools = _repo(tmp_path, ["setup.py"])
    seen: list[tuple[list, list]] = []

    def policy(messages, specs, choice):
        seen.append((messages, specs))
        args = json.dumps({"locations": [{"path": "setup.py", "start_line": 1, "end_line": 1}]})
        return AssistantTurn(content=None, tool_calls=[ToolCall("c1", "finish", args)])

    ep = run_episode(policy, tools, "bug", D020, path_example="setup.py")
    assert ep.status == "ok"
    messages, specs = seen[0]
    assert "e.g. `setup.py`" in messages[0]["content"]
    assert _path_descriptions(specs)["read"] == "File, relative, e.g. `setup.py`."

    seen.clear()
    run_episode(policy, tools, "bug", D020)
    assert seen[0][0][0]["content"] == SYSTEM_PROMPT and seen[0][1] == TOOL_SPECS
