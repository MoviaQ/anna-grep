"""Flaga `--path-example` (D-042): nazwa pliku wyników i odmowy."""

import pytest

from anna_grep.harness.run_baseline import main, results_name


def test_agent_results_name_contains_the_variant() -> None:
    names = {
        mode: results_name("agent", "minicpm5-2b-q4_k_s", "dev-tune", None, mode)
        for mode in ("none", "fixed", "repo")
    }
    assert names == {
        "none": "agent-minicpm5-2b-q4_k_s-dev-tune-path-none",
        "fixed": "agent-minicpm5-2b-q4_k_s-dev-tune-path-fixed",
        "repo": "agent-minicpm5-2b-q4_k_s-dev-tune-path-repo",
    }
    assert (
        results_name("agent", "minicpm5-1b-q4_k_m", "dev-tune", 2, "repo")
        == "agent-minicpm5-1b-q4_k_m-dev-tune-path-repo-first2"
    )


def test_non_agent_results_name_is_unchanged() -> None:
    assert results_name("rg", None, "dev-tune", None, "none") == "rg-dev-tune"
    assert (
        results_name("oracle-agent", None, "dev-tune", 3, "none") == "oracle-agent-dev-tune-first3"
    )


@pytest.mark.parametrize("system", ["rg", "oracle-agent"])
def test_path_example_only_for_agent(system: str, capsys) -> None:
    with pytest.raises(SystemExit):
        main(["--system", system, "--split", "dev-tune", "--path-example", "fixed"])
    assert "--path-example" in capsys.readouterr().err


def test_unknown_path_example_is_refused(capsys) -> None:
    with pytest.raises(SystemExit):
        main(
            [
                "--system",
                "agent",
                "--model",
                "minicpm5-1b-q4_k_m",
                "--split",
                "dev-tune",
                "--path-example",
                "inny",
            ]
        )
    assert "invalid choice" in capsys.readouterr().err


# --- D-042, wariant `repo` bez pliku .py w katalogu głównym (decyzja właściciela) ---------


def _finish_policy(messages, specs, choice):
    from anna_grep.agent.loop import AssistantTurn, ToolCall

    args = '{"locations": [{"path": "a.py", "start_line": 1, "end_line": 1}]}'
    return AssistantTurn(content=None, tool_calls=[ToolCall("c1", "finish", args)])


def _tools(tmp_path, files):
    from anna_grep.harness.run_baseline import AGENT_LIMITS
    from anna_grep.tools import RepoTools

    for f in files:
        (tmp_path / f).write_text("x = 1\n")
    return RepoTools(tmp_path, AGENT_LIMITS)


def test_agent_record_stores_the_example(tmp_path) -> None:
    from anna_grep.harness.run_baseline import agent_record

    record = agent_record(_finish_policy, _tools(tmp_path, ["a.py"]), "bug", "repo")
    assert record["status"] == "ok" and record["path_example"] == "a.py"
    assert agent_record(_finish_policy, _tools(tmp_path, []), "bug", "none")["path_example"] is None


def test_repo_variant_without_root_py_is_skipped_not_run(tmp_path) -> None:
    from anna_grep.harness.run_baseline import agent_record

    def never_called(*_):
        raise AssertionError("model nie powinien dostać zadania")

    record = agent_record(never_called, _tools(tmp_path, ["README.rst"]), "bug", "repo")
    assert record["status"] == "skipped"
    assert "brak pliku .py" in record["reason"] and record["path_example"] is None
