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
