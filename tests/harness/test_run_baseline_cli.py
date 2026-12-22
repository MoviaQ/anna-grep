"""Flaga `--path-example` (D-042): nazwa pliku wyników i odmowy."""

import contextlib
import json
from pathlib import Path
from typing import Any

import pytest

from anna_grep.agent.loop import AssistantTurn, ToolCall, ToolChoice
from anna_grep.harness import run_baseline
from anna_grep.harness.path_example import UnknownPathExampleMode
from anna_grep.harness.run_baseline import (
    AGENT_LIMITS,
    agent_record,
    lora_server_args,
    main,
    results_name,
)
from anna_grep.tools import RepoTools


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


def _finish_policy(
    messages: list[dict[str, Any]], tools: list[dict[str, Any]], tool_choice: ToolChoice
) -> AssistantTurn:
    args = '{"locations": [{"path": "a.py", "start_line": 1, "end_line": 1}]}'
    return AssistantTurn(content=None, tool_calls=[ToolCall("c1", "finish", args)])


def _never_called(
    messages: list[dict[str, Any]], tools: list[dict[str, Any]], tool_choice: ToolChoice
) -> AssistantTurn:
    raise AssertionError("model nie powinien dostać zadania")


def _tools(tmp_path: Path, files: list[str]) -> RepoTools:
    for f in files:
        (tmp_path / f).write_text("x = 1\n")
    return RepoTools(tmp_path, AGENT_LIMITS)


def test_agent_record_stores_the_example(tmp_path: Path) -> None:
    record = agent_record(_finish_policy, _tools(tmp_path, ["a.py"]), "bug", "repo")
    assert record["status"] == "ok" and record["path_example"] == "a.py"
    assert agent_record(_finish_policy, _tools(tmp_path, []), "bug", "none")["path_example"] is None


def test_repo_variant_without_root_py_is_skipped_not_run(tmp_path: Path) -> None:
    record = agent_record(_never_called, _tools(tmp_path, ["README.rst"]), "bug", "repo")
    assert record["status"] == "skipped"
    assert "brak pliku .py" in record["reason"] and record["path_example"] is None


def test_agent_record_refuses_unknown_mode(tmp_path: Path) -> None:
    with pytest.raises(UnknownPathExampleMode):
        agent_record(_never_called, _tools(tmp_path, ["a.py"]), "bug", "inny")


# --- adapter LoRA z treningu SFT -----------------------------------------------------------


def test_lora_results_name_contains_adapter_hash() -> None:
    name = results_name("agent", "minicpm5-2b-q4_k_s", "dev-tune", None, "none", lora="abcdef0123")
    assert name == "agent-minicpm5-2b-q4_k_s-dev-tune-path-none-lora-abcdef01"


def test_lora_only_for_agent(tmp_path: Path, capsys) -> None:
    adapter = tmp_path / "a.gguf"
    adapter.write_bytes(b"x")
    with pytest.raises(SystemExit):
        main(["--system", "rg", "--split", "dev-tune", "--lora", str(adapter)])
    assert "--lora" in capsys.readouterr().err


def test_missing_lora_file_is_refused(tmp_path: Path, capsys) -> None:
    with pytest.raises(SystemExit):
        main(
            [
                "--system",
                "agent",
                "--model",
                "minicpm5-2b-q4_k_s",
                "--split",
                "dev-tune",
                "--lora",
                str(tmp_path / "brak.gguf"),
            ]
        )
    assert "brak.gguf" in capsys.readouterr().err


def test_lora_scale_in_results_name() -> None:
    name = results_name(
        "agent", "minicpm5-2b-q4_k_s", "dev-tune", None, "none", lora="abcdef0123", lora_scale=0.0
    )
    assert name == "agent-minicpm5-2b-q4_k_s-dev-tune-path-none-lora-abcdef01-x0"


def test_lora_scale_one_keeps_old_name() -> None:
    name = results_name(
        "agent", "minicpm5-2b-q4_k_s", "dev-tune", None, "none", lora="abcdef0123", lora_scale=1.0
    )
    assert name == "agent-minicpm5-2b-q4_k_s-dev-tune-path-none-lora-abcdef01"


def test_lora_server_args_use_scaled_flag(tmp_path: Path) -> None:
    adapter = tmp_path / "a.gguf"
    assert lora_server_args(adapter, 1.0) == ("--lora", str(adapter))
    assert lora_server_args(adapter, 0.0) == ("--lora-scaled", f"{adapter}:0.0")


def test_lora_scale_without_lora_is_refused(capsys) -> None:
    with pytest.raises(SystemExit):
        main(
            [
                "--system",
                "agent",
                "--model",
                "minicpm5-2b-q4_k_s",
                "--split",
                "dev-tune",
                "--lora-scale",
                "0",
            ]
        )
    assert "--lora-scale" in capsys.readouterr().err


def test_lora_scales_that_differ_late_get_different_names() -> None:
    names = {
        results_name("agent", "m", "dev-tune", None, "none", lora="abcdef0123", lora_scale=scale)
        for scale in (0.3, 0.3000001)
    }
    assert len(names) == 2


@pytest.mark.parametrize("scale", ["nan", "inf", "-inf"])
def test_non_finite_lora_scale_is_refused(tmp_path: Path, capsys, scale: str) -> None:
    adapter = tmp_path / "a.gguf"
    adapter.write_bytes(b"x")
    with pytest.raises(SystemExit):
        main(
            [
                "--system",
                "agent",
                "--model",
                "minicpm5-2b-q4_k_s",
                "--split",
                "dev-tune",
                "--lora",
                str(adapter),
                f"--lora-scale={scale}",
            ]
        )
    assert "--lora-scale" in capsys.readouterr().err


def test_main_records_the_scale_and_passes_it_to_the_server(tmp_path: Path, monkeypatch) -> None:
    adapter = tmp_path / "a.gguf"
    adapter.write_bytes(b"x")
    (tmp_path / "eval" / "results").mkdir(parents=True)
    configs = []

    @contextlib.contextmanager
    def fake_server(_binary, _model, config, _log):
        configs.append(config)
        yield "http://127.0.0.1:1"

    monkeypatch.setattr(run_baseline, "ROOT", tmp_path)
    monkeypatch.setattr(run_baseline, "git_commit", lambda: "abc")
    monkeypatch.setattr(run_baseline, "fetch_model", lambda *_: tmp_path / "model.gguf")
    monkeypatch.setattr(run_baseline, "server_version", lambda _: "test")
    monkeypatch.setattr(run_baseline, "llama_server", fake_server)
    monkeypatch.setattr(run_baseline, "run", lambda *_: None)

    argv = ["--system", "agent", "--model", "minicpm5-2b-q4_k_s", "--split", "dev-tune"]
    assert main([*argv, "--lora", str(adapter), "--lora-scale", "0"]) == 0

    (meta_path,) = (tmp_path / "eval" / "results").glob("*-x0.meta.json")
    assert json.loads(meta_path.read_text())["lora"]["scale"] == 0.0
    assert configs[0].extra_args[-2:] == ("--lora-scaled", f"{adapter}:0.0")


def test_fresh_split_has_its_own_gold() -> None:
    assert run_baseline.gold_path("fresh").name == "gold_fresh.jsonl"
    assert run_baseline.gold_path("dev-tune").name == "gold.jsonl"
