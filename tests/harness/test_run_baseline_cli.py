"""Flaga `--path-example` (D-042): nazwa pliku wyników i odmowy."""

import contextlib
import json
import subprocess
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from anna_grep.agent.loop import AssistantTurn, ToolCall, ToolChoice
from anna_grep.answer import Location
from anna_grep.baselines.rg_baseline import RgResult
from anna_grep.harness import run_baseline
from anna_grep.harness.path_example import UnknownPathExampleMode
from anna_grep.harness.run_baseline import (
    AGENT_LIMITS,
    _rg_record,
    agent_record,
    git_commit,
    lora_server_args,
    main,
    problem_statements,
    results_name,
    run,
)
from anna_grep.harness.scoring import GoldTask, load_gold
from anna_grep.limits import RG_LIMITS
from anna_grep.tools import RepoTools, ToolError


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


def test_problem_statements_reads_parquet(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    parquet_path = tmp_path / "verified.parquet"
    pq.write_table(
        pa.table({"instance_id": ["a-1", "b-2"], "problem_statement": ["bug 1", "bug 2"]}),
        parquet_path,
    )
    monkeypatch.setattr(run_baseline, "ROOT", tmp_path)
    monkeypatch.setattr(run_baseline, "fetch", lambda _pin, _cache: parquet_path)
    assert problem_statements("verified") == {"a-1": "bug 1", "b-2": "bug 2"}


def test_rg_record_ok_empty_and_tool_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "a.py").write_text("x = 1\ny = 2\n", encoding="utf-8")
    tools = RepoTools(tmp_path, RG_LIMITS)

    monkeypatch.setattr(
        run_baseline,
        "run_rg_baseline",
        lambda _t, _s: RgResult(
            locations=[Location("a.py", 1, 1)], terms=["x"], dropped_terms=[], notes=[]
        ),
    )
    ok = _rg_record(tools, "bug")
    assert ok["status"] == "ok" and ok["locations"] == [["a.py", 1, 1]]

    monkeypatch.setattr(
        run_baseline,
        "run_rg_baseline",
        lambda _t, _s: RgResult(locations=[], terms=[], dropped_terms=[], notes=[]),
    )
    empty = _rg_record(tools, "bug")
    assert empty["status"] == "failed" and "pusta odpowiedź" in empty["reason"]

    def raise_tool_error(_t: RepoTools, _s: str) -> RgResult:
        raise ToolError("rg padło")

    monkeypatch.setattr(run_baseline, "run_rg_baseline", raise_tool_error)
    err = _rg_record(tools, "bug")
    assert err["status"] == "failed" and err["reason"] == "rg padło"


def test_run_writes_jsonl_and_counts_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gold_path = tmp_path / "eval" / "tasks" / "gold.jsonl"
    gold_path.parent.mkdir(parents=True)
    gold_path.write_text(
        "\n".join(
            [
                json.dumps({"instance_id": "t-1", "repo": "o/r", "base_commit": "0" * 40}),
                json.dumps({"instance_id": "t-2", "repo": "o/r", "base_commit": "1" * 40}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    tasks = [
        GoldTask(instance_id="t-1", repo="o/r", split="dev-tune", files=()),
        GoldTask(instance_id="t-2", repo="o/r", split="dev-tune", files=()),
    ]
    monkeypatch.setattr(run_baseline, "ROOT", tmp_path)
    monkeypatch.setattr(run_baseline, "load_gold", lambda _p, _s: tasks)
    monkeypatch.setattr(
        run_baseline, "problem_statements", lambda _k: {"t-1": "opis 1", "t-2": "opis 2"}
    )
    monkeypatch.setattr(run_baseline, "checkout", lambda work, _repo, commit: work / commit)

    out = tmp_path / "eval" / "results" / "rg-dev-tune.predictions.jsonl"
    responses = {"opis 1": {"status": "ok", "locations": []}, "opis 2": {"status": "failed"}}
    run(lambda _t, _tree, st: responses[st], "rg", "dev-tune", tmp_path / "work", out, None)

    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [r["status"] for r in rows] == ["ok", "failed"]
    assert not out.with_name(out.name + ".part").exists()


def test_git_commit_clean_and_dirty(monkeypatch: pytest.MonkeyPatch) -> None:
    outputs = iter(["deadbeef\n", ""])
    monkeypatch.setattr(
        run_baseline.subprocess,
        "run",
        lambda *_a, **_kw: subprocess.CompletedProcess([], 0, stdout=next(outputs), stderr=""),
    )
    assert git_commit() == "deadbeef"

    outputs_dirty = iter(["deadbeef\n", " M file.py\n"])
    monkeypatch.setattr(
        run_baseline.subprocess,
        "run",
        lambda *_a, **_kw: subprocess.CompletedProcess(
            [], 0, stdout=next(outputs_dirty), stderr=""
        ),
    )
    assert git_commit() == "deadbeef-dirty"


def test_main_refuses_closed_test_split_and_model_mismatch(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit):
        main(["--system", "rg", "--split", "test"])
    assert "D-026" in capsys.readouterr().err

    with pytest.raises(SystemExit):
        main(["--system", "rg", "--split", "dev-tune", "--model", "minicpm5-2b-q4_k_s"])
    assert "--model" in capsys.readouterr().err


@pytest.mark.parametrize("system", ["rg", "oracle-agent"])
def test_main_runs_rg_and_oracle_and_writes_meta(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, system: str
) -> None:
    (tmp_path / "eval" / "results").mkdir(parents=True)
    seen: list[str] = []

    monkeypatch.setattr(run_baseline, "ROOT", tmp_path)
    monkeypatch.setattr(run_baseline, "git_commit", lambda: "abc123")
    monkeypatch.setattr(run_baseline, "run", lambda _body, name, *_rest: seen.append(name))

    assert main(["--system", system, "--split", "dev-tune"]) == 0
    assert seen == [system]
    meta_path = tmp_path / "eval" / "results" / f"{system}-dev-tune.meta.json"
    assert json.loads(meta_path.read_text(encoding="utf-8"))["system"] == system


def test_answer_format_has_its_own_results_name() -> None:
    args = ("agent", "minicpm5-2b-q4_k_s", "heldout", None, "none")
    assert results_name(*args) == "agent-minicpm5-2b-q4_k_s-heldout-path-none"
    assert results_name(*args, answer_format="python").endswith("-path-none-answer-python")
    assert results_name(*args, grep_scope=True).endswith("-path-none-grep-scope")


def test_grep_scope_refuses_non_agent(capsys) -> None:
    with pytest.raises(SystemExit):
        main(["--system", "rg", "--split", "dev-tune", "--grep-scope"])
    assert "--grep-scope" in capsys.readouterr().err


def test_python_answer_format_refuses_other_models(capsys) -> None:
    argv = ["--system", "agent", "--model", "qwen3-1.7b-q4_k_m", "--split", "dev-tune"]
    with pytest.raises(SystemExit):
        main([*argv, "--answer-format", "python"])
    assert "MiniCPM5" in capsys.readouterr().err


def test_heldout_gold_has_120_tasks() -> None:
    assert len(load_gold(run_baseline.gold_path("heldout"))) == 120


def test_path_hints_results_name_and_agent_only(capsys) -> None:
    name = results_name("agent", "m", "dev-tune", 2, "none", path_hints=True)
    assert name == "agent-m-dev-tune-path-none-hints-first2"
    with pytest.raises(SystemExit):
        main(["--system", "rg", "--split", "dev-tune", "--path-hints"])
    assert "--path-hints" in capsys.readouterr().err


def test_grep_rank_results_name_is_separate() -> None:
    name = results_name("agent", "minicpm5-2b-q4_k_s", "dev-tune", None, "none", grep_rank=True)
    assert name == "agent-minicpm5-2b-q4_k_s-dev-tune-path-none-grep-rank"


def test_grep_rank_only_for_agent(capsys) -> None:
    with pytest.raises(SystemExit):
        main(["--system", "rg", "--split", "dev-tune", "--grep-rank"])
    assert "--grep-rank" in capsys.readouterr().err


def test_fresh_extra_gold_has_407_tasks_from_other_projects() -> None:
    extra = load_gold(run_baseline.gold_path("fresh-extra"))
    fresh = load_gold(run_baseline.gold_path("fresh"))
    assert len(extra) == 407
    assert not {t.repo for t in extra} & {t.repo for t in fresh}


def test_fresh_extra_statements_come_from_the_extra_file(monkeypatch) -> None:
    monkeypatch.setattr(
        run_baseline.fresh, "load_statements", lambda path, gold: {path.name: gold.name}
    )
    assert run_baseline.split_statements("fresh-extra") == {
        "problems_extra.jsonl": "gold_fresh_extra.jsonl"
    }


def test_rebench_val_gold_has_150_tasks_apart_from_the_exam() -> None:
    val = load_gold(run_baseline.gold_path("rebench-val"))
    extra = load_gold(run_baseline.gold_path("fresh-extra"))
    assert len(val) == 150
    assert not {t.repo for t in val} & {t.repo for t in extra}


def test_rebench_val_statements_come_from_swe_rebench(monkeypatch) -> None:
    monkeypatch.setattr(run_baseline, "problem_statements", lambda key: {"dataset": key})
    assert run_baseline.split_statements("rebench-val") == {"dataset": "rebench"}


def test_rebench_val_is_loaded_whole() -> None:
    assert "rebench-val" in run_baseline.WHOLE_FILE_SPLITS


def test_short_turn_variants_have_separate_results() -> None:
    def name(**options) -> str:
        return results_name("agent", "m", "rebench-val", 2, "none", **options)

    assert name() == "agent-m-rebench-val-path-none-first2"
    assert name(finish_now=True) == "agent-m-rebench-val-path-none-finish-now-first2"
    assert name(tool_turn_tokens=512) == "agent-m-rebench-val-path-none-turn-512-first2"


@pytest.mark.parametrize("option", [["--finish-now"], ["--tool-turn-tokens", "512"]])
def test_short_turn_options_only_for_agent(option, capsys) -> None:
    with pytest.raises(SystemExit):
        main(["--system", "rg", "--split", "dev-tune", *option])
    assert option[0] in capsys.readouterr().err


def test_tool_turn_tokens_rejects_zero(capsys) -> None:
    with pytest.raises(SystemExit):
        main(
            "--system agent --model minicpm5-2b-q4_k_s --split dev-tune "
            "--tool-turn-tokens 0".split()
        )
    assert "--tool-turn-tokens" in capsys.readouterr().err
