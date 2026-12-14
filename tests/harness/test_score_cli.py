import json
from pathlib import Path

import pytest

from anna_grep.harness.score import report
from anna_grep.harness.scoring import ScoringError, load_gold, oracle_answer

GOLD = Path(__file__).resolve().parents[2] / "eval" / "tasks" / "gold.jsonl"


def _write(path: Path, records: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    return path


def test_oracle_predictions_report_ones(tmp_path: Path) -> None:
    tasks = load_gold(GOLD, "dev-tune")
    records = [
        {
            "instance_id": t.instance_id,
            "status": "ok",
            "locations": [[x.path, x.start_line, x.end_line] for x in oracle_answer(t)],
        }
        for t in tasks
    ]
    records[0] = {"instance_id": tasks[0].instance_id, "status": "failed", "reason": "timeout"}
    text = report(_write(tmp_path / "p.jsonl", records), GOLD)
    assert "Podział `dev-tune`, 50 zadań" in text
    assert "awarie (liczone jako 0): 1 z 50" in text
    f1_row = next(line for line in text.splitlines() if line.startswith("| F1 plików |"))
    assert f1_row.split("|")[-2].strip().startswith("0.980")  # 49/50 bez progu


def test_report_refuses_partial_or_duplicate_runs(tmp_path: Path) -> None:
    t = load_gold(GOLD, "dev-tune")[0]
    one = {"instance_id": t.instance_id, "status": "failed", "reason": "x"}
    with pytest.raises(ScoringError, match="brak"):
        report(_write(tmp_path / "a.jsonl", [one]), GOLD)
    with pytest.raises(ScoringError, match="dwa razy"):
        report(_write(tmp_path / "b.jsonl", [one, one]), GOLD)


def _traced(task, files_seen: list[str], calls: int, truncated: bool) -> dict:
    loc = oracle_answer(task)[0]
    call = {"name": "read", "status": "ok", "truncated": truncated}
    return {
        "instance_id": task.instance_id,
        "status": "ok",
        "locations": [[loc.path, loc.start_line, loc.end_line]],
        "seconds": 1.0,
        "trace": {
            "tool_turns": 1,
            "budget_violations": 0,
            "answer_lines_seen": loc.n_lines,
            "answer_lines_total": loc.n_lines,
            "turns": [
                {
                    "index": 1,
                    "phase": "tools",
                    "seconds_model": 0.5,
                    "seconds_tools": 0.1,
                    "prompt_tokens": 1000,
                    "completion_tokens": 50,
                    "files_seen": files_seen,
                    "calls": [call] * calls,
                },
                {
                    "index": 2,
                    "phase": "tools",
                    "seconds_model": 0.4,
                    "seconds_tools": 0.0,
                    "prompt_tokens": 1500,
                    "completion_tokens": 30,
                    "files_seen": [],
                    "calls": [{"name": "finish", "status": "ok", "truncated": False}],
                },
            ],
        },
    }


def test_trace_section_reports_d014_measures(tmp_path: Path) -> None:
    tasks = load_gold(GOLD, "dev-tune")
    records = [_traced(t, [t.files[0].path], 2, False) for t in tasks]
    records[0] = _traced(tasks[0], ["unrelated.py"], 3, True)
    text = report(_write(tmp_path / "p.jsonl", records), GOLD)
    assert "## Przebieg agenta" in text
    assert "pierwszy raz pokazał plik wzorca: 1: 49, nigdy: 1" in text
    assert "wywołania na turę: mediana 2.0; 2: 49, 3: 1" in text
    assert "wyniki narzędzi ucięte limitem (D-032): 3 z 101 wywołań" in text
    assert "powtórzone identyczne wywołania (niewykonane, D-035): 0; nieczytelne" in text
    assert "tokeny promptu na turę: mediana 1250.0, maks. 1500" in text
    assert "prefill" not in text  # brak `timings` (np. wyrocznia): sekcja czasów się nie pojawia


def test_trace_section_reports_llama_timings(tmp_path: Path) -> None:
    tasks = load_gold(GOLD, "dev-tune")
    records = [_traced(t, [t.files[0].path], 1, False) for t in tasks]
    for r in records:
        first, second = r["trace"]["turns"]
        first["timings"] = {"prompt_n": 1000, "prompt_ms": 8000.0, "predicted_ms": 2000.0}
        second["timings"] = {
            "prompt_n": 500,
            "cache_n": 1000,
            "prompt_ms": 4000.0,
            "predicted_ms": 1000.0,
        }
    text = report(_write(tmp_path / "p.jsonl", records), GOLD)
    assert "prefill na zadanie: mediana 12.0 s; dekodowanie: mediana 3.0 s" in text
    assert "z cache prefiksu: 50000 z 125000 (40.0%)" in text


def test_partial_traces_are_refused(tmp_path: Path) -> None:
    tasks = load_gold(GOLD, "dev-tune")
    records = [_traced(t, [], 1, False) for t in tasks]
    del records[0]["trace"]
    with pytest.raises(ScoringError, match="przebieg"):
        report(_write(tmp_path / "p.jsonl", records), GOLD)


def test_skipped_tasks_count_as_zero_and_are_listed(tmp_path: Path) -> None:
    # Pominięcie (D-042, wariant `repo`) to zadanie niepróbowane: 0 jak awaria (D-015),
    # bez przebiegu agenta, wymienione osobno.
    tasks = load_gold(GOLD, "dev-tune")
    trace = {
        "tool_turns": 1,
        "budget_violations": 0,
        "answer_lines_seen": 1,
        "answer_lines_total": 1,
        "turns": [],
    }
    records = [
        {
            "instance_id": t.instance_id,
            "status": "ok",
            "locations": [[x.path, x.start_line, x.end_line] for x in oracle_answer(t)],
            "trace": trace,
        }
        for t in tasks
    ]
    records[0] = {"instance_id": tasks[0].instance_id, "status": "skipped", "reason": "D-042: x"}
    text = report(_write(tmp_path / "s.jsonl", records), GOLD)
    assert "awarie (liczone jako 0): 0 z 50" in text
    assert "pominięte, niepróbowane (liczone jako 0): 1 z 50" in text
    assert f"  - {tasks[0].instance_id}: D-042: x" in text
    f1_row = next(line for line in text.splitlines() if line.startswith("| F1 plików |"))
    assert f1_row.split("|")[-2].strip().startswith("0.980")
