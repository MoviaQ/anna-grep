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
