from pathlib import Path

from anna_grep.agent.loop import D020, run_episode
from anna_grep.agent.oracle import OraclePolicy
from anna_grep.harness.scoring import GoldFile, GoldTask, score_task
from anna_grep.tools import Limits, RepoTools


def test_oracle_through_loop_scores_one(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("".join(f"x{i} = {i}\n" for i in range(1, 21)))
    gold = GoldTask(
        "t", "o/r", "dev-tune", (GoldFile("a.py", True, (3, 12), (), ((2, 4), (10, 15))),)
    )
    tools = RepoTools(tmp_path, Limits(200, 50, 100, 300, 10.0, 10.0))
    ep = run_episode(OraclePolicy(gold, D020.max_calls_per_turn), tools, "issue", D020)
    assert ep.status == "ok" and ep.tool_turns == 1
    assert ep.answer_lines_seen == ep.answer_lines_total == 9
    s = score_task(ep.locations, gold)
    assert s.files.f1 == 1.0 and s.lines is not None and s.lines.f1 == 1.0
