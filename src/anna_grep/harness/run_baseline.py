"""Uruchamia system (baseline albo agenta) na jednym podziale i zapisuje odpowiedzi.

Użycie:

    uv run python -m anna_grep.harness.run_baseline --system rg --split dev-tune

Wynik: `eval/results/<system>-<split>.predictions.jsonl`, jeden rekord na zadanie:
status (`ok`/`failed`), zwalidowane pozycje, odrzucone pozycje z powodem, czas i dane
diagnostyczne systemu. Punktuje `anna_grep.harness.score`.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from anna_grep.agent.loop import D020, episode_record, run_episode
from anna_grep.agent.oracle import OraclePolicy
from anna_grep.answer import validate_answer
from anna_grep.baselines.rg_baseline import MAX_MATCHES, run_rg_baseline
from anna_grep.harness.checkout import checkout
from anna_grep.harness.dataset import PINS, fetch
from anna_grep.harness.scoring import load_gold
from anna_grep.tools import Limits, RepoTools, ToolError

log = logging.getLogger("run_baseline")
# oracle-agent: sprawdzian harnessu (agent znający wzorzec), nie system do porównań.
SYSTEMS = ["rg", "oracle-agent"]
ROOT = Path(__file__).resolve().parents[3]

# Limity narzędzi baseline'u. Baseline nie ma kontekstu modelu, więc limity są szerokie;
# MAX_MATCHES to próg „nazwa zbyt ogólna” z algorytmu, a nie ochrona kontekstu.
RG_LIMITS = Limits(
    max_read_lines=100_000,
    max_grep_matches=MAX_MATCHES,
    max_glob_results=1_000_000,
    max_line_chars=500,
    grep_timeout_s=60.0,
)


def problem_statements(dataset_key: str) -> dict[str, str]:
    path = fetch(PINS[dataset_key], ROOT / "eval" / "cache")
    rows = pq.read_table(path, columns=["instance_id", "problem_statement"]).to_pylist()
    return {r["instance_id"]: r["problem_statement"] for r in rows}


# Limity narzędzi agenta: chronią kontekst małego modelu. Wartości to propozycja D-032,
# do sprawdzenia na dev-tune (raport podaje, ile wyników zostało uciętych).
AGENT_LIMITS = Limits(
    max_read_lines=200,
    max_grep_matches=50,
    max_glob_results=100,
    max_line_chars=300,
    grep_timeout_s=10.0,
)


def _rg_record(tools: RepoTools, statement: str) -> dict[str, Any]:
    try:
        result = run_rg_baseline(tools, statement)
    except ToolError as exc:
        return {"status": "failed", "reason": str(exc), "locations": [], "rejected": []}
    raw = [
        {"path": loc.path, "start_line": loc.start_line, "end_line": loc.end_line}
        for loc in result.locations
    ]
    checked = validate_answer(raw, tools)
    return {
        "status": "ok" if checked.locations else "failed",
        "reason": None if checked.locations else "pusta odpowiedź (brak trafień)",
        "locations": [[x.path, x.start_line, x.end_line] for x in checked.locations],
        "rejected": [{"index": r.index, "reason": r.reason} for r in checked.rejected],
        "terms": result.terms,
        "dropped_terms": result.dropped_terms,
        "notes": result.notes,
    }


def run(system: str, split: str, work_dir: Path) -> list[dict[str, Any]]:
    if system not in SYSTEMS:
        raise ValueError(f"nieznany system: {system}")
    tasks = load_gold(ROOT / "eval" / "tasks" / "gold.jsonl", split)
    statements = problem_statements("verified")
    with (ROOT / "eval" / "tasks" / "gold.jsonl").open(encoding="utf-8") as fh:
        base_commits = {r["instance_id"]: r["base_commit"] for r in map(json.loads, fh)}
    records: list[dict[str, Any]] = []
    for i, task in enumerate(tasks, start=1):
        log.info("[%d/%d] %s", i, len(tasks), task.instance_id)
        tree = checkout(work_dir, task.repo, base_commits[task.instance_id])
        statement = statements[task.instance_id]
        started = time.perf_counter()
        if system == "rg":
            body = _rg_record(RepoTools(tree, RG_LIMITS), statement)
        else:
            policy = OraclePolicy(task, D020.max_calls_per_turn)
            episode = run_episode(policy, RepoTools(tree, AGENT_LIMITS), statement, D020)
            body = episode_record(episode)
        record: dict[str, Any] = {"instance_id": task.instance_id, "system": system, **body}
        record["seconds"] = round(time.perf_counter() - started, 3)
        records.append(record)
    return records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--system", required=True, choices=SYSTEMS)
    parser.add_argument("--split", required=True, choices=["dev-tune", "dev-select", "test"])
    parser.add_argument("--work-dir", type=Path, default=ROOT / "eval" / "work")
    args = parser.parse_args(argv)
    if args.split == "test":
        # D-026: test jest zamknięty do końca projektu.
        parser.error("podział test jest zamknięty (D-026)")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    records = run(args.system, args.split, args.work_dir)
    out = ROOT / "eval" / "results" / f"{args.system}-{args.split}.predictions.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
    failed = sum(r["status"] == "failed" for r in records)
    log.info("zapisano %s: %d zadań, %d awarii", out, len(records), failed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
