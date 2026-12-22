"""Diagnoza błędów agenta z zapisanych przebiegów (AG-010).

Liczy dla każdego zadania kategorie strat względem `gold.jsonl`:
1. pliku wzorca nie było w żadnym wyniku narzędzi (`files_seen`);
2. plik wzorca był w wynikach narzędzi, ale nie trafił do odpowiedzi;
3. plik wzorca trafił do odpowiedzi, ale linie są złe (F1 linii tego pliku < 1);
4. wystąpił błąd „nie ma takiej ścieżki” (w narzędziach albo w odrzuconym `finish`).

Dodatkowo liczy błędy `end_line ... poza plikiem` (AG-014; w narzędziach i w odrzuconym
`finish`) oraz — gdy podano `--work-dir` lub `--repos-dir` — sprawdza, ile uciętych
wywołań `grep` (limit 50 trafień) miało plik wzorca dopiero po pierwszych 50 liniach
i czy w tych zadaniach plik pozostał niewidziany lub niezwrócony (AG-013).

Użycie:

    uv run python -m anna_grep.harness.diagnose \\
        --gold eval/tasks/gold.jsonl --split dev-tune \\
        --predictions eval/results/sft-v3-v5/dev-tune/agent-minicpm5-2b-q4_k_s.predictions.jsonl \\
        --work-dir eval/work --repos-dir eval/repos
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from anna_grep.answer import Location
from anna_grep.harness.score import load_predictions
from anna_grep.harness.scoring import GoldFile, GoldTask, ScoringError, load_gold
from anna_grep.tools import Limits, RepoTools, ToolError

NO_SUCH_PATH = "nie ma takiej ścieżki"
END_LINE_EOF = "end_line "
OUT_OF_FILE = "poza plikiem"
GREP_LIMIT = 50
_UNLIMITED_GREP = Limits(
    max_read_lines=100_000,
    max_grep_matches=100_000,
    max_glob_results=100_000,
    max_line_chars=10_000,
    grep_timeout_s=30.0,
    glob_timeout_s=30.0,
)


@dataclass(frozen=True)
class TaskDiagnosis:
    instance_id: str
    failed: bool
    has_unseen_gold: bool
    has_seen_not_returned: bool
    has_bad_lines: bool
    has_no_such_path_tool: bool
    has_no_such_path_finish: bool
    has_end_line_eof_tool: bool
    has_end_line_eof_finish: bool
    truncated_greps: int
    no_such_path_tool_calls: int
    no_such_path_finish_items: int
    end_line_eof_tool_calls: int
    end_line_eof_finish_items: int

    @property
    def has_no_such_path(self) -> bool:
        return self.has_no_such_path_tool or self.has_no_such_path_finish

    @property
    def has_end_line_eof(self) -> bool:
        return self.has_end_line_eof_tool or self.has_end_line_eof_finish


@dataclass
class GrepDropReport:
    truncated_calls: int = 0
    checked_calls: int = 0
    unchecked_calls: int = 0
    calls_dropping_gold: int = 0
    tasks_with_dropped_gold: set[str] = field(default_factory=set)
    tasks_dropped_never_seen: set[str] = field(default_factory=set)
    tasks_dropped_not_returned: set[str] = field(default_factory=set)
    tasks_with_truncated_grep: set[str] = field(default_factory=set)
    dropped_files: list[tuple[str, str, str]] = field(default_factory=list)


@dataclass(frozen=True)
class DiagnosisSummary:
    label: str
    total_tasks: int
    failed_tasks: int
    unseen_gold_tasks: int
    seen_not_returned_tasks: int
    bad_lines_tasks: int
    no_such_path_tasks: int
    no_such_path_tool_tasks: int
    no_such_path_finish_tasks: int
    end_line_eof_tasks: int
    end_line_eof_tool_tasks: int
    end_line_eof_finish_tasks: int
    no_such_path_tool_calls: int
    no_such_path_finish_items: int
    end_line_eof_tool_calls: int
    end_line_eof_finish_items: int
    total_greps: int
    truncated_greps: int
    grep_drops: GrepDropReport | None = None


def _file_lines_exact(gold_file: GoldFile, returned: Sequence[Location]) -> bool:
    """Czy zwrócone zakresy w tym pliku pokrywają dokładnie regiony wzorca (F1 linii == 1)."""
    if not gold_file.line_scored:
        return True
    file_locs = [loc for loc in returned if loc.path == gold_file.path]
    if not file_locs:
        return False
    covered = {ln for loc in file_locs for ln in range(loc.start_line, loc.end_line + 1)}
    region_lines = gold_file.region_lines()
    precision_ok = covered.issubset(region_lines)
    changed_ok = all(ln in covered for ln in gold_file.changed_lines)
    insertions_ok = all(
        (before is not None and before in covered) or (after is not None and after in covered)
        for before, after in gold_file.insertions
    )
    return precision_ok and changed_ok and insertions_ok


def diagnose_task(task: GoldTask, record: Mapping[str, Any]) -> TaskDiagnosis:
    """Liczy kategorie błędów dla jednego zadania z rekordu `.predictions.jsonl`."""
    trace = record.get("trace")
    if trace is None:
        raise ScoringError(f"{task.instance_id}: brak pola `trace` w rekordzie")

    turns: list[dict[str, Any]] = trace["turns"]
    seen_files: set[str] = set()
    no_such_path_tool_calls = 0
    end_line_eof_tool_calls = 0
    truncated_greps = 0

    for turn in turns:
        seen_files.update(turn.get("files_seen", ()))
        for call in turn.get("calls", ()):
            detail = call.get("detail") or ""
            if NO_SUCH_PATH in detail:
                no_such_path_tool_calls += 1
            if END_LINE_EOF in detail and OUT_OF_FILE in detail:
                end_line_eof_tool_calls += 1
            if call.get("name") == "grep" and call.get("truncated"):
                truncated_greps += 1

    rejected = record.get("rejected", ())
    no_such_path_finish_items = sum(NO_SUCH_PATH in (item.get("reason") or "") for item in rejected)
    end_line_eof_finish_items = sum(
        END_LINE_EOF in (reason := item.get("reason") or "") and OUT_OF_FILE in reason
        for item in rejected
    )

    returned = [Location(p, s, e) for p, s, e in record.get("locations", ())]
    returned_paths = {loc.path for loc in returned}
    gold_paths = task.paths

    unseen_gold = gold_paths - seen_files
    seen_not_returned = (gold_paths & seen_files) - returned_paths
    bad_lines = any(
        gf.path in returned_paths and not _file_lines_exact(gf, returned) for gf in task.files
    )

    return TaskDiagnosis(
        instance_id=task.instance_id,
        failed=record.get("status") != "ok",
        has_unseen_gold=bool(unseen_gold),
        has_seen_not_returned=bool(seen_not_returned),
        has_bad_lines=bad_lines,
        has_no_such_path_tool=no_such_path_tool_calls > 0,
        has_no_such_path_finish=no_such_path_finish_items > 0,
        has_end_line_eof_tool=end_line_eof_tool_calls > 0,
        has_end_line_eof_finish=end_line_eof_finish_items > 0,
        truncated_greps=truncated_greps,
        no_such_path_tool_calls=no_such_path_tool_calls,
        no_such_path_finish_items=no_such_path_finish_items,
        end_line_eof_tool_calls=end_line_eof_tool_calls,
        end_line_eof_finish_items=end_line_eof_finish_items,
    )


def summarize_records(
    label: str,
    tasks: Sequence[GoldTask],
    records: Sequence[Mapping[str, Any]],
    grep_drops: GrepDropReport | None = None,
) -> DiagnosisSummary:
    """Agreguje diagnozy dla listy zadań."""
    by_id = {r["instance_id"]: r for r in records}
    missing = [t.instance_id for t in tasks if t.instance_id not in by_id]
    if missing:
        raise ScoringError(f"brak rekordów dla zadań: {missing[:5]}")

    diagnoses = [diagnose_task(task, by_id[task.instance_id]) for task in tasks]
    total_greps = sum(
        1
        for task in tasks
        for turn in by_id[task.instance_id]["trace"]["turns"]
        for call in turn.get("calls", ())
        if call.get("name") == "grep"
    )
    return DiagnosisSummary(
        label=label,
        total_tasks=len(diagnoses),
        failed_tasks=sum(d.failed for d in diagnoses),
        unseen_gold_tasks=sum(d.has_unseen_gold for d in diagnoses),
        seen_not_returned_tasks=sum(d.has_seen_not_returned for d in diagnoses),
        bad_lines_tasks=sum(d.has_bad_lines for d in diagnoses),
        no_such_path_tasks=sum(d.has_no_such_path for d in diagnoses),
        no_such_path_tool_tasks=sum(d.has_no_such_path_tool for d in diagnoses),
        no_such_path_finish_tasks=sum(d.has_no_such_path_finish for d in diagnoses),
        end_line_eof_tasks=sum(d.has_end_line_eof for d in diagnoses),
        end_line_eof_tool_tasks=sum(d.has_end_line_eof_tool for d in diagnoses),
        end_line_eof_finish_tasks=sum(d.has_end_line_eof_finish for d in diagnoses),
        no_such_path_tool_calls=sum(d.no_such_path_tool_calls for d in diagnoses),
        no_such_path_finish_items=sum(d.no_such_path_finish_items for d in diagnoses),
        end_line_eof_tool_calls=sum(d.end_line_eof_tool_calls for d in diagnoses),
        end_line_eof_finish_items=sum(d.end_line_eof_finish_items for d in diagnoses),
        total_greps=total_greps,
        truncated_greps=sum(d.truncated_greps for d in diagnoses),
        grep_drops=grep_drops,
    )


def load_gold_commits(path: Path) -> dict[str, str]:
    """Mapuje `instance_id -> base_commit` z `gold.jsonl`."""
    commits: dict[str, str] = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            if rec.get("eligible") and rec.get("base_commit"):
                commits[rec["instance_id"]] = rec["base_commit"]
    return commits


def _parse_grep_hit_path(line: str) -> str | None:
    idx = line.find(":")
    if idx <= 0:
        return None
    return line[:idx].removeprefix("./")


def _run_rg_all(repo_dir: Path, args_dict: Mapping[str, Any]) -> list[str] | None:
    """Uruchamia `RepoTools.grep` z dużym limitem, żeby nie rozjeżdżać się z flagami `tools.py`."""
    pattern = args_dict.get("pattern")
    if not isinstance(pattern, str) or not pattern:
        return None
    rel_path = args_dict.get("path", ".")
    if not isinstance(rel_path, str) or not rel_path:
        rel_path = "."
    file_glob = args_dict.get("glob")
    if file_glob is not None and not isinstance(file_glob, str):
        return None
    ignore_case = bool(args_dict.get("ignore_case", False))
    try:
        tools = RepoTools(repo_dir, _UNLIMITED_GREP)
        res = tools.grep(pattern, rel_path=rel_path, ignore_case=ignore_case, file_glob=file_glob)
    except ToolError:
        return None
    if not res.text:
        return []
    return res.text.split("\n")


def _git_head(repo_dir: Path) -> str | None:
    proc = subprocess.run(
        ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    return proc.stdout.strip()


def _find_git_source(repo: str, work_dir: Path | None, repos_dir: Path | None) -> Path | None:
    slug = repo.replace("/", "__")
    if repos_dir is not None:
        bare = repos_dir / f"{slug}.git"
        if bare.is_dir():
            return bare
    if work_dir is not None:
        wt = work_dir / slug
        if wt.is_dir():
            return wt
    return None


def analyze_grep_drops(
    tasks: Sequence[GoldTask],
    records: Sequence[Mapping[str, Any]],
    commits: Mapping[str, str],
    work_dir: Path | None = None,
    repos_dir: Path | None = None,
    limit: int = GREP_LIMIT,
) -> GrepDropReport:
    """Sprawdza, ile razy ucięty `grep` miał plik wzorca dopiero po `limit` trafieniach."""
    report = GrepDropReport()
    by_id = {r["instance_id"]: r for r in records}

    pending_by_commit: dict[
        tuple[str, str], list[tuple[GoldTask, Mapping[str, Any], dict[str, Any]]]
    ] = {}
    for task in tasks:
        rec = by_id[task.instance_id]
        for turn in rec["trace"]["turns"]:
            for call in turn.get("calls", ()):
                if call.get("name") == "grep" and call.get("truncated"):
                    report.truncated_calls += 1
                    report.tasks_with_truncated_grep.add(task.instance_id)
                    commit = commits.get(task.instance_id)
                    if not commit or (work_dir is None and repos_dir is None):
                        report.unchecked_calls += 1
                        continue
                    pending_by_commit.setdefault((task.repo, commit), []).append((task, rec, call))

    for (repo, commit), calls in pending_by_commit.items():
        slug = repo.replace("/", "__")
        direct_dir = work_dir / slug if work_dir is not None else None
        if direct_dir is not None and direct_dir.is_dir() and _git_head(direct_dir) == commit:
            _check_calls_in_dir(direct_dir, calls, report, limit)
            continue

        git_source = _find_git_source(repo, work_dir, repos_dir)
        if git_source is None:
            report.unchecked_calls += len(calls)
            continue

        with tempfile.TemporaryDirectory(prefix="anna-grep-ag010-") as tmp:
            wt = Path(tmp) / "repo"
            add = subprocess.run(
                ["git", "-C", str(git_source), "worktree", "add", "--detach", str(wt), commit],
                capture_output=True,
                check=False,
            )
            if add.returncode != 0:
                report.unchecked_calls += len(calls)
                continue
            try:
                _check_calls_in_dir(wt, calls, report, limit)
            finally:
                subprocess.run(
                    ["git", "-C", str(git_source), "worktree", "remove", "--force", str(wt)],
                    capture_output=True,
                    check=False,
                )

    return report


def _check_calls_in_dir(
    repo_dir: Path,
    calls: Iterable[tuple[GoldTask, Mapping[str, Any], dict[str, Any]]],
    report: GrepDropReport,
    limit: int,
) -> None:
    for task, rec, call in calls:
        try:
            args_dict = json.loads(call.get("arguments") or "{}")
        except json.JSONDecodeError:
            report.unchecked_calls += 1
            continue
        if not isinstance(args_dict, dict):
            report.unchecked_calls += 1
            continue
        lines = _run_rg_all(repo_dir, args_dict)
        if lines is None:
            report.unchecked_calls += 1
            continue
        report.checked_calls += 1
        first_files = {p for line in lines[:limit] if (p := _parse_grep_hit_path(line)) is not None}
        later_files = {p for line in lines[limit:] if (p := _parse_grep_hit_path(line)) is not None}
        dropped = sorted((task.paths & later_files) - first_files)
        if dropped:
            report.calls_dropping_gold += 1
            report.tasks_with_dropped_gold.add(task.instance_id)
            seen_files = {p for t in rec["trace"]["turns"] for p in t.get("files_seen", ())}
            returned_files = {loc[0] for loc in rec.get("locations", ())}
            if any(p not in seen_files for p in dropped):
                report.tasks_dropped_never_seen.add(task.instance_id)
            if any(p not in returned_files for p in dropped):
                report.tasks_dropped_not_returned.add(task.instance_id)
            pattern = str(args_dict.get("pattern", ""))
            for path in dropped:
                report.dropped_files.append((task.instance_id, pattern, path))


def _pct(count: int, total: int) -> str:
    if total == 0:
        return "0,0%"
    return f"{count / total * 100:.1f}%".replace(".", ",")


def format_markdown(summaries: Sequence[DiagnosisSummary]) -> str:
    """Buduje tabelę Markdown z wynikami diagnozy."""
    lines = [
        "| Zbiór | Zadania | Pliku nie było w wynikach | Plik był, brak w odpowiedzi "
        "| Plik dobry, linie złe | Ścieżka nie istnieje (narz. / finish) "
        "| `end_line` poza plikiem (narz. / finish) | Ucięte `grep` "
        "| Po limicie 50 (niewidz. / brak w odp.) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summaries:
        n = s.total_tasks
        if s.grep_drops is None:
            drops_cell = "nie sprawdzono"
        elif s.grep_drops.checked_calls == 0:
            drops_cell = f"nie sprawdzono (0/{s.grep_drops.truncated_calls})"
        else:
            d = s.grep_drops
            drops_cell = (
                f"{len(d.tasks_with_dropped_gold)}/{n} "
                f"({_pct(len(d.tasks_with_dropped_gold), n)}), {d.calls_dropping_gold} wyw. "
                f"({len(d.tasks_dropped_never_seen)} / {len(d.tasks_dropped_not_returned)})"
            )
            if d.unchecked_calls:
                drops_cell += f" (niespr.: {d.unchecked_calls})"
        lines.append(
            f"| {s.label} | {n} "
            f"| {s.unseen_gold_tasks} ({_pct(s.unseen_gold_tasks, n)}) "
            f"| {s.seen_not_returned_tasks} ({_pct(s.seen_not_returned_tasks, n)}) "
            f"| {s.bad_lines_tasks} ({_pct(s.bad_lines_tasks, n)}) "
            f"| {s.no_such_path_tasks} ({_pct(s.no_such_path_tasks, n)}) "
            f"({s.no_such_path_tool_tasks}/{s.no_such_path_finish_tasks}) "
            f"| {s.end_line_eof_tasks} ({_pct(s.end_line_eof_tasks, n)}) "
            f"({s.end_line_eof_tool_tasks}/{s.end_line_eof_finish_tasks}), "
            f"{s.end_line_eof_tool_calls} wyw. / {s.end_line_eof_finish_items} fin. "
            f"| {s.truncated_greps}/{s.total_greps} ({_pct(s.truncated_greps, s.total_greps)}) "
            f"| {drops_cell} |"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Diagnoza błędów agenta (AG-010).")
    parser.add_argument("--gold", type=Path, required=True, help="Ścieżka do gold.jsonl")
    parser.add_argument("--predictions", type=Path, required=True, help="Plik .predictions.jsonl")
    parser.add_argument("--split", default=None, help="Nazwa podziału z gold.jsonl")
    parser.add_argument("--label", default=None, help="Etykieta wiersza w tabeli")
    parser.add_argument("--work-dir", type=Path, default=None, help="Katalog eval/work")
    parser.add_argument("--repos-dir", type=Path, default=None, help="Katalog eval/repos")
    args = parser.parse_args(argv)

    tasks = load_gold(args.gold, args.split)
    _, records = load_predictions(args.predictions)
    grep_drops: GrepDropReport | None = None
    if args.work_dir is not None or args.repos_dir is not None:
        commits = load_gold_commits(args.gold)
        grep_drops = analyze_grep_drops(
            tasks,
            records,
            commits,
            work_dir=args.work_dir,
            repos_dir=args.repos_dir,
        )
    summary = summarize_records(
        args.label or args.predictions.stem,
        tasks,
        records,
        grep_drops=grep_drops,
    )
    print(format_markdown([summary]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
