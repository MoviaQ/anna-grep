"""Zbiera świeże zadania z GitHuba: zgłoszenie i poprawka scalona po ustalonej dacie.

Po co: ColGrep-Agent-2B trenowano na SWE-rebench i SWE-Fixer, więc zadania z tych zbiorów mógł
już widzieć. Poprawek scalonych po ostatniej zmianie jego wag (2026-10-11) widzieć nie mógł.

Użycie (z katalogu repozytorium, wymaga zalogowanego `gh`):

    uv run python -m anna_grep.harness.fresh --target 200

Wynik: `eval/tasks/gold_fresh.jsonl` w tym samym formacie co `gold.jsonl` (bez kodu i bez treści
zgłoszeń) z `.meta.json`, oraz treści zgłoszeń w `eval/cache/fresh/problems.jsonl` (poza gitem:
to teksty cudzego autorstwa). Meta trzyma ich sha256, więc podmiana treści jest wykrywalna.

Patch to różnica między commitem scalającym a jego pierwszym rodzicem. Przy scaleniu przez
rebase obejmuje ona tylko ostatni commit PR, dlatego liczba plików i linii musi się zgadzać
z tym, co podaje GitHub; niezgodne PR odrzucamy z powodem.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Collection, Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from unidiff.errors import UnidiffParseError

from anna_grep.harness.checkout import CheckoutError, DirtyTreeError, checkout, fetch_commit
from anna_grep.harness.dataset import PINS, Task, fetch, load_tasks
from anna_grep.harness.git_repo import GitError, GitRepo
from anna_grep.harness.gold import GoldError, build_record

log = logging.getLogger("fresh")
ROOT = Path(__file__).resolve().parents[3]

SPLIT = "fresh"
GOLD_PATH = ROOT / "eval" / "tasks" / "gold_fresh.jsonl"
PROBLEMS_PATH = ROOT / "eval" / "cache" / "fresh" / "problems.jsonl"
EXTRA_GOLD_PATH = GOLD_PATH.with_name("gold_fresh_extra.jsonl")
EXTRA_PROBLEMS_PATH = PROBLEMS_PATH.with_name("problems_extra.jsonl")
MERGED_SINCE = "2026-10-12"
MIN_STATEMENT_CHARS = 150
MAX_CHANGED_FILES = 40
MAX_REPO_KB = 500_000
STAR_SLICES = ("200..400", "401..700", "701..1200", "1201..2500", "2501..6000", ">6000")

PULLS_QUERY = """
fragment pulls on Repository {
  nameWithOwner
  pullRequests(states: MERGED, first: 30, orderBy: {field: UPDATED_AT, direction: DESC}) {
    nodes {
      number createdAt mergedAt changedFiles additions deletions
      mergeCommit { oid parents(first: 1) { nodes { oid } } }
      closingIssuesReferences(first: 2) {
        totalCount
        nodes { number title body createdAt lastEditedAt repository { nameWithOwner } }
      }
    }
  }
}
"""


class FreshError(Exception):
    pass


@dataclass(frozen=True)
class Candidate:
    task: Task
    merge_commit: str
    statement: str
    issue: int
    counts: tuple[int, int, int]


def gh_api(*args: str) -> Any:
    """Odpowiedź GitHuba; chwilowe błędy ponawia dwa razy, brak zasobu (404) od razu zgłasza."""
    for wait in (20, 60, None):
        try:
            proc = subprocess.run(
                ["gh", "api", *args], capture_output=True, text=True, timeout=120, check=False
            )
        except subprocess.TimeoutExpired as exc:
            detail = str(exc)[:500]
        else:
            if proc.returncode == 0 and proc.stdout.strip():
                return json.loads(proc.stdout)
            detail = proc.stderr.strip()[:500] or "pusta odpowiedź"
        error = f"gh api {args[0]}: {detail}"
        if wait is None or "HTTP 404" in detail:
            break
        log.warning("%s; ponawiam za %d s", error, wait)
        time.sleep(wait)
    raise FreshError(error)


def list_repos(pages: int) -> list[str]:
    """Aktywne repozytoria Pythona z każdego przedziału gwiazdek (bez forków i archiwów)."""
    names: set[str] = set()
    for stars in STAR_SLICES:
        for page in range(1, pages + 1):
            query = f"language:python stars:{stars} pushed:>={MERGED_SINCE} archived:false"
            found = gh_api(
                "-X", "GET", "search/repositories", "-f", f"q={query}",
                "-f", "per_page=100", "-f", f"page={page}",
            )  # fmt: skip
            if found["incomplete_results"]:
                raise FreshError(f"niepełny wynik wyszukiwania GitHuba: {query}, strona {page}")
            names.update(r["full_name"] for r in found["items"] if r["size"] <= MAX_REPO_KB)
    return sorted(names)


def reject_reason(pull: dict[str, Any], repo: str, since: str) -> str | None:
    """Powód odrzucenia PR przed pobraniem kodu albo None."""
    issues = pull["closingIssuesReferences"]
    if pull["mergedAt"] < since:
        return "merged_too_early"
    if issues["totalCount"] != 1:
        return "not_one_issue"
    issue = issues["nodes"][0]
    if issue["repository"]["nameWithOwner"] != repo:
        return "issue_in_other_repo"
    if issue["createdAt"] >= pull["createdAt"]:
        return "issue_after_pull"
    if issue["lastEditedAt"] and issue["lastEditedAt"] >= pull["createdAt"]:
        return "issue_edited_after_pull"
    if len(issue["body"].strip()) < MIN_STATEMENT_CHARS:
        return "short_issue"
    if pull["changedFiles"] > MAX_CHANGED_FILES:
        return "too_many_changed_files"
    if not pull["mergeCommit"] or not pull["mergeCommit"]["parents"]["nodes"]:
        return "no_merge_commit"
    return None


def to_candidate(pull: dict[str, Any], repo: str) -> Candidate:
    issue = pull["closingIssuesReferences"]["nodes"][0]
    task = Task(
        instance_id=f"{repo.replace('/', '__')}-{pull['number']}",
        repo=repo,
        base_commit=pull["mergeCommit"]["parents"]["nodes"][0]["oid"],
        patch="",
    )
    return Candidate(
        task=task,
        merge_commit=pull["mergeCommit"]["oid"],
        statement=f"{issue['title']}\n\n{issue['body']}",
        issue=issue["number"],
        counts=(pull["changedFiles"], pull["additions"], pull["deletions"]),
    )


def fetch_pulls(repos: Sequence[str]) -> dict[str, list[dict[str, Any]]]:
    """Ostatnio zmieniane scalone PR dla kilku repozytoriów w jednym zapytaniu GraphQL."""
    fields = []
    for i, repo in enumerate(repos):
        owner, name = repo.split("/")
        fields.append(
            f"r{i}: repository(owner: {json.dumps(owner)}, name: {json.dumps(name)}) {{...pulls}}"
        )
    data = gh_api("graphql", "-f", f"query={PULLS_QUERY} query {{ {' '.join(fields)} }}")["data"]
    return {repo: data[f"r{i}"]["pullRequests"]["nodes"] for i, repo in enumerate(repos)}


def fetch_pulls_resilient(
    repos: Sequence[str],
) -> tuple[dict[str, list[dict[str, Any]]], list[str]]:
    try:
        return fetch_pulls(repos), []
    except FreshError as exc:
        if len(repos) == 1:
            log.warning("%s: %s", repos[0], exc)
            return {}, list(repos)
        log.warning("paczka GraphQL nie powiodła się (%s); ponawiam pojedynczo", exc)
    pulls: dict[str, list[dict[str, Any]]] = {}
    failed: list[str] = []
    for repo in repos:
        try:
            pulls.update(fetch_pulls([repo]))
        except FreshError as exc:
            log.warning("%s: %s", repo, exc)
            failed.append(repo)
    return pulls, failed


def _git(cwd: Path, *args: str) -> bytes:
    proc = subprocess.run(["git", *args], cwd=cwd, capture_output=True, timeout=300, check=False)
    if proc.returncode != 0:
        raise GitError(f"git {args[0]} w {cwd.name}: {proc.stderr.decode(errors='replace')[:300]}")
    return proc.stdout


def numstat_counts(numstat: str) -> tuple[int, int, int]:
    """Pliki, dodane i usunięte linie z `git diff --numstat` (pliki binarne mają `-`)."""
    rows = [line.split("\t")[:2] for line in numstat.splitlines() if line]
    added = sum(int(a) for a, _ in rows if a != "-")
    deleted = sum(int(d) for _, d in rows if d != "-")
    return len(rows), added, deleted


def build_fresh_record(
    candidate: Candidate, work_dir: Path, url: str | None = None
) -> tuple[dict[str, Any] | None, str | None]:
    """Rekord wzorca albo powód odrzucenia. Kod pobieramy płytko do katalogu `checkout`."""
    task = candidate.task
    path = work_dir / task.repo.replace("/", "__")
    if not (path / ".git").is_dir():
        path.mkdir(parents=True, exist_ok=True)
        _git(path, "init", "-q")
        _git(path, "remote", "add", "origin", url or f"https://github.com/{task.repo}.git")
    fetch_commit(path, candidate.merge_commit, 2)
    span = (task.base_commit, candidate.merge_commit)
    if numstat_counts(_git(path, "diff", "--numstat", *span).decode()) != candidate.counts:
        return None, "diff_differs_from_pull"
    patch = _git(
        path, "-c", "core.quotePath=false",
        "diff", "--no-ext-diff", "--no-textconv", "--no-color", *span,
    ).decode(errors="replace")  # fmt: skip
    full = Task(task.instance_id, task.repo, task.base_commit, patch)
    try:
        record = build_record(full, GitRepo(path), SPLIT, f"github-fresh@{MERGED_SINCE}")
    except (GoldError, UnidiffParseError) as exc:
        log.warning("%s: %s", task.instance_id, exc)
        return None, "gold_error"
    if not record["eligible"]:
        return None, record["ineligible_reason"]
    try:
        checkout(work_dir, task.repo, task.base_commit)
    except DirtyTreeError as exc:
        log.warning("%s: %s", task.instance_id, exc)
        return None, "dirty_checkout"
    return {**record, "issue": candidate.issue, "merge_commit": candidate.merge_commit}, None


def batches(items: Sequence[str], size: int) -> Iterator[Sequence[str]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def excluded_repos(cache: Path) -> set[str]:
    """Repozytoria z SWE-bench Verified i SWE-Gym, małymi literami, także pod nową nazwą.

    Projekt przeniesiony na GitHubie (np. `iterative/dvc` -> `treeverse/dvc`) wyszukiwarka
    zwraca pod nową nazwą, więc sama lista ze zbioru by go nie zatrzymała.
    """
    old = {t.repo for key in ("verified", "swegym") for t in load_tasks(fetch(PINS[key], cache))}
    return {name.lower() for repo in old for name in (repo, gh_api(f"repos/{repo}")["full_name"])}


def candidates_from(
    repo: str, pulls: Iterable[dict[str, Any]], limit: int, seed: int, reasons: Counter[str]
) -> list[Candidate]:
    """Do `limit` losowych kandydatów z repozytorium; odrzucenia dopisuje do `reasons`."""
    good = []
    for pull in pulls:
        reason = reject_reason(pull, repo, MERGED_SINCE)
        if reason:
            reasons[reason] += 1
        else:
            good.append(pull)
    random.Random(f"{seed}:{repo}").shuffle(good)
    reasons["over_repo_limit"] += max(0, len(good) - limit)
    return [to_candidate(p, repo) for p in good[:limit]]


def collect(
    repos: Sequence[str], target: int, per_repo: int, seed: int, work_dir: Path
) -> tuple[list[dict[str, Any]], dict[str, str], Counter[str], int]:
    """Przegląda repozytoria w podanej kolejności, aż uzbiera `target` zadań."""
    records: list[dict[str, Any]] = []
    statements: dict[str, str] = {}
    reasons: Counter[str] = Counter()
    scanned = 0

    def one_repo(
        found: list[Candidate],
    ) -> list[tuple[Candidate, dict[str, Any] | None, str | None]]:
        out = []
        for candidate in found:
            try:
                record, reason = build_fresh_record(candidate, work_dir)
            except (CheckoutError, GitError, subprocess.TimeoutExpired) as exc:
                log.warning("%s: %s", candidate.task.instance_id, exc)
                record, reason = None, "git_error"
            out.append((candidate, record, reason))
        return out

    with ThreadPoolExecutor(max_workers=6) as pool:
        for batch in batches(repos, 24):
            groups = list(batches(batch, 3))
            pulls: dict[str, list[dict[str, Any]]] = {}
            failed: list[str] = []
            for part, part_failed in pool.map(fetch_pulls_resilient, groups):
                pulls.update(part)
                failed.extend(part_failed)
            reasons["graphql_error"] += len(failed)
            scanned += len(batch)
            active = [r for r in batch if r in pulls]
            work = [candidates_from(r, pulls[r], per_repo, seed, reasons) for r in active]
            for results in pool.map(one_repo, work):
                for candidate, record, reason in results:
                    if record is None:
                        reasons[reason or "unknown"] += 1
                    else:
                        records.append(record)
                        statements[record["instance_id"]] = candidate.statement
            log.info("repozytoria %d/%d, zadania %d/%d", scanned, len(repos), len(records), target)
            if len(records) >= target:
                break
    return records, statements, reasons, scanned


def load_statements(path: Path = PROBLEMS_PATH, gold: Path = GOLD_PATH) -> dict[str, str]:
    """Treści zgłoszeń; odmawia, gdy one albo wzorzec różnią się od zapisanych w meta."""
    meta = json.loads(gold.with_suffix(".meta.json").read_text(encoding="utf-8"))
    raw = path.read_bytes()
    for file, data, key in (
        (path, raw, "problems_sha256"),
        (gold, gold.read_bytes(), "gold_sha256"),
    ):
        digest = hashlib.sha256(data).hexdigest()
        if digest != meta[key]:
            raise FreshError(f"{file} ma sha256 {digest}, meta oczekuje {meta[key]}")
    rows = map(json.loads, raw.splitlines())
    return {r["instance_id"]: r["problem_statement"] for r in rows}


def _jsonl(rows: Iterable[dict[str, Any]]) -> str:
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def exclude_gold_repos(paths: Sequence[Path]) -> set[str]:
    repos: set[str] = set()
    for path in paths:
        if not path.is_file():
            raise FreshError(f"{path}: plik --exclude-gold nie istnieje")
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise FreshError(f"{path}:{line_no}: niepoprawny JSON ({exc.msg})") from exc
            if not isinstance(row, dict) or not isinstance(row.get("repo"), str) or not row["repo"]:
                raise FreshError(f"{path}:{line_no}: brak pola 'repo'")
            repos.add(row["repo"].lower())
    return repos


def main(argv: Collection[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--target", type=int, default=200)
    parser.add_argument("--per-repo", type=int, default=5)
    parser.add_argument("--pages", type=int, default=4, help="strony po 100 na przedział gwiazdek")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--work-dir", type=Path, default=ROOT / "eval" / "work")
    parser.add_argument("--cache", type=Path, default=ROOT / "eval" / "cache")
    parser.add_argument("--gold-path", type=Path, default=GOLD_PATH)
    parser.add_argument("--problems-path", type=Path, default=PROBLEMS_PATH)
    parser.add_argument("--exclude-gold", type=Path, action="append", default=[])
    args = parser.parse_args(None if argv is None else list(argv))
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for path in (args.gold_path, args.problems_path):
        if path.exists():
            parser.error(f"{path} już istnieje; egzaminu nie nadpisujemy")

    try:
        extra_excluded = exclude_gold_repos(args.exclude_gold)
    except FreshError as exc:
        parser.error(str(exc))
    excluded = excluded_repos(args.cache) | extra_excluded
    repos = [r for r in list_repos(args.pages) if r.lower() not in excluded]
    random.Random(args.seed).shuffle(repos)
    records, statements, reasons, scanned = collect(
        repos, args.target, args.per_repo, args.seed, args.work_dir
    )
    records.sort(key=lambda r: r["instance_id"])
    gold = _jsonl(records)
    problems = _jsonl(
        {"instance_id": r["instance_id"], "problem_statement": statements[r["instance_id"]]}
        for r in records
    )
    meta = {
        "merged_since": MERGED_SINCE,
        "records": len(records),
        "repos": len({r["repo"] for r in records}),
        "target": args.target,
        "per_repo": args.per_repo,
        "seed": args.seed,
        "repos_listed": len(repos),
        "repos_scanned": scanned,
        "rejected": dict(reasons.most_common()),
        "gold_sha256": hashlib.sha256(gold.encode()).hexdigest(),
        "problems_sha256": hashlib.sha256(problems.encode()).hexdigest(),
    }
    if args.exclude_gold:
        meta["excluded_gold"] = [p.name for p in args.exclude_gold]
        meta["excluded_repos"] = len(excluded)
    args.problems_path.parent.mkdir(parents=True, exist_ok=True)
    args.gold_path.parent.mkdir(parents=True, exist_ok=True)
    args.problems_path.write_text(problems, encoding="utf-8")
    args.gold_path.write_text(gold, encoding="utf-8")
    args.gold_path.with_suffix(".meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    log.info("zapisano %d zadań z %d repozytoriów", len(records), meta["repos"])
    if len(records) < args.target:
        log.error("za mało zadań: %d z %d", len(records), args.target)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
