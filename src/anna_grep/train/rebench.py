"""Buduje i ocenia jakościowo zbiory zadań z `nebius/SWE-rebench` do GRPO."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
import re
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from unidiff.errors import UnidiffParseError

from anna_grep.harness.dataset import PINS, Task, fetch
from anna_grep.harness.git_repo import GitError, GitRepo
from anna_grep.harness.gold import MAX_SCORED_FILES, GoldError, build_record, plan_files
from anna_grep.train.common import ROOT, TrainingDataError
from anna_grep.train.rl_tasks import interleave

log = logging.getLogger("rebench")

REBENCH_DATASET = "rebench"
FRESH_GOLD_DEFAULT = ROOT / "eval" / "tasks" / "gold_fresh.jsonl"
BLOB_LINE_LINK_RE = re.compile(r"github\.com/[^/\s]+/[^/\s]+/blob/[^\s#]+#L\d+", re.IGNORECASE)
MIN_STATEMENT_CHARS = 80
DEFAULT_TRAIN_TARGET = 2000
DEFAULT_VAL_TARGET = 150
DEFAULT_MAX_PER_REPO = 10
VAL_BUFFER_MULTIPLIER = 1.4
PERMISSIVE_LICENSES = frozenset(
    {
        "3-clause bsd license",
        "academic free license 3.0",
        "apache 2.0 or bsd3",
        "apache license 2.0",
        "apache license 2.0 and mit license",
        "apache license 2.0 or mit license",
        "bsd",
        'bsd 2-clause "simplified" license',
        "bsd 2-clause license",
        "bsd 3-clause",
        'bsd 3-clause "new" or "revised" license',
        "bsd 3-clause license",
        'bsd 4-clause "original" or "old" license',
        "bsd license",
        "bsd license (3 clause)",
        "bsd-2 license",
        "bsd-2-clause",
        "bsd-2-clause plus patent license",
        "bsd-2-clause-patent",
        "bsd-3",
        "bsd-3 clause",
        "bsd-3-clause",
        "bsd3 license",
        "cc0 1.0 universal",
        "creative commons zero v1.0 universal",
        "expat license",
        "isc license",
        "mit",
        "mit license",
        "mit no attribution",
        "mit/apache-2.0 dual license",
        "mit/x consortium license",
        "modified bsd license",
        "new bsd license",
        "postgresql license",
        "revised bsd license",
        "simplified bsd 2-clause license",
        "the unlicense",
        "zope public license 2.1",
    }
)


@dataclass(frozen=True)
class ExclusionIndex:
    instance_ids: frozenset[str]
    repos: frozenset[str]
    repo_names: frozenset[str]

    def __post_init__(self) -> None:
        object.__setattr__(self, "instance_ids", frozenset(i.casefold() for i in self.instance_ids))
        object.__setattr__(self, "repos", frozenset(r.casefold() for r in self.repos))
        object.__setattr__(self, "repo_names", frozenset(n.casefold() for n in self.repo_names))


def repo_basename(repo: str) -> str:
    return repo.split("/", 1)[-1].casefold()


def build_exclusion_index(rows: Iterable[Mapping[str, Any]]) -> ExclusionIndex:
    ids: set[str] = set()
    repos: set[str] = set()
    names: set[str] = set()
    for row in rows:
        instance_id = str(row["instance_id"]).casefold()
        repo = str(row["repo"]).casefold()
        ids.add(instance_id)
        repos.add(repo)
        names.add(repo_basename(repo))
    return ExclusionIndex(
        instance_ids=frozenset(ids),
        repos=frozenset(repos),
        repo_names=frozenset(names),
    )


def load_exclusion_index(cache_dir: Path, fresh_gold_path: Path) -> ExclusionIndex:
    rows: list[dict[str, Any]] = []
    for key in ("verified", "swegym"):
        path = fetch(PINS[key], cache_dir)
        rows.extend(pq.read_table(path, columns=["instance_id", "repo"]).to_pylist())
    if not fresh_gold_path.exists():
        raise TrainingDataError(f"brak pliku fresh gold: {fresh_gold_path}")
    for line in fresh_gold_path.read_text("utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            rows.append({"instance_id": rec["instance_id"], "repo": rec["repo"]})
    if not rows:
        raise TrainingDataError("pusty indeks wykluczeń")
    return build_exclusion_index(rows)


def exclusion_reason_for_row(row: Mapping[str, Any], index: ExclusionIndex) -> str | None:
    instance_id = str(row["instance_id"]).casefold()
    repo = str(row["repo"]).casefold()
    if instance_id in index.instance_ids:
        return "excluded_instance_id"
    if repo in index.repos:
        return "excluded_repo"
    if repo_basename(repo) in index.repo_names:
        return "excluded_repo_name"
    return None


def is_permissive_license(license_name: str | None) -> bool:
    if not license_name or not license_name.strip():
        return False
    normalized = re.sub(r"\s+", " ", license_name.strip().casefold())
    return normalized in PERMISSIVE_LICENSES


def has_github_line_link(statement: str) -> bool:
    return bool(BLOB_LINE_LINK_RE.search(statement))


def _llm_scores(row: Mapping[str, Any]) -> tuple[int | None, int | None]:
    meta = row.get("meta")
    if not isinstance(meta, Mapping):
        return None, None
    llm = meta.get("llm_score")
    if not isinstance(llm, Mapping):
        return None, None
    return llm.get("issue_text_score"), llm.get("difficulty_score")


def scored_file_count(row: Mapping[str, Any]) -> int:
    task = Task(
        instance_id=str(row.get("instance_id") or ""),
        repo=str(row.get("repo") or ""),
        base_commit=str(row.get("base_commit") or ""),
        patch=str(row.get("patch") or ""),
    )
    scored, _ = plan_files(task)
    return len(scored)


def quality_reject_reason(row: Mapping[str, Any]) -> str | None:
    license_name = row.get("license_name")
    if not license_name or not str(license_name).strip():
        return "missing_license"
    if not is_permissive_license(str(license_name)):
        return "non_permissive_license"
    issue_score, difficulty_score = _llm_scores(row)
    if issue_score not in (0, 1):
        return "bad_issue_text_score"
    if difficulty_score not in (0, 1, 2, 3):
        return "bad_difficulty_score"
    statement = str(row.get("problem_statement") or "").strip()
    if len(statement) < MIN_STATEMENT_CHARS:
        return "short_statement"
    if has_github_line_link(statement):
        return "github_line_link"
    try:
        count = scored_file_count(row)
    except UnidiffParseError:
        return "bad_diff"
    if not 1 <= count <= MAX_SCORED_FILES:
        return "ineligible_file_count"
    return None


def quality_sort_key(row: Mapping[str, Any]) -> tuple[int, int, int, str]:
    issue_score, difficulty_score = _llm_scores(row)
    issue_rank = issue_score if issue_score in (0, 1) else 9
    difficulty_rank = 0 if difficulty_score in (1, 2) else 1
    stmt_len = len(str(row.get("problem_statement") or "").strip())
    len_rank = 0 if 200 <= stmt_len <= 4000 else 1
    return (issue_rank, difficulty_rank, len_rank, str(row["instance_id"]))


def select_candidate_pools(
    rows: Sequence[Mapping[str, Any]],
    index: ExclusionIndex,
    *,
    max_per_repo: int,
    val_target: int,
    val_buffer_multiplier: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], Counter[str]]:
    if max_per_repo < 1:
        raise TrainingDataError(f"max_per_repo musi być dodatnie, jest {max_per_repo}")
    reasons: Counter[str] = Counter()
    by_repo: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_ids: set[str] = set()

    for row in rows:
        instance_id = str(row["instance_id"])
        if instance_id in seen_ids:
            reasons["duplicate"] += 1
            continue
        seen_ids.add(instance_id)
        excluded = exclusion_reason_for_row(row, index)
        if excluded is not None:
            reasons[excluded] += 1
            continue
        rejected = quality_reject_reason(row)
        if rejected is not None:
            reasons[rejected] += 1
            continue
        by_repo[str(row["repo"]).casefold()].append(dict(row))

    capped_by_repo: dict[str, list[dict[str, Any]]] = {}
    for repo, items in sorted(by_repo.items()):
        items.sort(key=quality_sort_key)
        if len(items) > max_per_repo:
            reasons["over_repo_cap"] += len(items) - max_per_repo
        capped_by_repo[repo] = items[:max_per_repo]

    rng = random.Random(seed)
    eligible_val_repos = [repo for repo, items in capped_by_repo.items() if 2 <= len(items) <= 5]
    rng.shuffle(eligible_val_repos)

    val_goal = int(val_target * val_buffer_multiplier) if val_target > 0 else 0
    val_repos: set[str] = set()
    val_pool: list[dict[str, Any]] = []
    for repo in eligible_val_repos:
        if len(val_pool) >= val_goal:
            break
        val_repos.add(repo)
        val_pool.extend(capped_by_repo[repo])

    train_pool = [
        item for repo, items in capped_by_repo.items() if repo not in val_repos for item in items
    ]
    return interleave(train_pool, seed), interleave(val_pool, seed), reasons


def verify_and_build_record(
    row: Mapping[str, Any],
    split: str,
    dataset_label: str,
    *,
    timeout: int = 60,
) -> tuple[dict[str, Any] | None, str | None]:
    repo = str(row["repo"])
    commit = str(row["base_commit"])
    patch = str(row["patch"])
    instance_id = str(row["instance_id"])
    url = f"https://github.com/{repo}.git"

    with tempfile.TemporaryDirectory(prefix="rebench-") as tmp:
        tmp_path = Path(tmp)
        try:
            init = subprocess.run(
                ["git", "init", "-q", "--bare", str(tmp_path)],
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return None, "init_timeout"
        if init.returncode != 0:
            return None, "git_init_failed"
        try:
            fetch_proc = subprocess.run(
                [
                    "git",
                    "-C",
                    str(tmp_path),
                    "fetch",
                    "-q",
                    "--depth",
                    "1",
                    "--filter=blob:none",
                    url,
                    commit,
                ],
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return None, "fetch_timeout"
        if fetch_proc.returncode != 0:
            return None, "fetch_failed"
        git = GitRepo(tmp_path)
        try:
            ok, _ = git.apply_check(commit, patch)
        except GitError:
            return None, "git_error"
        if not ok:
            return None, "patch_apply_failed"
        task = Task(instance_id=instance_id, repo=repo, base_commit=commit, patch=patch)
        try:
            record = build_record(task, git, split, dataset_label)
        except (GoldError, GitError):
            return None, "build_record_failed"
    if not record.get("eligible"):
        return None, f"ineligible_{record.get('ineligible_reason') or 'unknown'}"
    return record, None


BuilderFn = Callable[[Mapping[str, Any], str, str], tuple[dict[str, Any] | None, str | None]]


def build_split(
    pool: Sequence[Mapping[str, Any]],
    *,
    target: int,
    split: str,
    dataset_label: str,
    workers: int = 8,
    builder: BuilderFn = verify_and_build_record,
) -> tuple[list[dict[str, Any]], Counter[str]]:
    records: list[dict[str, Any]] = []
    failures: Counter[str] = Counter()
    position = 0

    with ThreadPoolExecutor(max_workers=workers) as pool_exec:
        while len(records) < target and position < len(pool):
            remaining = target - len(records)
            batch_size = min(max(remaining, workers), len(pool) - position)
            batch = pool[position : position + batch_size]
            position += batch_size
            for record, reason in pool_exec.map(
                lambda row: builder(row, split, dataset_label), batch
            ):
                if record is not None:
                    records.append(record)
                    if len(records) >= target:
                        break
                elif reason is not None:
                    failures[reason] += 1
            log.info(
                "[%s] gotowe %d/%d (sprawdzone %d/%d)",
                split,
                len(records),
                target,
                position,
                len(pool),
            )
    return records, failures


def assert_disjoint(
    train_records: Sequence[Mapping[str, Any]],
    val_records: Sequence[Mapping[str, Any]],
    index: ExclusionIndex,
) -> None:
    leaks: list[str] = []
    for name, records in (("train", train_records), ("val", val_records)):
        for rec in records:
            reason = exclusion_reason_for_row(rec, index)
            if reason is not None:
                leaks.append(f"{name}:{rec['instance_id']} ({rec['repo']}): {reason}")
    train_repos = {str(r["repo"]).casefold() for r in train_records}
    val_repos = {str(r["repo"]).casefold() for r in val_records}
    shared_repos = sorted(train_repos & val_repos)
    if shared_repos:
        leaks.append(f"train_val_shared_repos: {', '.join(shared_repos)}")
    train_ids = {str(r["instance_id"]) for r in train_records}
    val_ids = {str(r["instance_id"]) for r in val_records}
    shared_ids = sorted(train_ids & val_ids)
    if shared_ids:
        leaks.append(f"train_val_shared_ids: {', '.join(shared_ids)}")
    if leaks:
        raise TrainingDataError("; ".join(leaks))


def quality_summary(
    records: Sequence[Mapping[str, Any]],
    rows_by_id: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    issue_scores: Counter[str] = Counter()
    difficulty_scores: Counter[str] = Counter()
    file_counts: Counter[int] = Counter()
    licenses: Counter[str] = Counter()
    stmt_lens: list[int] = []
    for rec in records:
        row = rows_by_id.get(str(rec["instance_id"]), {})
        issue_s, diff_s = _llm_scores(row)
        issue_scores[str(issue_s)] += 1
        difficulty_scores[str(diff_s)] += 1
        file_counts[len(rec["files"])] += 1
        licenses[str(row.get("license_name") or "unknown")] += 1
        stmt_lens.append(len(str(row.get("problem_statement") or "").strip()))
    repo_counts = Counter(str(r["repo"]) for r in records)
    return {
        "issue_text_score": dict(sorted(issue_scores.items())),
        "difficulty_score": dict(sorted(difficulty_scores.items())),
        "scored_files": dict(sorted(file_counts.items())),
        "max_tasks_per_repo": max(repo_counts.values()) if repo_counts else 0,
        "top_licenses": dict(licenses.most_common(6)),
        "statement_len_min": min(stmt_lens) if stmt_lens else 0,
        "statement_len_median": sorted(stmt_lens)[len(stmt_lens) // 2] if stmt_lens else 0,
        "statement_len_max": max(stmt_lens) if stmt_lens else 0,
    }


def _write_split(
    path: Path,
    records: Sequence[Mapping[str, Any]],
    meta: Mapping[str, Any],
) -> None:
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    partial.write_text(text, encoding="utf-8")
    partial.replace(path)
    full_meta = {**meta, "sha256": hashlib.sha256(text.encode()).hexdigest()}
    path.with_suffix(".meta.json").write_text(
        json.dumps(full_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument(
        "--train-out", type=Path, default=ROOT / "eval" / "tasks" / "rebench_train.jsonl"
    )
    parser.add_argument(
        "--val-out", type=Path, default=ROOT / "eval" / "tasks" / "rebench_val.jsonl"
    )
    parser.add_argument("--cache", type=Path, default=ROOT / "eval" / "cache")
    parser.add_argument("--fresh-gold", type=Path, default=FRESH_GOLD_DEFAULT)
    parser.add_argument("--train-target", type=int, default=DEFAULT_TRAIN_TARGET)
    parser.add_argument("--val-target", type=int, default=DEFAULT_VAL_TARGET)
    parser.add_argument("--max-per-repo", type=int, default=DEFAULT_MAX_PER_REPO)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    pin = PINS[REBENCH_DATASET]
    parquet_path = fetch(pin, args.cache)
    rows = pq.read_table(
        parquet_path,
        columns=[
            "instance_id",
            "repo",
            "base_commit",
            "patch",
            "problem_statement",
            "license_name",
            "meta",
        ],
    ).to_pylist()
    rows_by_id = {str(r["instance_id"]): r for r in rows}
    index = load_exclusion_index(args.cache, args.fresh_gold)

    train_pool, val_pool, filter_reasons = select_candidate_pools(
        rows,
        index,
        max_per_repo=args.max_per_repo,
        val_target=args.val_target,
        val_buffer_multiplier=VAL_BUFFER_MULTIPLIER,
        seed=args.seed,
    )
    log.info(
        "pule po filtrach: train=%d, val=%d, odrzucone=%s",
        len(train_pool),
        len(val_pool),
        dict(sorted(filter_reasons.items())),
    )

    val_records, val_failures = build_split(
        val_pool,
        target=args.val_target,
        split="rebench_val",
        dataset_label=pin.label,
        workers=args.workers,
    )
    if len(val_records) < args.val_target:
        raise TrainingDataError(f"rebench_val: gotowe {len(val_records)}, cel {args.val_target}")
    train_records, train_failures = build_split(
        train_pool,
        target=args.train_target,
        split="rebench_train",
        dataset_label=pin.label,
        workers=args.workers,
    )
    if len(train_records) < args.train_target:
        raise TrainingDataError(
            f"rebench_train: gotowe {len(train_records)}, cel {args.train_target}"
        )
    assert_disjoint(train_records, val_records, index)

    common_meta = {
        "dataset": pin.label,
        "dataset_key": REBENCH_DATASET,
        "train_target": args.train_target,
        "val_target": args.val_target,
        "val_buffer_multiplier": VAL_BUFFER_MULTIPLIER,
        "max_per_repo": args.max_per_repo,
        "seed": args.seed,
        "filter_rejected": dict(sorted(filter_reasons.items())),
        "no_signal_filter": "not_applied_no_rollouts",
    }
    _write_split(
        args.train_out,
        train_records,
        {
            **common_meta,
            "split": "rebench_train",
            "tasks": len(train_records),
            "repos": len({r["repo"] for r in train_records}),
            "build_rejected": dict(sorted(train_failures.items())),
            "quality": quality_summary(train_records, rows_by_id),
        },
    )
    _write_split(
        args.val_out,
        val_records,
        {
            **common_meta,
            "split": "rebench_val",
            "tasks": len(val_records),
            "repos": len({r["repo"] for r in val_records}),
            "build_rejected": dict(sorted(val_failures.items())),
            "quality": quality_summary(val_records, rows_by_id),
        },
    )
    log.info(
        "zapisano train=%d (%d repo) i val=%d (%d repo)",
        len(train_records),
        len({r["repo"] for r in train_records}),
        len(val_records),
        len({r["repo"] for r in val_records}),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
