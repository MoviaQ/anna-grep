"""Buduje `eval/tasks/gold.jsonl` ze zbioru SWE-bench.

Użycie (z katalogu repozytorium):

    uv run python -m anna_grep.harness.build_gold --dataset verified

Program pobiera zbiór (przypięta rewizja), klonuje brakujące repozytoria do `eval/repos/`,
sprawdza, że każdy patch nakłada się na swój `base_commit`, i zapisuje jeden rekord na
zadanie. Jeśli którykolwiek patch się nie nakłada, program kończy się błędem i niczego
nie zapisuje: wzorzec zbudowany na niezgodnych danych byłby błędny.
"""

import argparse
import hashlib
import json
import logging
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from anna_grep.harness.dataset import PINS, Task, fetch, load_tasks
from anna_grep.harness.fingerprint import source_fingerprint
from anna_grep.harness.git_repo import GitError, GitRepo
from anna_grep.harness.gold import GoldError, build_record
from anna_grep.harness.split import assign_splits

log = logging.getLogger("build_gold")


def repo_dir(repos_dir: Path, repo: str) -> Path:
    return repos_dir / f"{repo.replace('/', '__')}.git"


def ensure_clone(repos_dir: Path, repo: str) -> GitRepo:
    """Pełny, goły klon (bez plików roboczych). Stare `base_commit` wymagają całej historii."""
    path = repo_dir(repos_dir, repo)
    if not path.exists():
        log.info("klonuję %s", repo)
        url = f"https://github.com/{repo}.git"
        subprocess.run(["git", "clone", "-q", "--bare", url, str(path)], check=True)
    return GitRepo(path)


def build_all(tasks: list[Task], repos_dir: Path, label: str, splits: dict[str, str]):
    repos = {repo: ensure_clone(repos_dir, repo) for repo in sorted({t.repo for t in tasks})}
    records: list[dict[str, Any]] = []
    failures: list[str] = []
    for i, task in enumerate(sorted(tasks, key=lambda t: t.instance_id), start=1):
        git = repos[task.repo]
        if not git.has_commit(task.base_commit):
            failures.append(f"{task.instance_id}: brak commita {task.base_commit} w klonie")
            continue
        ok, message = git.apply_check(task.base_commit, task.patch)
        if not ok:
            failures.append(f"{task.instance_id}: patch się nie nakłada: {message}")
            continue
        try:
            records.append(build_record(task, git, splits[task.instance_id], label))
        except GoldError as exc:
            failures.append(f"{task.instance_id}: {exc}")
            continue
        if i % 50 == 0:
            log.info("%d/%d", i, len(tasks))
    return records, failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--dataset", choices=sorted(PINS), default="verified")
    parser.add_argument("--repos", type=Path, default=Path("eval/repos"))
    parser.add_argument("--cache", type=Path, default=Path("eval/cache"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    pin = PINS[args.dataset]
    out = args.out or Path(
        f"eval/tasks/gold{'' if args.dataset == 'verified' else '_' + args.dataset}.jsonl"
    )
    tasks = load_tasks(fetch(pin, args.cache))
    if args.dataset == "verified":
        splits = assign_splits((t.repo, t.instance_id) for t in tasks)
    else:
        # Lite służy tylko do kontroli harnessu (D-027), więc nie dzielimy go.
        splits = {t.instance_id: args.dataset for t in tasks}

    args.repos.mkdir(parents=True, exist_ok=True)
    try:
        records, failures = build_all(tasks, args.repos, pin.label, splits)
    except GitError as exc:
        log.error("błąd gita: %s", exc)
        return 1
    if failures:
        log.error("%d zadań z błędem, nic nie zapisano:\n%s", len(failures), "\n".join(failures))
        return 1

    out.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(record, ensure_ascii=False, sort_keys=False) + "\n" for record in records]
    text = "".join(lines)
    _write_text(out, text)
    meta = {
        "dataset": pin.label,
        "dataset_key": args.dataset,
        "records": len(records),
        "splits": dict(sorted(Counter(r["split"] for r in records).items())),
        "fingerprint": source_fingerprint(Path(__file__).parent),
        "gold_sha256": hashlib.sha256(text.encode()).hexdigest(),
    }
    _write_text(
        out.with_suffix(".meta.json"),
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
    )
    log.info(
        "zapisano %d rekordów do %s (patch nakłada się w %d/%d)",
        len(records),
        out,
        len(records),
        len(tasks),
    )
    return 0


def _write_text(path: Path, text: str) -> None:
    """Zapis przez plik tymczasowy: przerwany proces nie zostawia niepełnego wzorca."""
    partial = path.with_name(path.name + ".part")
    partial.write_text(text, encoding="utf-8")
    partial.replace(path)


if __name__ == "__main__":
    sys.exit(main())
