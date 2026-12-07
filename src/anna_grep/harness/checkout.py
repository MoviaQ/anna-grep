"""Drzewo robocze repozytorium w `base_commit` zadania, potrzebne systemom w egzaminie.

Jeden katalog na repozytorium w `eval/work/` (gitignore). Każdy commit pobieramy płytko
(`--depth 1`), bez całej historii, i przełączamy drzewo na niego. Po przełączeniu sprawdzamy,
że HEAD to dokładnie żądany commit i że drzewo nie ma zmian ani plików spoza gita: system
musi widzieć repozytorium w stanie z zadania, a nie resztki poprzedniego zadania.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

_SHA = re.compile(r"[0-9a-f]{40}")


class CheckoutError(Exception):
    pass


def _git(cwd: Path, *args: str, timeout: float = 600) -> str:
    proc = subprocess.run(
        ["git", *args], cwd=cwd, capture_output=True, text=True, timeout=timeout, check=False
    )
    if proc.returncode != 0:
        raise CheckoutError(f"git {' '.join(args)} w {cwd}: {proc.stderr.strip()}")
    return proc.stdout


def checkout(work_dir: Path, repo: str, commit: str, remote_url: str | None = None) -> Path:
    """Zwraca katalog z czystym drzewem `repo` (np. `django/django`) w `commit`.

    `remote_url` zastępuje adres GitHuba (testy używają lokalnego repozytorium).
    """
    if not _SHA.fullmatch(commit):
        raise CheckoutError(f"commit musi być pełnym sha1: {commit!r}")
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo):
        raise CheckoutError(f"zła nazwa repozytorium: {repo!r}")
    path = work_dir / repo.replace("/", "__")
    if not (path / ".git").is_dir():
        path.mkdir(parents=True, exist_ok=True)
        _git(path, "init", "-q")
        _git(path, "remote", "add", "origin", remote_url or f"https://github.com/{repo}.git")
    _git(path, "fetch", "-q", "--depth", "1", "origin", commit)
    _git(path, "checkout", "-q", "--force", "--detach", commit)
    _git(path, "clean", "-q", "-ffdx")
    head = _git(path, "rev-parse", "HEAD").strip()
    if head != commit:
        raise CheckoutError(f"HEAD to {head}, oczekiwano {commit}")
    dirty = _git(path, "status", "--porcelain", "--ignored").strip()
    if dirty:
        raise CheckoutError(f"drzewo {path} nie jest czyste: {dirty[:500]}")
    return path
