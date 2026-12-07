"""Dostęp do sklonowanych repozytoriów bez wypakowywania plików (bez checkoutu).

Treść pliku w danym commicie czytamy prosto z historii gita (`git show`), a próbę nałożenia
patcha robimy na tymczasowym indeksie. Dzięki temu 500 zadań nie wymaga 500 kopii repo,
a klony mogą być gołe (`--bare`).
"""

import os
import re
import subprocess
import tempfile
from pathlib import Path


class GitError(Exception):
    pass


SHA_RE = re.compile(r"[0-9a-f]{40}")


def _require_sha(commit: str) -> None:
    # Pełny sha z danych SWE-bench. Odrzucamy wszystko inne, także wartości zaczynające
    # się od "-", które git potraktowałby jako opcję.
    if not SHA_RE.fullmatch(commit):
        raise GitError(f"oczekiwano pełnego sha commita (40 znaków hex), dostałem {commit!r}")


class GitRepo:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def _run(
        self, *args: str, stdin: bytes | None = None, env: dict[str, str] | None = None
    ) -> subprocess.CompletedProcess[bytes]:
        return subprocess.run(
            ["git", "-C", str(self.path), *args],
            input=stdin,
            capture_output=True,
            env=env,
            check=False,
        )

    def show(self, commit: str, path: str) -> bytes:
        """Treść pliku `path` w commicie `commit`, jako bajty (bez zgadywania kodowania)."""
        _require_sha(commit)
        result = self._run("show", f"{commit}:{path}")
        if result.returncode != 0:
            raise GitError(f"git show {commit}:{path}: {result.stderr.decode(errors='replace')}")
        return result.stdout

    def has_commit(self, commit: str) -> bool:
        """Czy commit jest w klonie. Uszkodzony klon to błąd, a nie „brak commita”."""
        _require_sha(commit)
        # `cat-file -e` zwraca ten sam kod 128 dla braku obiektu i dla braku repozytorium,
        # więc najpierw osobno sprawdzamy, że ścieżka jest repozytorium gita.
        repo_check = self._run("rev-parse", "--git-dir")
        if repo_check.returncode != 0:
            stderr = repo_check.stderr.decode(errors="replace")
            raise GitError(f"{self.path} to nie repozytorium gita: {stderr}")
        return self._run("cat-file", "-e", f"{commit}^{{commit}}").returncode == 0

    def apply_check(self, commit: str, patch: str) -> tuple[bool, str]:
        """Czy patch daje się nałożyć na `commit`. Zwraca (wynik, komunikat gita)."""
        _require_sha(commit)
        with tempfile.TemporaryDirectory() as tmp:
            # Osobny plik indeksu: nie ruszamy indeksu ani plików klonu.
            env = {**os.environ, "GIT_INDEX_FILE": str(Path(tmp) / "index")}
            read = self._run("read-tree", commit, env=env)
            if read.returncode != 0:
                raise GitError(f"git read-tree {commit}: {read.stderr.decode(errors='replace')}")
            check = self._run("apply", "--cached", "--check", "-", stdin=patch.encode(), env=env)
        return check.returncode == 0, check.stderr.decode(errors="replace").strip()
