"""Dostęp do sklonowanych repozytoriów bez wypakowywania plików (bez checkoutu).

Treść pliku w danym commicie czytamy prosto z historii gita (`git show`), a próbę nałożenia
patcha robimy na tymczasowym indeksie. Dzięki temu 500 zadań nie wymaga 500 kopii repo,
a klony mogą być gołe (`--bare`).
"""

import os
import subprocess
import tempfile
from pathlib import Path


class GitError(Exception):
    pass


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
        result = self._run("show", f"{commit}:{path}")
        if result.returncode != 0:
            raise GitError(f"git show {commit}:{path}: {result.stderr.decode(errors='replace')}")
        return result.stdout

    def has_commit(self, commit: str) -> bool:
        return self._run("cat-file", "-e", f"{commit}^{{commit}}").returncode == 0

    def apply_check(self, commit: str, patch: str) -> tuple[bool, str]:
        """Czy patch daje się nałożyć na `commit`. Zwraca (wynik, komunikat gita)."""
        with tempfile.TemporaryDirectory() as tmp:
            # Osobny plik indeksu: nie ruszamy indeksu ani plików klonu.
            env = {**os.environ, "GIT_INDEX_FILE": str(Path(tmp) / "index")}
            read = self._run("read-tree", commit, env=env)
            if read.returncode != 0:
                raise GitError(f"git read-tree {commit}: {read.stderr.decode(errors='replace')}")
            check = self._run("apply", "--cached", "--check", "-", stdin=patch.encode(), env=env)
        return check.returncode == 0, check.stderr.decode(errors="replace").strip()
