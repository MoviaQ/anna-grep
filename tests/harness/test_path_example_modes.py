"""D-042: wybór przykładu ścieżki (bez, stały, pierwszy plik .py z katalogu głównego)."""

import re
from pathlib import Path

import pytest

from anna_grep.harness.path_example import (
    FIXED_PATH_EXAMPLE,
    PathExampleUnavailable,
    UnknownPathExampleMode,
    path_example,
    repo_path_example,
)
from anna_grep.tools import Limits, RepoTools

LIMITS = Limits(200, 50, 100, 300, 10.0, 10.0)


def _repo(tmp_path: Path, files: list[str], dirs: tuple[str, ...] = ()) -> RepoTools:
    root = tmp_path / "repo"
    root.mkdir()
    for d in dirs:
        (root / d).mkdir()
    for f in files:
        (root / f).write_text("x = 1\n")
    return RepoTools(root, LIMITS)


def test_path_example_modes(tmp_path: Path) -> None:
    tools = _repo(tmp_path, ["setup.py", "conftest.py", "README.rst"], dirs=("aaa.py", "pkg"))
    assert path_example("none", tools) is None
    assert path_example("fixed", tools) == FIXED_PATH_EXAMPLE == "src/app.py"
    # Pierwszy plik .py z listy, którą widzi model (posortowanej); katalog `aaa.py/` się nie liczy.
    assert path_example("repo", tools) == repo_path_example(tools) == "conftest.py"


def test_repo_without_root_py_file_is_refused(tmp_path: Path) -> None:
    tools = _repo(tmp_path, ["README.rst"], dirs=("pkg.py",))
    with pytest.raises(PathExampleUnavailable, match=re.escape("brak pliku .py")) as exc:
        path_example("repo", tools)
    # Komunikat trafia do pliku wyników w publicznym repo: bez lokalnej ścieżki.
    assert str(tmp_path) not in str(exc.value)


def test_unknown_mode_is_a_program_error(tmp_path: Path) -> None:
    with pytest.raises(UnknownPathExampleMode, match="nieznany wariant"):
        path_example("inny", _repo(tmp_path, ["a.py"]))
    assert not issubclass(UnknownPathExampleMode, PathExampleUnavailable)
