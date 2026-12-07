import subprocess
from pathlib import Path

import pytest

from anna_grep.harness.checkout import CheckoutError, checkout


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout.strip()


@pytest.fixture
def origin(tmp_path: Path) -> tuple[Path, str, str]:
    src = tmp_path / "src"
    src.mkdir()
    _git(src, "init", "-q")
    _git(src, "config", "uploadpack.allowAnySHA1InWant", "true")
    for i in (1, 2):
        (src / "a.py").write_text(f"v = {i}\n")
        _git(src, "add", "a.py")
        _git(src, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", f"c{i}")
    first = _git(src, "rev-parse", "HEAD~1")
    second = _git(src, "rev-parse", "HEAD")
    return src, first, second


def test_checkout_switches_commits_and_cleans(tmp_path: Path, origin) -> None:
    src, first, second = origin
    url = src.as_uri()
    tree = checkout(tmp_path / "work", "o/r", second, url)
    assert (tree / "a.py").read_text() == "v = 2\n"
    (tree / "leftover.py").write_text("x\n")
    (tree / "a.py").write_text("changed\n")
    tree = checkout(tmp_path / "work", "o/r", first, url)
    assert (tree / "a.py").read_text() == "v = 1\n"
    assert not (tree / "leftover.py").exists()


@pytest.mark.parametrize(("repo", "commit"), [("o/r", "abc"), ("../x", "a" * 40)])
def test_checkout_refuses_bad_input(tmp_path: Path, repo: str, commit: str) -> None:
    with pytest.raises(CheckoutError):
        checkout(tmp_path, repo, commit)
