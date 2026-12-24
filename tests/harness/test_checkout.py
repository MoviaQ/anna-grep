import subprocess
from pathlib import Path

import pytest

from anna_grep.harness import checkout as checkout_module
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


@pytest.mark.parametrize(("failures", "ok"), [(2, True), (3, False)])
def test_shallow_race_is_retried_a_limited_number_of_times(monkeypatch, failures, ok) -> None:
    calls = []

    def flaky(cwd, *args, **kwargs):
        calls.append(args)
        if len(calls) <= failures:
            raise checkout_module.CheckoutError(f"fatal: {checkout_module.SHALLOW_RACE}")
        return ""

    monkeypatch.setattr(checkout_module, "_git", flaky)
    monkeypatch.setattr(checkout_module.time, "sleep", lambda _: None)
    if ok:
        checkout_module.fetch_commit(Path(), "a" * 40, 1)
    else:
        with pytest.raises(checkout_module.CheckoutError, match="shallow"):
            checkout_module.fetch_commit(Path(), "a" * 40, 1)
    assert len(calls) == 3


def test_other_fetch_errors_are_not_retried(monkeypatch) -> None:
    calls = []

    def broken(cwd, *args, **kwargs):
        calls.append(args)
        raise checkout_module.CheckoutError("brak sieci")

    monkeypatch.setattr(checkout_module, "_git", broken)
    with pytest.raises(checkout_module.CheckoutError, match="brak sieci"):
        checkout_module.fetch_commit(Path(), "a" * 40, 1)
    assert len(calls) == 1


def test_commit_already_on_disk_needs_no_network(tmp_path: Path, origin) -> None:
    src, _, second = origin
    tree = checkout(tmp_path / "work", "o/r", second, src.as_uri())
    (tree / "a.py").write_text("changed\n")
    src.rename(tmp_path / "gone")
    tree = checkout(tmp_path / "work", "o/r", second, src.as_uri())
    assert (tree / "a.py").read_text() == "v = 2\n"


def test_login_prompt_is_reported_as_refused_access(monkeypatch) -> None:
    def refused(cwd, *args, **kwargs):
        raise checkout_module.CheckoutError(
            "fatal: could not read Username for 'https://github.com': No such device or address"
        )

    monkeypatch.setattr(checkout_module, "_git", refused)
    with pytest.raises(checkout_module.AccessRefusedError):
        checkout_module.fetch_commit(Path(), "a" * 40, 1)
