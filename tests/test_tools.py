import os
import re
from pathlib import Path

import pytest

from anna_grep.tools import Limits, RepoTools, ToolError

LIMITS = Limits(
    max_read_lines=50,
    max_grep_matches=50,
    max_glob_results=50,
    max_line_chars=200,
    grep_timeout_s=10.0,
    glob_timeout_s=10.0,
)


@pytest.fixture
def layout(tmp_path: Path) -> tuple[Path, Path]:
    """Repozytorium z typowymi pułapkami i sekret obok niego, poza repozytorium."""
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("TOKEN=abc123\n")

    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "mod.py").write_text("def foo():\n    return 1\n\n\ndef bar():\n    return 2\n")
    (repo / "README.md").write_text("hello\n")
    (repo / ".git").mkdir()
    (repo / ".git" / "config").write_text("[core]\nTOKEN=gitsecret\n")
    (repo / "bin.dat").write_bytes(b"\x00\x01\x02")
    (repo / "latin1.txt").write_bytes("zażółć".encode("latin-1", errors="replace"))
    (repo / "empty.py").write_text("")
    os.symlink(outside / "secret.txt", repo / "link_file")
    os.symlink(outside, repo / "link_dir")
    os.symlink(repo / "pkg" / "mod.py", repo / "inner_link.py")
    os.symlink(repo / "loop_a", repo / "loop_b")
    os.symlink(repo / "loop_b", repo / "loop_a")
    return repo, outside


@pytest.fixture
def tools(layout: tuple[Path, Path]) -> RepoTools:
    return RepoTools(layout[0], LIMITS)


# --- ucieczki z repozytorium: każda musi być zablokowana przez program ---------------------

ESCAPES = [
    "../outside/secret.txt",
    "pkg/../../outside/secret.txt",
    "link_file",
    "link_dir/secret.txt",
    ".git/config",
    "loop_a",
    "no_such_file",
]


@pytest.mark.parametrize("path", ESCAPES)
def test_read_refuses_escape(tools: RepoTools, path: str) -> None:
    with pytest.raises(ToolError):
        tools.read(path)


def test_read_refuses_absolute_path(tools: RepoTools, layout: tuple[Path, Path]) -> None:
    with pytest.raises(ToolError, match="względna"):
        tools.read(str(layout[1] / "secret.txt"))


@pytest.mark.parametrize("path", ["/", "/pkg"])
def test_absolute_path_error_points_to_root(tools: RepoTools, path: str) -> None:
    # D-038: "/" nie jest po cichu katalogiem głównym; komunikat podpowiada `.`.
    with pytest.raises(ToolError, match=re.escape("katalog główny to `.`")):
        tools.grep("x", path)


def test_read_refuses_nul(tools: RepoTools) -> None:
    with pytest.raises(ToolError, match="NUL"):
        tools.read("pkg/mod.py\x00")


@pytest.mark.parametrize("path", ESCAPES[:5])
def test_grep_refuses_escape_path(tools: RepoTools, path: str) -> None:
    with pytest.raises(ToolError):
        tools.grep("TOKEN", path)


def test_grep_does_not_follow_symlinks_or_read_git(tools: RepoTools) -> None:
    result = tools.grep("TOKEN")
    assert result.text == ""


def test_grep_pattern_that_looks_like_a_flag_is_a_pattern(tools: RepoTools) -> None:
    # `--files` jako wzorzec nie może zmienić trybu ripgrepa.
    assert tools.grep("--files").text == ""


def test_grep_ignores_user_ripgrep_config(
    tools: RepoTools, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = tmp_path / "rgrc"
    # `--replace` zmieniłby treść trafień; bez `--no-config` model dostałby przekłamany wynik.
    cfg.write_text("--replace=PODMIENIONE\n")
    monkeypatch.setenv("RIPGREP_CONFIG_PATH", str(cfg))
    assert tools.grep("hello").text == "README.md:1:hello"


def test_missing_ripgrep_is_reported_as_tool_error(
    tools: RepoTools, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bez `rg` w PATH użytkownik ma dostać czytelny komunikat, a nie FileNotFoundError.
    monkeypatch.setattr("anna_grep.tools.shutil.which", lambda _name: None)
    with pytest.raises(ToolError, match="ripgrep"):
        tools.grep("hello")


def test_glob_does_not_list_outside_or_git(tools: RepoTools) -> None:
    result = tools.glob("**/*")
    listed = result.text.splitlines()
    assert "pkg/mod.py" in listed
    assert "inner_link.py" in listed  # dowiązanie wewnątrz repozytorium jest dozwolone
    assert not any("secret" in line or line.startswith(".git") for line in listed[:-1])
    assert "link_file" not in listed
    assert listed[-1].startswith("[pominięto ")


@pytest.mark.parametrize("pattern", ["../*", "/etc/*", "pkg/../../*"])
def test_glob_refuses_escaping_patterns(tools: RepoTools, pattern: str) -> None:
    with pytest.raises(ToolError):
        tools.glob(pattern)


@pytest.mark.parametrize("pattern", [".", "./", "./.", "a**b/*.py"])
def test_glob_refuses_patterns_pathlib_cannot_take(tools: RepoTools, pattern: str) -> None:
    # Python 3.12 rzuca na nich IndexError/AttributeError/ValueError; model ma dostać
    # czytelny błąd narzędzia, a nie wywrócić cały przebieg (awaria konkursu D-023).
    with pytest.raises(ToolError, match="wzorzec"):
        tools.glob(pattern)


def test_glob_respects_gitignore_and_skips_heavy_dirs(
    tools: RepoTools, layout: tuple[Path, Path]
) -> None:
    repo = layout[0]
    (repo / ".gitignore").write_text("ignored.py\nignored_dir/\n", encoding="utf-8")
    (repo / "ignored.py").write_text("x\n", encoding="utf-8")
    (repo / "ignored_dir").mkdir()
    (repo / "ignored_dir" / "nested.py").write_text("x\n", encoding="utf-8")
    for heavy in (".venv", "node_modules"):
        (repo / heavy).mkdir()
        (repo / heavy / "heavy.py").write_text("x\n", encoding="utf-8")
    (repo / "pkg" / "node_modules").mkdir()
    (repo / "pkg" / "node_modules" / "nested.py").write_text("x\n", encoding="utf-8")
    (repo / ".github").mkdir()
    (repo / ".github" / "ci.yml").write_text("x\n", encoding="utf-8")
    listed = tools.glob("**/*").text.splitlines()
    assert "ignored.py" not in listed
    assert "ignored_dir/nested.py" not in listed
    assert ".venv/heavy.py" not in listed
    assert "node_modules/heavy.py" not in listed
    assert "pkg/node_modules/nested.py" not in listed
    assert ".github/ci.yml" in listed
    assert ".git/config" not in listed


def test_glob_respects_gitignore_without_git_dir(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / ".gitignore").write_text("ignored.py\n", encoding="utf-8")
    (repo / "ignored.py").write_text("x\n", encoding="utf-8")
    (repo / "kept.py").write_text("x\n", encoding="utf-8")
    result = RepoTools(repo, LIMITS).glob("**/*.py")
    assert result.text == "kept.py"


def test_glob_matches_pathlib_semantics(tools: RepoTools, layout: tuple[Path, Path]) -> None:
    repo = layout[0]
    (repo / "pkg" / "nested").mkdir()
    (repo / "pkg" / "nested" / "deep.py").write_text("x\n", encoding="utf-8")
    (repo / "other.md").write_text("x\n", encoding="utf-8")
    (repo / "pkg" / "nested" / "inside.md").write_text("x\n", encoding="utf-8")
    assert tools.glob("*.md").text.splitlines() == ["README.md", "other.md"]
    assert tools.glob("pkg/**/*.py").text.splitlines() == ["pkg/mod.py", "pkg/nested/deep.py"]
    assert tools.glob("**/deep.py").text == "pkg/nested/deep.py"
    # W pathlib 3.12 `**` i ukośnik na końcu pasują tylko katalogi, nie pliki.
    assert tools.glob("**").text == ""
    assert tools.glob("pkg/**").text == ""
    assert tools.glob("pkg/*/").text == ""
    assert tools.glob("*.py/").text == ""


def test_glob_symlinks_respect_ignore_and_are_found_in_symlink_only_dir(
    tools: RepoTools, layout: tuple[Path, Path]
) -> None:
    repo, outside = layout
    (repo / ".gitignore").write_text("secret.env\n*.log\n", encoding="utf-8")
    os.symlink(repo / "README.md", repo / "secret.env")
    os.symlink(repo / "README.md", repo / "link.log")
    os.symlink(repo / "README.md", repo / "node_modules")
    (repo / "only").mkdir()
    os.symlink(repo / "pkg" / "mod.py", repo / "only" / "alias.py")
    os.symlink(outside / "secret.txt", repo / "only" / "evil.py")
    listed = tools.glob("**/*").text.splitlines()
    assert "secret.env" not in listed
    assert "link.log" not in listed
    assert "node_modules" not in listed
    assert "only/alias.py" in listed
    assert not any("evil.py" in line for line in listed[:-1])
    assert listed[-1].startswith("[pominięto ")
    only = tools.glob("only/*.py")
    assert only.text.splitlines()[0] == "only/alias.py"
    assert only.text.splitlines()[-1].startswith("[pominięto 1 ")


def test_glob_handles_huge_depth_without_recursion_error(tools: RepoTools) -> None:
    result = tools.glob("**/" * 1100 + "*.py")
    assert "pkg/mod.py" in result.text.splitlines()


def test_glob_caps_ignore_file_size(
    tools: RepoTools, layout: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("anna_grep.tools._MAX_IGNORE_BYTES", 10)
    (layout[0] / ".gitignore").write_text("x" * 20 + "\n", encoding="utf-8")
    with pytest.raises(ToolError, match="za duży"):
        tools.glob("**/*")


def test_glob_prunes_directories_outside_pattern(
    tools: RepoTools, layout: tuple[Path, Path]
) -> None:
    other = layout[0] / "other"
    other.mkdir()
    (other / ".gitignore").write_bytes(b"\xff\xfe\n")
    assert "README.md" in tools.glob("README.md").text.splitlines()
    assert "pkg/mod.py" in tools.glob("pkg/*.py").text.splitlines()


def test_glob_respects_ignore_rgignore_and_skips_fifo(
    tools: RepoTools, layout: tuple[Path, Path]
) -> None:
    repo = layout[0]
    (repo / ".ignore").write_text("from_dot_ignore.py\n", encoding="utf-8")
    (repo / ".rgignore").write_text("from_rgignore.py\n", encoding="utf-8")
    (repo / "from_dot_ignore.py").write_text("x\n", encoding="utf-8")
    (repo / "from_rgignore.py").write_text("x\n", encoding="utf-8")
    os.mkfifo(repo / "pipe.py")
    listed = tools.glob("*.py").text.splitlines()
    assert "from_dot_ignore.py" not in listed
    assert "from_rgignore.py" not in listed
    assert "pipe.py" not in listed
    assert "empty.py" in listed


def test_glob_and_read_skip_git_dir_case_insensitively(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / ".GIT").mkdir(parents=True)
    (repo / ".GIT" / "config").write_text("[core]\n", encoding="utf-8")
    (repo / "ok.py").write_text("x\n", encoding="utf-8")
    repo_tools = RepoTools(repo, LIMITS)
    assert repo_tools.glob("**/*").text == "ok.py"
    with pytest.raises(ToolError):
        repo_tools.read(".GIT/config")


def test_glob_does_not_read_parent_gitignore(tmp_path: Path) -> None:
    parent = tmp_path / "parent"
    repo = parent / "repo"
    repo.mkdir(parents=True)
    (parent / ".gitignore").write_text("sub/hidden.py\n", encoding="utf-8")
    (repo / "sub").mkdir()
    (repo / "sub" / "hidden.py").write_text("x\n", encoding="utf-8")
    (repo / "sub" / "kept.py").write_text("x\n", encoding="utf-8")
    repo_tools = RepoTools(repo, LIMITS)
    assert repo_tools.glob("**/*.py").text.splitlines() == ["sub/hidden.py", "sub/kept.py"]


def test_glob_empty_repository_has_no_error(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    result = RepoTools(repo, LIMITS).glob("**/*")
    assert result.text == "" and not result.truncated and result.omitted == 0


def test_glob_does_not_require_ripgrep(tools: RepoTools, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("anna_grep.tools.shutil.which", lambda _name: None)
    assert "pkg/mod.py" in tools.glob("**/*.py").text.splitlines()


def test_glob_timeout_is_reported(tools: RepoTools, monkeypatch: pytest.MonkeyPatch) -> None:
    now = iter([0.0, 100.0])
    monkeypatch.setattr("anna_grep.tools.time.monotonic", lambda: next(now, 100.0))
    with pytest.raises(ToolError, match="glob przekroczył limit czasu"):
        tools.glob("**/*")


def test_glob_refuses_non_utf8_or_outside_ignore_file(
    tools: RepoTools, layout: tuple[Path, Path]
) -> None:
    repo, outside = layout
    (repo / ".gitignore").write_bytes(b"foo\xff\n")
    with pytest.raises(ToolError, match="UTF-8"):
        tools.glob("**/*")
    (outside / "ignore").write_text("pkg/mod.py\n", encoding="utf-8")
    (repo / ".gitignore").unlink()
    os.symlink(outside / "ignore", repo / ".gitignore")
    with pytest.raises(ToolError, match="poza repozytorium"):
        tools.glob("**/*")


def test_glob_ignores_escaped_names_consistently(
    tools: RepoTools, layout: tuple[Path, Path]
) -> None:
    repo = layout[0]
    (repo / ".gitignore").write_text("\\#hash.txt\n\\!bang.txt\ntrail\\ \n", encoding="utf-8")
    (repo / "#hash.txt").write_text("x\n", encoding="utf-8")
    os.symlink(repo / "README.md", repo / "!bang.txt")
    (repo / "trail ").write_text("x\n", encoding="utf-8")
    listed = tools.glob("**/*").text.splitlines()
    assert "#hash.txt" not in listed
    assert "!bang.txt" not in listed
    assert "trail " not in listed


def test_root_must_exist(tmp_path: Path) -> None:
    with pytest.raises(ToolError, match="nie można rozwiązać korzenia"):
        RepoTools(tmp_path / "missing", LIMITS)


# --- zwykłe działanie -------------------------------------------------------------------


def test_read_numbers_lines(tools: RepoTools) -> None:
    result = tools.read("pkg/mod.py", 5, 6)
    assert result.text == "5: def bar():\n6:     return 2"
    assert not result.truncated


def test_read_via_inner_symlink(tools: RepoTools) -> None:
    assert tools.read("inner_link.py", 1, 1).text == "1: def foo():"


def test_read_range_errors_are_refused_not_clamped(tools: RepoTools) -> None:
    with pytest.raises(ToolError, match="poza plikiem"):
        tools.read("pkg/mod.py", 1, 99)
    with pytest.raises(ToolError, match="poza plikiem"):
        tools.read("pkg/mod.py", 99)
    with pytest.raises(ToolError, match=">="):
        tools.read("pkg/mod.py", 0)
    with pytest.raises(ToolError, match="całkowitą"):
        tools.read("pkg/mod.py", True)


def test_read_refuses_binary_and_non_utf8(tools: RepoTools) -> None:
    with pytest.raises(ToolError, match="binarny"):
        tools.read("bin.dat")
    with pytest.raises(ToolError, match="UTF-8"):
        tools.read("latin1.txt")


def test_read_empty_file(tools: RepoTools) -> None:
    assert tools.read("empty.py").text == ""


def test_read_truncation_is_explicit(layout: tuple[Path, Path]) -> None:
    repo = layout[0]
    (repo / "long.py").write_text("".join(f"x{i}\n" for i in range(1, 11)))
    small = RepoTools(repo, Limits(3, 2, 2, 5, 10.0, 10.0))
    result = small.read("long.py")
    assert result.text == "1: x1\n2: x2\n3: x3"
    assert result.truncated and result.omitted == 7


def test_long_lines_are_clipped_with_marker(layout: tuple[Path, Path]) -> None:
    repo = layout[0]
    (repo / "wide.py").write_text("a" * 12 + "\n")
    small = RepoTools(repo, Limits(3, 2, 2, 5, 10.0, 10.0))
    assert small.read("wide.py").text == "1: aaaaa… [+7 znaków]"


def test_grep_finds_and_truncates(layout: tuple[Path, Path]) -> None:
    small = RepoTools(layout[0], Limits(3, 1, 2, 200, 10.0, 10.0))
    result = small.grep("return")
    assert result.text == "pkg/mod.py:2:    return 1"
    assert result.truncated and result.omitted >= 1


def test_grep_invalid_regex_is_reported(tools: RepoTools) -> None:
    with pytest.raises(ToolError, match="grep"):
        tools.grep("(")


def test_glob_truncation(layout: tuple[Path, Path]) -> None:
    small = RepoTools(layout[0], Limits(3, 2, 1, 200, 10.0, 10.0))
    result = small.glob("*.md")
    assert result.text == "README.md"
    assert not result.truncated
    result = small.glob("**/*.py")
    assert result.truncated and result.omitted >= 1


def test_limits_reject_non_positive() -> None:
    with pytest.raises(ValueError, match="max_read_lines musi być >= 1"):
        Limits(0, 1, 1, 1, 1.0, 1.0)


def test_line_numbers_match_git_with_form_feed_and_crlf(layout: tuple[Path, Path]) -> None:
    # Git, rg i gold liczą linie tylko po "\n". `str.splitlines()` dzieli też na \f i \u2028,
    # co przesuwa numerację względem wzorca.
    repo = layout[0]
    (repo / "ff.py").write_bytes(b"a = 1\n\x0c\ndef f():\r\n    s = '\xe2\x80\xa8'\n    return 2\n")
    tools = RepoTools(repo, LIMITS)
    assert len(tools.read_lines("ff.py")) == 5
    assert tools.read("ff.py", 5, 5).text == "5:     return 2"
    assert tools.read("ff.py", 3, 3).text == "3: def f():"
    assert tools.grep("s = ").text == "ff.py:4:    s = '\u2028'"  # jedno trafienie, nie dwa


def test_grep_file_glob_narrows_files(tools: RepoTools) -> None:
    assert tools.grep("hello", file_glob="*.py").text == ""
    assert tools.grep("hello", file_glob="*.md").text == "README.md:1:hello"
    for bad in ("", "../*.py", "!*.py"):
        with pytest.raises(ToolError, match="filtr"):
            tools.grep("hello", file_glob=bad)


def test_top_level_lists_entries_safely(tools: RepoTools) -> None:
    listing = tools.top_level().split("\n")
    assert "pkg/" in listing and "README.md" in listing and "inner_link.py" in listing
    assert not any(e.startswith((".git", "link_file", "link_dir", "loop_")) for e in listing)
    assert listing[-1] == "[pominięto 4 dowiązań poza repozytorium lub zepsutych]"


def test_limits_reject_bool_float_and_nan() -> None:
    with pytest.raises(ValueError, match="max_read_lines"):
        Limits(True, 10, 10, 10, 1.0, 1.0)
    with pytest.raises(ValueError, match="glob_timeout_s"):
        Limits(10, 10, 10, 10, 1.0, 0.0)
    with pytest.raises(ValueError, match="glob_timeout_s"):
        Limits(10, 10, 10, 10, 1.0, True)
    with pytest.raises(ValueError, match="max_grep_matches"):
        Limits(10, 1.5, 10, 10, 1.0, 1.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="grep_timeout_s"):
        Limits(10, 10, 10, 10, float("nan"), 10.0)
    with pytest.raises(ValueError, match="grep_timeout_s"):
        Limits(10, 10, 10, 10, True, True)
    with pytest.raises(ValueError, match="grep_timeout_s"):
        Limits(10, 10, 10, 10, 10**400, 10**400)  # type: ignore[arg-type]


def test_tools_wrap_oserror(
    tools: RepoTools, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(ToolError, match="nie można rozwiązać korzenia"):
        RepoTools(tmp_path / "missing", LIMITS)

    def _deny_iterdir(self: Path):
        raise PermissionError("denied")

    monkeypatch.setattr(Path, "iterdir", _deny_iterdir)
    with pytest.raises(ToolError, match="nie można odczytać katalogu"):
        tools.top_level()
    monkeypatch.undo()

    def _deny_run(*args: object, **kwargs: object):
        raise PermissionError("denied")

    monkeypatch.setattr("anna_grep.tools.subprocess.run", _deny_run)
    with pytest.raises(ToolError, match="nie można uruchomić grep"):
        tools.grep("hello")


def test_grep_on_file_uses_safe_read_and_does_not_follow_swapped_symlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    secret = tmp_path / "secret.txt"
    secret.write_text("TOP_SECRET\n", encoding="utf-8")
    target = repo / "app.py"
    target.write_text("hello\n", encoding="utf-8")
    t = RepoTools(repo, LIMITS)
    assert t.grep("hello", "app.py").text == "app.py:1:hello"

    orig_resolve = RepoTools.resolve
    swapped = False

    def _swap_once(self: RepoTools, rel_path: str) -> Path:
        nonlocal swapped
        resolved = orig_resolve(self, rel_path)
        if not swapped and rel_path == "app.py":
            swapped = True
            resolved.unlink()
            resolved.symlink_to(secret)
        return resolved

    monkeypatch.setattr(RepoTools, "resolve", _swap_once)
    with pytest.raises(ToolError):
        t.grep("TOP_SECRET", "app.py")


def test_read_lines_wraps_oserror_and_blocks_toctou_symlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    secret = tmp_path / "secret.txt"
    secret.write_text("TOP_SECRET\n", encoding="utf-8")
    target = repo / "app.py"
    target.write_text("hello\n", encoding="utf-8")
    t = RepoTools(repo, LIMITS)

    assert t.read("app.py").resolved_path == "app.py"

    # Brak uprawnień (OSError) musi zamienić się w ToolError, nie uciec jako PermissionError.
    real_open = os.open

    def _deny_open(path: os.PathLike[str] | str, flags: int, *args: object, **kwargs: object):
        raise PermissionError(13, "Permission denied", str(path))

    monkeypatch.setattr(os, "open", _deny_open)
    with pytest.raises(ToolError, match="nie można odczytać pliku"):
        t.read_lines("app.py")
    monkeypatch.setattr(os, "open", real_open)

    # Podmiana pliku na symlink tuż po `resolve()` musi zostać zablokowana przez O_NOFOLLOW.
    orig_resolve = RepoTools.resolve

    def _swap_after_resolve(self: RepoTools, rel_path: str) -> Path:
        resolved = orig_resolve(self, rel_path)
        resolved.unlink()
        resolved.symlink_to(secret)
        return resolved

    monkeypatch.setattr(RepoTools, "resolve", _swap_after_resolve)
    with pytest.raises(ToolError, match=r"to nie jest plik|nie można odczytać pliku"):
        t.read_lines("app.py")


# --- AG-012: podpowiedź przy nieistniejącej ścieżce --------------------------------------


@pytest.fixture
def hint_repo(tmp_path: Path) -> Path:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "helpers.py").write_text("")
    repo = tmp_path / "repo"
    for name in ("src/pkg", "docs", ".git", "build", "node_modules"):
        (repo / name).mkdir(parents=True)
    for name in (
        "src/pkg/helpers.py",
        "src/pkg/helper.py",
        "src/pkg/core.py",
        "docs/helpers.md",
        ".git/helpers.py",
        "build/helpers.py",
        "node_modules/helpers.py",
    ):
        (repo / name).write_text("x = 1\n")
    (repo / ".gitignore").write_text("build/\n")
    os.symlink(outside / "helpers.py", repo / "helpers_link.py")
    return repo


def _missing_message(tools: RepoTools, path: str) -> str:
    with pytest.raises(ToolError) as info:
        tools.resolve(path)
    return str(info.value)


def test_path_hints_off_by_default(hint_repo: Path) -> None:
    message = _missing_message(RepoTools(hint_repo, LIMITS), "pkg/helpers.py")
    assert message == "nie ma takiej ścieżki: pkg/helpers.py"


def test_path_hints_suggest_up_to_three_closest_repo_files(hint_repo: Path) -> None:
    tools = RepoTools(hint_repo, LIMITS, path_hints=True)
    assert _missing_message(tools, "pkg/helpers.py") == (
        "nie ma takiej ścieżki: pkg/helpers.py (najbliższe istniejące pliki: "
        "src/pkg/helpers.py, src/pkg/helper.py, docs/helpers.md)"
    )


def test_path_hints_skip_unrelated_names(hint_repo: Path) -> None:
    tools = RepoTools(hint_repo, LIMITS, path_hints=True)
    assert _missing_message(tools, "zzz/qqqqqqqq") == "nie ma takiej ścieżki: zzz/qqqqqqqq"


@pytest.mark.parametrize("call", ["read", "grep"])
def test_path_hints_reach_the_tools(hint_repo: Path, call: str) -> None:
    tools = RepoTools(hint_repo, LIMITS, path_hints=True)
    with pytest.raises(ToolError, match=r"src/pkg/core\.py"):
        if call == "read":
            tools.read("core.py")
        else:
            tools.grep("x", "core.py")


def test_path_hints_failure_keeps_the_original_error(hint_repo: Path) -> None:
    (hint_repo / ".gitignore").write_bytes(b"\xff\n")
    message = _missing_message(RepoTools(hint_repo, LIMITS, path_hints=True), "core.py")
    assert message.startswith("nie ma takiej ścieżki: core.py (podpowiedź niedostępna: ")
    assert ".gitignore" in message


def test_path_hints_not_computed_for_broken_links_in_glob(
    hint_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    os.symlink(hint_repo / "nowhere", hint_repo / "broken")

    def _fail(self: RepoTools, rel_path: str) -> str:
        raise AssertionError(rel_path)

    monkeypatch.setattr(RepoTools, "_path_hint", _fail)
    result = RepoTools(hint_repo, LIMITS, path_hints=True).glob("**/*")
    assert "pominięto" in result.text


@pytest.mark.parametrize("ignore_file", [".gitignore", ".ignore", "src/.rgignore"])
def test_path_hints_not_computed_for_broken_ignore_file(hint_repo: Path, ignore_file: str) -> None:
    (hint_repo / ignore_file).unlink(missing_ok=True)
    os.symlink(hint_repo / "nowhere", hint_repo / ignore_file)
    tools = RepoTools(hint_repo, LIMITS, path_hints=True)

    message = _missing_message(tools, "core.py")

    assert message == (
        "nie ma takiej ścieżki: core.py "
        f"(podpowiedź niedostępna: nie ma takiej ścieżki: {ignore_file})"
    )


def test_path_hints_deadline_covers_candidate_resolution(
    hint_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = [0.0]
    monkeypatch.setattr("anna_grep.tools.time.monotonic", lambda: clock[0])
    resolved: list[str] = []
    orig = RepoTools._resolve

    def _slow(self: RepoTools, rel_path: str) -> Path:
        if rel_path != "pkg/helpers.py" and rel_path.endswith((".py", ".md")):
            resolved.append(rel_path)
            clock[0] += LIMITS.glob_timeout_s + 1
        return orig(self, rel_path)

    monkeypatch.setattr(RepoTools, "_resolve", _slow)
    message = _missing_message(RepoTools(hint_repo, LIMITS, path_hints=True), "pkg/helpers.py")

    assert "podpowiedź niedostępna: glob przekroczył limit czasu" in message
    assert len(resolved) == 1
