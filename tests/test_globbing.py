from anna_grep.globbing import glob_matches, is_ignored, parse_ignore_text


def test_gitignore_double_star_does_not_ignore_directory_itself() -> None:
    rules = parse_ignore_text("foo/**\n!foo/keep.py\n", ())
    assert not is_ignored(("foo",), True, rules)
    assert is_ignored(("foo", "drop.py"), False, rules)
    assert not is_ignored(("foo", "keep.py"), False, rules)


def test_gitignore_escaped_class_and_trailing_space() -> None:
    rules = parse_ignore_text("[a\\-c].txt\ntrail\\ \n", ())
    assert is_ignored(("a.txt",), False, rules)
    assert is_ignored(("-.txt",), False, rules)
    assert not is_ignored(("b.txt",), False, rules)
    assert is_ignored(("trail ",), False, rules)
    assert not is_ignored(("trail",), False, rules)


def test_glob_matches_double_star_zero_or_more_segments() -> None:
    assert glob_matches(("src", "a.py"), ("src", "**", "*.py"))
    assert glob_matches(("src", "x", "a.py"), ("src", "**", "*.py"))
    assert glob_matches(("a.py",), ("**", "*.py"))
    assert not glob_matches(("a.py",), ("*.md",))


def test_gitignore_deep_pattern_does_not_recurse() -> None:
    rules = parse_ignore_text("**/" * 1100 + "a.py\n", ())
    assert is_ignored(("x", "a.py"), False, rules)
