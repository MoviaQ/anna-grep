"""Testy warstwowego wyboru próbki do ręcznej oceny gold."""

import pytest

from anna_grep.harness.git_repo import GitRepo
from anna_grep.harness.gold_sample import raw_url, render_file, sample_category, select_sample


def _record(instance_id: str, kinds: dict[str, int], split: str = "dev-tune") -> dict:
    return {
        "instance_id": instance_id,
        "split": split,
        "eligible": True,
        "files": [{"unit_kinds": kinds}],
    }


def _pool() -> list[dict]:
    records: list[dict] = []
    for kind, count in (("boundary", 5), ("class", 5), ("module", 5), ("function", 15)):
        records += [_record(f"{kind}-{i}", {kind: 1}) for i in range(count)]
    records.append(_record("not-eligible", {"boundary": 1}))
    records[-1]["eligible"] = False
    records.append(_record("from-test", {"boundary": 1}, split="test"))
    return records


def test_sample_category_uses_rarest_kind():
    assert sample_category(_record("a", {"boundary": 1, "function": 2})) == "boundary"
    assert sample_category(_record("b", {"class": 1, "module": 1})) == "class"
    assert sample_category(_record("c", {"class": 1, "boundary": 1})) == "class"
    assert sample_category(_record("d", {"module": 1})) == "module"
    assert sample_category(_record("e", {"function": 3})) == "function-only"


def test_select_sample_is_stratified_and_deterministic():
    first = select_sample(_pool(), 10, seed=7)
    second = select_sample(_pool(), 10, seed=7)
    assert [r["instance_id"] for r in first] == [r["instance_id"] for r in second]
    categories = [sample_category(r) for r in first]
    assert categories.count("boundary") == 3
    assert categories.count("class") == 2
    assert categories.count("module") == 2
    assert categories.count("function-only") == 3


def test_select_sample_reads_only_dev_tune_and_eligible():
    chosen = select_sample(_pool(), 10, seed=1)
    ids = {r["instance_id"] for r in chosen}
    assert "from-test" not in ids
    assert "not-eligible" not in ids
    assert all(r["split"] == "dev-tune" for r in chosen)


def test_select_sample_fails_instead_of_silently_returning_less():
    with pytest.raises(ValueError, match="potrzeba 100"):
        select_sample(_pool(), 100)
    with pytest.raises(ValueError, match="nieujemne"):
        select_sample(_pool(), -1)


def test_raw_url_quotes_path_but_keeps_directories():
    url = raw_url("django/django", "a" * 40, "django/db/models/query.py")
    assert (
        url
        == f"https://raw.githubusercontent.com/django/django/{'a' * 40}/django/db/models/query.py"
    )
    assert "a%20b.py" in raw_url("django/django", "a" * 40, "a b.py")


class _FakeGit(GitRepo):
    def __init__(self, source: bytes = b"a\nb\nc\nd\ne\n") -> None:  # nie dotykamy dysku
        self.source = source

    def show(self, commit: str, path: str) -> bytes:
        assert (commit, path) == ("a" * 40, "m.py")
        return self.source


def test_render_file_marks_changed_anchors_and_regions():
    entry = {
        "path": "m.py",
        "n_lines": 5,
        "changed_lines": [3],
        "insertions": [{"before": 2, "after": None}],
        "regions": [{"start": 1, "end": 5, "kind": "function", "name": "f"}],
    }
    lines = render_file(_FakeGit(), "a" * 40, entry)
    assert any(line.startswith("- ") and "c" in line for line in lines)
    assert any(line.startswith("^ ") and "b" in line for line in lines)
    assert any(line.startswith("| ") and "a" in line for line in lines)


def test_render_file_clamps_long_regions_to_the_file():
    source = "\n".join(f"line{i}" for i in range(1, 401)).encode() + b"\n"
    entry = {
        "path": "m.py",
        "n_lines": 400,
        "changed_lines": [200],
        "insertions": [],
        "regions": [{"start": 1, "end": 400, "kind": "function", "name": "f"}],
    }
    lines = render_file(_FakeGit(source), "a" * 40, entry)
    assert any(line.startswith("- ") and "line200" in line for line in lines)
    assert not any("line0" in line or "line401" in line for line in lines)
