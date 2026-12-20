from pathlib import Path

import pytest

from anna_grep.answer import Location
from anna_grep.baselines.rg_baseline import extract_terms, run_rg_baseline
from anna_grep.tools import Limits, RepoTools

LIMITS = Limits(10_000, 2000, 100_000, 500, 30.0)

ISSUE = """`separability_matrix` is wrong for nested CompoundModels

```python
from astropy.modeling.separable import separability_matrix
```
Traceback (most recent call last):
  File "/x/core.py", line 12, in evaluate
The word Linear and the plain word model are prose. snake_case_name too.
"""


def test_extract_terms_keeps_code_like_names_in_order() -> None:
    terms = extract_terms(ISSUE)
    assert terms[:3] == ["separability_matrix", "CompoundModels", "astropy"]
    assert {"modeling", "separable", "evaluate", "snake_case_name"} <= set(terms)
    # proza i słowa kluczowe/wbudowane odpadają
    assert not {"Linear", "model", "from", "import", "word", "File", "line"} & set(terms)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "core.py").write_text(
        "import os\n\n\ndef separability_matrix(m):\n    return _cstack(m)\n\n\n"
        "def _cstack(m):\n    return m\n"
    )
    (tmp_path / "pkg" / "other.py").write_text("X = 1\nseparability_matrix = None\n")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_core.py").write_text("def test():\n    separability_matrix(1)\n")
    return tmp_path


def test_ranks_rare_names_and_returns_functions(repo: Path) -> None:
    tools = RepoTools(repo, LIMITS)
    result = run_rg_baseline(tools, "`separability_matrix` calls `_cstack` wrongly")
    assert result.locations[0] == Location("pkg/core.py", 4, 5)
    assert Location("pkg/other.py", 1, 2) in result.locations  # poza funkcją: okno ±3
    assert all(not loc.path.startswith("tests/") for loc in result.locations)


def test_no_terms_gives_empty_answer(repo: Path) -> None:
    result = run_rg_baseline(RepoTools(repo, LIMITS), "it is broken, please fix")
    assert result.locations == [] and result.terms == []


def test_too_common_name_is_dropped_explicitly(repo: Path) -> None:
    tools = RepoTools(repo, Limits(10_000, 1, 100_000, 500, 30.0))
    result = run_rg_baseline(tools, "`separability_matrix`")
    assert result.dropped_terms == ["separability_matrix"]
    assert result.locations == []


@pytest.mark.parametrize(
    "path",
    [
        "pkg/mod.py",
        "mod.py",
        "README.md",
        "pkg/data.json",
        "docs/conf.py",
        "doc/example.py",
        "pkg/docs/helper.py",
        "tests/mod.py",
        "pkg/test/mod.py",
        "pkg/testing/mod.py",
        "pkg/test_mod.py",
        "pkg/mod_test.py",
        "pkg/conftest.py",
    ],
)
def test_exclusions_match_gold_module(path: str) -> None:
    from anna_grep import exclusions
    from anna_grep.harness import gold

    assert exclusions.TEST_DIRS == gold.TEST_DIRS
    assert exclusions.DOC_DIRS == gold.DOC_DIRS
    assert exclusions.exclusion_reason(path) == gold.exclusion_reason(path)
