from pathlib import Path

import pytest

from anna_grep.answer import Location
from anna_grep.baselines.rg_baseline import (
    NON_PYTHON_CONTEXT,
    extract_terms,
    run_rg_baseline,
)
from anna_grep.tools import Limits, RepoTools

LIMITS = Limits(10_000, 2000, 100_000, 500, 30.0, 30.0)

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
    assert Location("pkg/other.py", 1, 2) in result.locations
    assert all(not loc.path.startswith("tests/") for loc in result.locations)


def test_no_terms_gives_empty_answer(repo: Path) -> None:
    result = run_rg_baseline(RepoTools(repo, LIMITS), "it is broken, please fix")
    assert result.locations == [] and result.terms == []


def test_too_common_name_is_dropped_explicitly(repo: Path) -> None:
    tools = RepoTools(repo, Limits(10_000, 1, 100_000, 500, 30.0, 30.0))
    result = run_rg_baseline(tools, "`separability_matrix`")
    assert result.dropped_terms == ["separability_matrix"]
    assert result.locations == []


def test_multilang_finds_non_python_and_keeps_default_python_only(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.ts").write_text(
        "\n".join(f"const line{i} = {i};" for i in range(1, 41))
        + "\nexport function computeTotal() { return helperValue; }\n"
        + "\n".join(f"const after{i} = {i};" for i in range(1, 20))
        + "\n"
    )
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "calc.go").write_text(
        "package pkg\n\nfunc HandleInvoice() int {\n\treturn helperValue\n}\n"
    )
    (tmp_path / "Sources").mkdir()
    (tmp_path / "Sources" / "View.swift").write_text("func renderInvoice() {}\n")
    (tmp_path / "py").mkdir()
    (tmp_path / "py" / "mod.py").write_text(
        "x = 1\n\n\ndef computeTotal():\n    return 1\n\n\ndef unrelated():\n    return 2\n"
    )
    (tmp_path / "src" / "__tests__").mkdir()
    (tmp_path / "src" / "__tests__" / "app.ts").write_text("computeTotal()\n")
    (tmp_path / "src" / "app.test.ts").write_text("computeTotal()\n")
    (tmp_path / "src" / "app.spec.js").write_text("computeTotal()\n")
    (tmp_path / "pkg" / "calc_test.go").write_text("HandleInvoice()\n")
    (tmp_path / "Tests").mkdir()
    (tmp_path / "Tests" / "ViewTests.swift").write_text("renderInvoice()\n")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "guide.ts").write_text("computeTotal()\n")
    (tmp_path / "src" / "docs").mkdir()
    (tmp_path / "src" / "docs" / "nested.ts").write_text("computeTotal()\n")
    (tmp_path / "src" / "docs" / "nested.py").write_text("computeTotal()\n")
    (tmp_path / "README.md").write_text("computeTotal HandleInvoice renderInvoice\n")

    tools = RepoTools(tmp_path, LIMITS)
    query = "`computeTotal` `HandleInvoice` `renderInvoice`"

    default_result = run_rg_baseline(tools, query)
    assert [loc.path for loc in default_result.locations] == ["py/mod.py", "src/docs/nested.py"]
    assert default_result.locations[0] == Location("py/mod.py", 4, 5)

    multi_result = run_rg_baseline(tools, query, multilang=True)
    paths = [loc.path for loc in multi_result.locations]
    assert set(paths) == {"src/app.ts", "pkg/calc.go", "Sources/View.swift", "py/mod.py"}
    assert all("test" not in p.casefold() and "docs/" not in p for p in paths)
    assert multi_result.notes == []

    ts_loc = next(loc for loc in multi_result.locations if loc.path == "src/app.ts")
    assert ts_loc == Location("src/app.ts", 41 - NON_PYTHON_CONTEXT, 41 + NON_PYTHON_CONTEXT)
    go_loc = next(loc for loc in multi_result.locations if loc.path == "pkg/calc.go")
    assert go_loc == Location("pkg/calc.go", 1, 5)
    py_loc = next(loc for loc in multi_result.locations if loc.path == "py/mod.py")
    assert py_loc == Location("py/mod.py", 4, 5)


def test_multilang_merges_overlapping_windows_and_ranks_combined_weight(tmp_path: Path) -> None:
    lines = [f"let filler_{i} = {i};" for i in range(1, 101)]
    lines[19] = "export function alpha() { return rareAlpha; }"
    lines[24] = "export function beta() { return rareBeta; }"
    lines[79] = "export function gamma() { return rareAlpha; }"
    (tmp_path / "service.ts").write_text("\n".join(lines) + "\n")
    (tmp_path / "other.ts").write_text("export const x = rareAlpha;\n")

    tools = RepoTools(tmp_path, LIMITS)
    result = run_rg_baseline(tools, "`rareAlpha` `rareBeta`", multilang=True)
    service_locs = [loc for loc in result.locations if loc.path == "service.ts"]
    assert service_locs[0] == Location(
        "service.ts", 20 - NON_PYTHON_CONTEXT, 25 + NON_PYTHON_CONTEXT
    )
    assert Location("service.ts", 80 - NON_PYTHON_CONTEXT, 80 + NON_PYTHON_CONTEXT) in service_locs


def test_extract_terms_multilang_stacktrace_and_stopwords() -> None:
    text = """Crash in `const` and `interface` and `func` and `struct`
TypeError: boom
    at handle (src/server.ts:12:3)
    at async dispatch (src/router.ts:8:5)
"""
    terms = extract_terms(text, multilang=True)
    assert "handle" in terms
    assert "dispatch" in terms
    assert not {"const", "interface", "func", "struct"} & set(terms)
    assert "handle" not in extract_terms(text)
