"""Testy podziału zadań (D-026)."""

import random
from collections import Counter

from anna_grep.harness.split import SPLIT_SIZES, assign_splits, largest_remainder

REPO_SIZES = {
    "django": 231,
    "sympy": 75,
    "sphinx": 44,
    "mpl": 34,
    "skl": 32,
    "astropy": 22,
    "xarray": 22,
    "pytest": 19,
    "pylint": 10,
    "requests": 8,
    "seaborn": 2,
    "flask": 1,
}


def _tasks():
    return [(repo, f"{repo}-{i}") for repo, n in REPO_SIZES.items() for i in range(n)]


def test_largest_remainder_sums_to_total_and_breaks_ties_by_name():
    quotas = largest_remainder({"a": 1, "b": 1, "c": 1}, 2)
    assert sum(quotas.values()) == 2
    assert quotas == {"a": 1, "b": 1, "c": 0}


def test_split_sizes_and_proportions():
    splits = assign_splits(_tasks(), seed=1)
    assert Counter(splits.values()) == Counter(SPLIT_SIZES)
    by_repo = Counter((iid.rsplit("-", 1)[0], s) for iid, s in splits.items())
    # django ma 46,2% zadań, więc dostaje 46,2% ± 1 zadanie w każdej części.
    for split, size in SPLIT_SIZES.items():
        assert abs(by_repo[("django", split)] - size * 231 / 500) < 1.0 + 1e-9


def test_split_is_reproducible_and_independent_of_input_order():
    tasks = _tasks()
    shuffled = tasks[:]
    random.Random(7).shuffle(shuffled)
    assert assign_splits(tasks, seed=1) == assign_splits(shuffled, seed=1)


def test_different_seed_gives_different_split():
    assert assign_splits(_tasks(), seed=1) != assign_splits(_tasks(), seed=2)
