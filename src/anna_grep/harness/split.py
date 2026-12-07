"""Podział zadań na dev-tune, dev-select i test (D-026).

Losowanie jest proporcjonalne do liczby zadań w repozytorium i powtarzalne: to samo
ziarno daje ten sam podział niezależnie od kolejności wejścia.
"""

import random
from collections import defaultdict
from collections.abc import Iterable
from fractions import Fraction

SPLIT_SIZES = {"dev-tune": 50, "dev-select": 100, "test": 350}
# Ziarno to data decyzji D-026. Zmiana ziarna zmienia podział, więc wymaga nowego wpisu.
SEED = 20261207


def largest_remainder(counts: dict[str, int], total: int) -> dict[str, int]:
    """Rozdziela `total` miejsc proporcjonalnie do `counts` (metoda największych reszt).

    Każdy dostaje część całkowitą swojego udziału, a pozostałe miejsca idą do największych
    reszt. Remisy rozstrzyga nazwa, żeby wynik nie zależał od kolejności słownika.
    Ułamki są dokładne (`Fraction`), bo błąd zaokrąglenia mógłby zmienić kolejność reszt.
    """
    n = sum(counts.values())
    exact = {key: Fraction(c * total, n) for key, c in counts.items()}
    quotas = {key: int(v) for key, v in exact.items()}
    leftover = total - sum(quotas.values())
    by_remainder = sorted(exact, key=lambda key: (-(exact[key] - quotas[key]), key))
    for key in by_remainder[:leftover]:
        quotas[key] += 1
    return quotas


def assign_splits(tasks: Iterable[tuple[str, str]], seed: int = SEED) -> dict[str, str]:
    """Przypisuje każdemu zadaniu (repo, instance_id) część podziału."""
    by_repo: dict[str, list[str]] = defaultdict(list)
    for repo, instance_id in tasks:
        by_repo[repo].append(instance_id)
    total = sum(len(ids) for ids in by_repo.values())
    if total != sum(SPLIT_SIZES.values()):
        raise ValueError(
            f"podział D-026 zakłada {sum(SPLIT_SIZES.values())} zadań, a dostał {total}"
        )

    counts = {repo: len(ids) for repo, ids in by_repo.items()}
    dev_quota = largest_remainder(counts, SPLIT_SIZES["dev-tune"] + SPLIT_SIZES["dev-select"])
    tune_quota = largest_remainder(dev_quota, SPLIT_SIZES["dev-tune"])

    rng = random.Random(seed)
    splits: dict[str, str] = {}
    for repo in sorted(by_repo):
        ids = sorted(by_repo[repo])
        rng.shuffle(ids)
        for i, instance_id in enumerate(ids):
            if i < tune_quota[repo]:
                splits[instance_id] = "dev-tune"
            elif i < dev_quota[repo]:
                splits[instance_id] = "dev-select"
            else:
                splits[instance_id] = "test"
    return splits
