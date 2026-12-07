"""Próbka zadań wypisana obok kodu, do ręcznej oceny wzorca.

Użycie:

    uv run python -m anna_grep.harness.gold_sample --n 30 > eval/cache/gold_sample.md

Losujemy tylko z `dev-tune`, żeby ręczne oglądanie zadań nie dotykało zbioru test.
Próbka jest warstwowa: osobno bierze zadania z jednostkami `boundary`, `class` i `module`,
bo reguły D-028 dotyczą głównie ich, a nie funkcji. Wynik zawiera kod z repozytoriów,
więc zapisujemy go w `eval/cache/` (gitignore).

Oznaczenia na marginesie: `-` linia zmieniona lub usunięta, `^` kotwica dopisania
(linia przed albo po miejscu wstawienia), `|` linia w regionie, spacja: kontekst.
"""

import argparse
import json
import random
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Protocol

from anna_grep.harness.build_gold import repo_dir
from anna_grep.harness.git_repo import GitRepo


class Source(Protocol):
    def show(self, commit: str, path: str) -> bytes: ...


class RawGit:
    """Podgląd pliku z GitHuba bez klonowania repozytorium (szybka próbka)."""

    def __init__(self, repo: str) -> None:
        self.repo = repo

    def show(self, commit: str, path: str) -> bytes:
        request = urllib.request.Request(
            raw_url(self.repo, commit, path), headers={"User-Agent": "anna-grep-sample"}
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            return response.read()


CONTEXT = 3
MAX_SHOWN_LINES = 120  # dłuższe fragmenty skracamy, żeby próbka dała się przeczytać
# Kolejność pierwszeństwa: zadanie trafia do pierwszej kategorii, której jednostkę zawiera.
# `class` jest najrzadszy i najbardziej ryzykowny w D-028, więc idzie przed `boundary`.
CATEGORIES = ("class", "boundary", "module", "function-only")
CATEGORY_SHARES = {"class": 0.20, "boundary": 0.30, "module": 0.20}


def raw_url(repo: str, commit: str, path: str) -> str:
    return f"https://raw.githubusercontent.com/{repo}/{commit}/{urllib.parse.quote(path)}"


def sample_category(record: dict) -> str:
    kinds = {kind for f in record["files"] for kind in f.get("unit_kinds", {})}
    for category in CATEGORIES[:-1]:
        if category in kinds:
            return category
    return "function-only"


def select_sample(records: list[dict], n: int, seed: int = 1) -> list[dict]:
    """Warstwowa próba z `dev-tune`: pokrywa rzadkie rodzaje jednostek, jest powtarzalna."""
    if n < 0:
        raise ValueError(f"n musi być nieujemne, dostałem {n}")
    pool = [r for r in records if r["split"] == "dev-tune" and r["eligible"]]
    buckets: dict[str, list[dict]] = {category: [] for category in CATEGORIES}
    for record in sorted(pool, key=lambda r: r["instance_id"]):
        buckets[sample_category(record)].append(record)
    rng = random.Random(seed)
    for bucket in buckets.values():
        rng.shuffle(bucket)

    quotas = {category: round(n * share) for category, share in CATEGORY_SHARES.items()}
    quotas["function-only"] = n - sum(quotas.values())
    taken = {
        category: min(max(quotas.get(category, 0), 0), len(buckets[category]))
        for category in CATEGORIES
    }
    leftover = n - sum(taken.values())
    while leftover > 0:
        added = False
        for category in CATEGORIES:
            if leftover == 0:
                break
            if taken[category] < len(buckets[category]):
                taken[category] += 1
                leftover -= 1
                added = True
        if not added:
            break

    chosen = [record for category in CATEGORIES for record in buckets[category][: taken[category]]]
    if len(chosen) < n:
        available = sum(len(bucket) for bucket in buckets.values())
        raise ValueError(f"w dev-tune jest {available} eligible zadań, a potrzeba {n}")
    return sorted(chosen, key=lambda r: r["instance_id"])


def render_file(git: Source, base: str, f: dict) -> list[str]:
    source = git.show(base, f["path"]).decode("utf-8", errors="replace").split("\n")
    changed = set(f["changed_lines"])
    anchors = {a for ins in f["insertions"] for a in (ins["before"], ins["after"]) if a}
    in_region = {n for r in f["regions"] for n in range(r["start"], r["end"] + 1)}
    marked = changed | anchors
    if not marked:
        return ["(plik usunięty: wzorzec tylko na poziomie pliku)"]
    shown = sorted(
        {n for m in marked | in_region for n in range(m - CONTEXT, m + CONTEXT + 1)}
        & set(range(1, f["n_lines"] + 1))
    )
    if len(shown) > MAX_SHOWN_LINES:
        shown = sorted(
            {
                n
                for m in marked
                for n in range(max(1, m - CONTEXT), min(f["n_lines"], m + CONTEXT) + 1)
            }
        )
    out, prev = [], None
    for n in shown:
        if prev is not None and n != prev + 1:
            out.append("     ...")
        mark = "-" if n in changed else "^" if n in anchors else "|" if n in in_region else " "
        out.append(f"{mark} {n:5d}  {source[n - 1]}")
        prev = n
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold", type=Path, default=Path("eval/tasks/gold.jsonl"))
    parser.add_argument("--repos", type=Path, default=Path("eval/repos"))
    parser.add_argument("--n", type=int, default=30)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--source", choices=("local", "raw"), default="local")
    args = parser.parse_args(argv)
    with args.gold.open(encoding="utf-8") as fh:
        records = [json.loads(line) for line in fh]
    sample = select_sample(records, args.n, args.seed)
    out = ["# Próbka gold do oceny", ""]
    for r in sample:
        git: Source = (
            GitRepo(repo_dir(args.repos, r["repo"]))
            if args.source == "local"
            else RawGit(r["repo"])
        )
        out += [f"## {r['instance_id']} — kategoria: {sample_category(r)}", ""]
        for f in r["files"]:
            regions = ", ".join(f"{g['name']} ({g['start']}–{g['end']})" for g in f["regions"])
            out += [
                f"### `{f['path']}` — jednostki: {f['unit_kinds']}; regiony: {regions or 'brak'}",
                "",
                "```",
                *render_file(git, r["base_commit"], f),
                "```",
                "",
            ]
    sys.stdout.write("\n".join(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
