"""Próbka zadań wypisana obok kodu, do ręcznej oceny wzorca.

Użycie:

    uv run python -m anna_grep.harness.gold_sample --n 10 > eval/cache/gold_sample.md

Losujemy tylko z `dev-tune`, żeby ręczne oglądanie zadań nie dotykało zbioru test.
Wynik zawiera kod z repozytoriów, więc zapisujemy go w `eval/cache/` (gitignore).

Oznaczenia na marginesie: `-` linia zmieniona lub usunięta, `^` kotwica dopisania
(linia przed albo po miejscu wstawienia), `|` linia w regionie, spacja: kontekst.
"""

import argparse
import json
import random
import sys
from pathlib import Path

from anna_grep.harness.build_gold import repo_dir
from anna_grep.harness.git_repo import GitRepo

CONTEXT = 3
MAX_SHOWN_LINES = 120  # dłuższe fragmenty skracamy, żeby próbka dała się przeczytać


def render_file(git: GitRepo, base: str, f: dict) -> list[str]:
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
        shown = sorted({n for m in marked for n in range(m - CONTEXT, m + CONTEXT + 1)})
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
    parser.add_argument("--n", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args(argv)
    with args.gold.open(encoding="utf-8") as fh:
        records = [json.loads(line) for line in fh]
    pool = [r for r in records if r["split"] == "dev-tune" and r["eligible"]]
    sample = random.Random(args.seed).sample(pool, args.n)
    out = ["# Próbka gold do oceny", ""]
    for r in sorted(sample, key=lambda r: r["instance_id"]):
        git = GitRepo(repo_dir(args.repos, r["repo"]))
        out += [f"## {r['instance_id']}", ""]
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
