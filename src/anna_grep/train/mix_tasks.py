"""Łączy pliki zadań GRPO w jeden, w losowej kolejności stałej dla danego `--seed`.

Użycie (z katalogu repozytorium):

    uv run python -m anna_grep.train.mix_tasks \\
        --tasks eval/tasks/rl_train.jsonl eval/tasks/rebench_train.jsonl \\
        --exclude eval/results/sft-v3-v5/heldout/gold.jsonl \\
        --val eval/tasks/rebench_val.jsonl --out eval/tasks/rl_mixed.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
import sys
from collections import Counter
from collections.abc import Collection, Sequence
from pathlib import Path
from typing import Any

from anna_grep.train.common import ROOT, TrainingDataError
from anna_grep.train.rl_tasks import read_jsonl
from anna_grep.train.tasks import assert_no_overlap, load_verified_index

log = logging.getLogger("mix_tasks")


def mix(
    records: Sequence[dict[str, Any]],
    excluded_ids: Collection[str],
    val_repos: Collection[str],
    seed: int,
) -> list[dict[str, Any]]:
    ids = Counter(r["instance_id"] for r in records)
    if repeated := sorted(i for i, n in ids.items() if n > 1):
        raise TrainingDataError(f"powtórzone zadania: {repeated[:5]}")
    if held_out := sorted(ids.keys() & set(excluded_ids)):
        raise TrainingDataError(f"zadania odłożone do testów: {held_out[:5]}")
    if shared := sorted({r["repo"].lower() for r in records} & {r.lower() for r in val_repos}):
        raise TrainingDataError(f"projekty wspólne z walidacją: {shared[:5]}")
    mixed = sorted(records, key=lambda r: r["instance_id"])
    random.Random(seed).shuffle(mixed)
    return mixed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--tasks", required=True, nargs="+", type=Path)
    parser.add_argument("--exclude", required=True, nargs="+", type=Path, help="gold testów")
    parser.add_argument("--val", required=True, type=Path, help="zadania walidacyjne")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cache", type=Path, default=ROOT / "eval" / "cache")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    val = read_jsonl([args.val])
    excluded = {r["instance_id"] for r in [*read_jsonl(args.exclude), *val]}
    tasks = mix(read_jsonl(args.tasks), excluded, {r["repo"] for r in val}, args.seed)
    assert_no_overlap(tasks, load_verified_index(args.cache))

    text = "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in tasks)
    args.out.write_text(text, "utf-8")
    meta = {
        "tasks": len(tasks),
        "repos": len({t["repo"] for t in tasks}),
        "datasets": dict(sorted(Counter(t["dataset"] for t in tasks).items())),
        "seed": args.seed,
        "sources": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (*args.tasks, *args.exclude, args.val)
        },
        "sha256": hashlib.sha256(text.encode()).hexdigest(),
    }
    args.out.with_suffix(".meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", "utf-8"
    )
    log.info("%s", json.dumps(meta, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
