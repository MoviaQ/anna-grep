"""Wybiera zadania do GRPO: rozłączne z testami i takie, na których nagroda się różni.

GRPO uczy się z różnic między próbami tego samego zadania. Gdy wszystkie próby dostają tę samą
nagrodę, krok na tym zadaniu nic nie daje, a kosztuje tyle samo. Zapisane przebiegi modelu bez
treningu (`collect`, D-047) pokazują to z góry, za darmo.

Użycie (z katalogu repozytorium):

    uv run python -m anna_grep.train.rl_tasks \\
        --gold eval/cache/train-gold-strat300.jsonl eval/cache/train-gold-strat600b.jsonl \\
        --rollouts eval/cache/rs-strat300x4.jsonl eval/cache/rs-strat600bx4.jsonl \\
        --exclude eval/results/sft-v3-v5/heldout/gold.jsonl --out eval/tasks/rl_train.jsonl

Zasady:
- zadania z `--exclude` (120 odłożonych) i z SWE-bench Verified nigdy nie wchodzą (D-005);
- próba 0 jest zachłanna (temperatura 0), więc do rozrzutu liczą się tylko próby k >= 1;
- kolejność przeplata projekty, żeby początek pliku (mały pilot) nie był z jednego projektu.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
import sys
from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Mapping, Sequence
from pathlib import Path
from statistics import fmean
from typing import Any

from anna_grep.answer import Location
from anna_grep.harness.scoring import GoldTask, gold_task_from_record
from anna_grep.train.common import ROOT, TrainingDataError
from anna_grep.train.rollout import RewardWeights, score_answer
from anna_grep.train.tasks import assert_no_overlap, load_verified_index

log = logging.getLogger("rl_tasks")


def read_jsonl(paths: Iterable[Path]) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for path in paths
        for line in path.read_text("utf-8").splitlines()
        if line.strip()
    ]


def sampled_rewards(
    rollouts: Iterable[Mapping[str, Any]], gold: Mapping[str, GoldTask], weights: RewardWeights
) -> dict[str, list[float]]:
    """Nagrody prób k >= 1 dla każdego zadania, liczone tym samym kodem co w treningu."""
    rewards: defaultdict[str, list[float]] = defaultdict(list)
    for r in rollouts:
        if r["sample"] > 0:
            locations = [Location(*item) for item in r["locations"]]
            reward, _, _ = score_answer(locations, gold[r["instance_id"]], weights)
            rewards[r["instance_id"]].append(reward)
    return dict(rewards)


def signal_stats(rewards: Mapping[str, Sequence[float]]) -> dict[str, float]:
    """Ile zadań nie daje sygnału: wszystkie próby z tą samą nagrodą."""
    if not rewards:
        raise TrainingDataError("brak przebiegów z próbami k >= 1")
    return {
        "tasks": len(rewards),
        "reward_mean": round(fmean(fmean(v) for v in rewards.values()), 4),
        "no_signal": round(fmean(not has_signal(v) for v in rewards.values()), 4),
    }


def has_signal(rewards: Sequence[float]) -> bool:
    return max(rewards) - min(rewards) > 1e-9


def interleave(records: Sequence[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    """Losowa kolejność w projekcie, potem po jednym zadaniu z każdego projektu w rundzie."""
    rng = random.Random(seed)
    by_repo: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in sorted(records, key=lambda r: r["instance_id"]):
        by_repo[record["repo"]].append(record)
    queues = [by_repo[repo] for repo in sorted(by_repo)]
    for queue in queues:
        rng.shuffle(queue)
    out: list[dict[str, Any]] = []
    while any(queues):
        round_ = [queue.pop() for queue in queues if queue]
        rng.shuffle(round_)
        out += round_
    return out


def select_tasks(
    records: Sequence[dict[str, Any]],
    rewards: Mapping[str, Sequence[float]],
    excluded: Collection[str],
    seed: int,
) -> tuple[list[dict[str, Any]], Counter[str]]:
    """Zadania do treningu i liczba odrzuceń według powodu."""
    kept: dict[str, dict[str, Any]] = {}
    reasons: Counter[str] = Counter()
    for record in records:
        instance_id = record["instance_id"]
        if instance_id in kept:
            reasons["duplicate"] += 1
        elif instance_id in excluded:
            reasons["held_out"] += 1
        elif not record["eligible"]:
            reasons["ineligible"] += 1
        elif instance_id not in rewards:
            reasons["no_rollouts"] += 1
        elif not has_signal(rewards[instance_id]):
            reasons["no_signal"] += 1
        else:
            kept[instance_id] = record
    if not kept:
        raise TrainingDataError(f"nie zostało żadne zadanie: {dict(reasons)}")
    return interleave(list(kept.values()), seed), reasons


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--gold", required=True, nargs="+", type=Path)
    parser.add_argument("--rollouts", required=True, nargs="+", type=Path)
    parser.add_argument("--exclude", required=True, nargs="+", type=Path, help="gold testów")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--file-weight", type=float, default=RewardWeights.file)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cache", type=Path, default=ROOT / "eval" / "cache")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    weights = RewardWeights(file=args.file_weight, line=1 - args.file_weight)
    records = read_jsonl(args.gold)
    gold = {r["instance_id"]: gold_task_from_record(r) for r in records if r["eligible"]}
    rewards = sampled_rewards(read_jsonl(args.rollouts), gold, weights)
    excluded = {r["instance_id"] for r in read_jsonl(args.exclude)}
    tasks, reasons = select_tasks(records, rewards, excluded, args.seed)
    assert_no_overlap(tasks, load_verified_index(args.cache))

    text = "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in tasks)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, "utf-8")
    meta = {
        "tasks": len(tasks),
        "repos": dict(sorted(Counter(t["repo"] for t in tasks).items())),
        "rejected": dict(sorted(reasons.items())),
        "signal": signal_stats(rewards),
        "reward_weights": {"file": weights.file, "line": weights.line},
        "seed": args.seed,
        "sources": [p.name for p in (*args.gold, *args.rollouts, *args.exclude)],
        "sha256": hashlib.sha256(text.encode()).hexdigest(),
    }
    args.out.with_suffix(".meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", "utf-8"
    )
    log.info("%s", json.dumps(meta, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
