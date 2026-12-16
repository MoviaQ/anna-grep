"""Zbieranie przebiegów modelu na zadaniach treningowych: dane dla SFT (rejection sampling).

D-045: model bazowy MiniCPM5-2B nie kończy odpowiedzi `finish`, więc GRPO nie ma
sygnału (nagroda 0). Ten moduł uruchamia normalną pętlę `run_episode` na zadaniach
treningowych, punktuje odpowiedź `score_task` i od razu dopisuje rekord z pełną
historią wiadomości. Które przebiegi nadają się na trening, rozstrzyga
`anna_grep.train.select`; tutaj zapisujemy wszystkie, żeby statystyka selekcji
miała na czym liczyć odrzucenia.

Użycie:

    uv run python -m anna_grep.train.collect --model minicpm5-2b-q4_k_s \\
        --gold eval/cache/train-gold.jsonl --samples 4 --temperature 0.8 \\
        --seed-base 0 --out eval/results/rejection-samples.jsonl

Blokada przecieku (wymóg decyzji o zbiorach): żadne zadanie z `--gold` nie może mieć
`instance_id` występującego w `eval/tasks/gold.jsonl` (SWE-bench Verified: dev-tune,
dev-select, test). Sprawdzenie idzie przed pobraniem wag i startem serwera, więc
przeciek kończy się wyjątkiem, a nie przebiegiem.

Treść zgłoszenia nie jest częścią rekordu gold (ten sam schemat co Verified), więc
`main` bierze ją z przypiętego zbioru `--problems-dataset` (domyślnie `swegym`, D-005).
Brak wpisu dla zadania to błąd danych, a nie puste zgłoszenie.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from anna_grep.agent.llama import MODELS, LlamaServerPolicy, fetch_model, llama_server
from anna_grep.agent.loop import D020, Episode, Policy, run_episode
from anna_grep.harness.checkout import checkout
from anna_grep.harness.dataset import PINS
from anna_grep.harness.run_baseline import (
    AGENT_LIMITS,
    D033_POLICY,
    D033_SERVER,
    problem_statements,
)
from anna_grep.harness.scoring import GoldTask, ScoringError, gold_task_from_record, score_task
from anna_grep.tools import Limits, RepoTools

log = logging.getLogger("collect")
ROOT = Path(__file__).resolve().parents[3]
VERIFIED_GOLD = ROOT / "eval" / "tasks" / "gold.jsonl"
TRAIN_DATASET = "swegym"  # D-005: zbiór treningowy to SWE-Gym, rozłączny z Verified

# Parametry polityki wspólne dla wszystkich prób; temperaturę i seed ustawia przebieg.
POLICY_PARAMS: dict[str, Any] = {
    key: value for key, value in D033_POLICY.items() if key not in ("temperature", "seed")
}


class TrainingDataError(Exception):
    """Plik zadań treningowych nie ma wymaganych danych; odmawiamy, nie zgadujemy."""


class LeakError(Exception):
    """Zadanie treningowe jest w SWE-bench Verified; jego przebieg byłby przeciekiem."""


@dataclass(frozen=True)
class TrainingTask:
    """Zadanie treningowe: wzorzec do punktacji i commit, na którym zgłoszenie występuje.

    Treść zgłoszenia nie jest częścią rekordu gold (ten sam schemat co Verified), więc
    `collect` dostaje ją osobno jako mapę `instance_id -> problem_statement` ze zbioru.
    """

    gold: GoldTask
    base_commit: str

    @property
    def instance_id(self) -> str:
        return self.gold.instance_id


def load_training_tasks(path: Path) -> list[TrainingTask]:
    """Zadania z pliku w formacie `gold.jsonl` (ten sam, który czyta `scoring.load_gold`).

    Rekordy niekwalifikowane (`eligible: false`) są pomijane jak w `load_gold`: wzorzec
    bez 1–5 plików nie da się punktować. Brak `base_commit` to błąd danych.
    """
    tasks: list[TrainingTask] = []
    skipped = 0
    with path.open(encoding="utf-8") as fh:
        for line_number, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise TrainingDataError(f"{path}:{line_number}: zły JSON: {exc.msg}") from None
            instance_id = record.get("instance_id")
            if not isinstance(instance_id, str) or not instance_id:
                raise TrainingDataError(f"{path}:{line_number}: brak instance_id")
            if not record.get("eligible", False):
                skipped += 1
                continue
            commit = record.get("base_commit")
            if not isinstance(commit, str) or not commit:
                raise TrainingDataError(f"{instance_id}: brak base_commit")
            try:
                gold = gold_task_from_record(record)
            except ScoringError as exc:
                raise TrainingDataError(str(exc)) from None
            tasks.append(TrainingTask(gold, commit))
    if not tasks:
        raise TrainingDataError(f"brak kwalifikowanych zadań w {path}")
    if skipped:
        log.warning("%s: pominięto %d niekwalifikowanych rekordów", path, skipped)
    return tasks


def verified_ids(path: Path = VERIFIED_GOLD) -> set[str]:
    """Wszystkie `instance_id` z pliku Verified, także rekordy niekwalifikowane."""
    if not path.exists():
        raise LeakError(f"brak pliku Verified ({path}); nie da się sprawdzić przecieku")
    ids: set[str] = set()
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                ids.add(json.loads(line)["instance_id"])
    return ids


def check_no_leak(tasks: Sequence[TrainingTask], path: Path = VERIFIED_GOLD) -> None:
    """Wyjątek, gdy któreś zadanie treningowe jest w Verified (D-026: test zamknięty)."""
    overlap = sorted({t.instance_id for t in tasks} & verified_ids(path))
    if overlap:
        raise LeakError(
            f"{len(overlap)} zadań treningowych jest w SWE-bench Verified ({path}): "
            f"{', '.join(overlap[:10])}"
        )


def _existing_pairs(path: Path) -> set[tuple[str, int]]:
    """Pary (instance_id, sample) już zapisane w pliku wyników (wznawianie)."""
    if not path.exists():
        return set()
    pairs: set[tuple[str, int]] = set()
    with path.open(encoding="utf-8") as fh:
        for line_number, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise TrainingDataError(f"{path}:{line_number}: zły JSON: {exc.msg}") from None
            try:
                pairs.add((str(record["instance_id"]), int(record["sample"])))
            except (KeyError, TypeError, ValueError) as exc:
                raise TrainingDataError(
                    f"{path}:{line_number}: brak instance_id albo sample ({exc})"
                ) from None
    return pairs


def _sample_temperature(sample: int, temperature: float) -> float:
    """Próba 0 jest deterministyczna; kolejne wymagają temperatury > 0."""
    return 0.0 if sample == 0 else temperature


def _append(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        fh.flush()


def sample_record(
    episode: Episode,
    task: TrainingTask,
    sample: int,
    seed: int,
    temperature: float,
) -> dict[str, Any]:
    """Rekord przebiegu: miary D-014, F1 z `score_task` i pełna historia wiadomości."""
    score = score_task(episode.locations, task.gold)
    return {
        "instance_id": task.instance_id,
        "sample": sample,
        "seed": seed,
        "temperature": temperature,
        "status": episode.status,
        "reason": episode.reason,
        "tool_turns": episode.tool_turns,
        "budget_violations": episode.budget_violations,
        "file_f1": score.files.f1,
        "line_f1": None if score.lines is None else score.lines.f1,
        "locations": [[x.path, x.start_line, x.end_line] for x in episode.locations],
        "rejected": episode.rejected,
        "messages": episode.messages,
    }


PolicyFor = Callable[[int, float], Policy]
CheckoutFn = Callable[[Path, str, str], Path]


def collect(
    tasks: Sequence[TrainingTask],
    statements: Mapping[str, str],
    policy_for: PolicyFor,
    work_dir: Path,
    out: Path,
    samples: int,
    temperature: float,
    seed_base: int,
    limits: Limits = AGENT_LIMITS,
    checkout_fn: CheckoutFn = checkout,
) -> dict[str, int]:
    """Przebiegi na wszystkich parach (zadanie, próba), które nie są jeszcze w `out`.

    Każdy rekord jest dopisywany i wypychany na dysk od razu, więc przerwany przebieg
    wznawia się bez powtarzania policzonych par. `policy_for(seed, temperature)` buduje
    politykę próby (`seed = seed_base + k`). Treść zgłoszenia pochodzi z `statements`;
    brak wpisu dla zadania to błąd danych. Zwraca liczbę nowych i pominiętych par.
    """
    if samples < 1:
        raise ValueError("--samples musi być >= 1")
    if samples > 1 and temperature <= 0:
        raise ValueError("przy --samples > 1 potrzebna jest temperatura > 0")
    done = _existing_pairs(out)
    new = skipped = 0
    for task in tasks:
        statement = statements.get(task.instance_id)
        if not isinstance(statement, str) or not statement.strip():
            raise TrainingDataError(
                f"{task.instance_id}: brak treści zgłoszenia w zbiorze (nie zgadujemy)"
            )
        pending = [k for k in range(samples) if (task.instance_id, k) not in done]
        skipped += samples - len(pending)
        if not pending:
            log.info("%s: wszystkie %d prób już zapisane", task.instance_id, samples)
            continue
        tree = checkout_fn(work_dir, task.gold.repo, task.base_commit)
        tools = RepoTools(tree, limits)
        for sample in pending:
            seed = seed_base + sample
            temp = _sample_temperature(sample, temperature)
            policy = policy_for(seed, temp)
            episode = run_episode(policy, tools, statement, D020)
            record = sample_record(episode, task, sample, seed, temp)
            _append(out, record)
            new += 1
            log.info(
                "%s [%d/%d] sample=%d seed=%d status=%s tury=%d file_f1=%.3f",
                task.instance_id,
                sample + 1,
                samples,
                sample,
                seed,
                record["status"],
                record["tool_turns"],
                record["file_f1"],
            )
    log.info("zapisano %s: %d nowych przebiegów, %d pominięto (już były)", out, new, skipped)
    return {"new": new, "skipped": skipped}


def llama_policies(base_url: str, model_key: str) -> PolicyFor:
    """Polityka próby przez wspólny serwer llama.cpp; seed i temperatura idą z przebiegu."""
    pin = MODELS[model_key]

    def build(seed: int, temperature: float) -> Policy:
        return LlamaServerPolicy(
            base_url=base_url,
            seed=seed,
            temperature=temperature,
            answer_prefill=pin.answer_prefill,
            **POLICY_PARAMS,
        )

    return build


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--model", required=True, choices=sorted(MODELS))
    parser.add_argument("--gold", required=True, type=Path, help="zadania treningowe (jsonl)")
    parser.add_argument("--samples", type=int, default=1, help="prób na zadanie (k = 0..K-1)")
    parser.add_argument("--temperature", type=float, default=0.8, help="temperatura prób k >= 1")
    parser.add_argument("--seed-base", type=int, default=0, help="seed próby k to S + k")
    parser.add_argument("--max-tasks", type=int, help="tylko N pierwszych zadań (test dymny)")
    parser.add_argument("--out", required=True, type=Path, help="plik wyników (jsonl)")
    parser.add_argument("--llama-server", default="llama-server", help="ścieżka do llama-server")
    parser.add_argument(
        "--llama-quantize",
        help="ścieżka do llama-quantize; potrzebna tylko modelom z własną kwantyzacją (D-037)",
    )
    parser.add_argument("--threads", type=int, help="wątki llama-server (domyślnie: wszystkie)")
    parser.add_argument(
        "--problems-dataset",
        choices=sorted(PINS),
        default=TRAIN_DATASET,
        help="zbiór z treścią zgłoszeń (klucz PINS); treningowy to `swegym` (D-005)",
    )
    parser.add_argument("--work-dir", type=Path, default=ROOT / "eval" / "work")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.samples < 1:
        parser.error("--samples musi być >= 1")
    if args.samples > 1 and args.temperature <= 0:
        parser.error("przy --samples > 1 potrzebna jest temperatura > 0")

    tasks = load_training_tasks(args.gold)
    # Przeciek sprawdzamy PRZED pobraniem wag i startem serwera.
    check_no_leak(tasks)
    if args.max_tasks:
        tasks = tasks[: args.max_tasks]
    statements = problem_statements(args.problems_dataset)

    model = fetch_model(args.model, ROOT / "eval" / "models", args.llama_quantize)
    config = replace(D033_SERVER, threads=args.threads or os.cpu_count() or 1)
    log_path = args.out.with_name(args.out.name + ".server.log")
    with llama_server(args.llama_server, model, config, log_path) as base_url:
        collect(
            tasks,
            statements,
            llama_policies(base_url, args.model),
            args.work_dir,
            args.out,
            args.samples,
            args.temperature,
            args.seed_base,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
