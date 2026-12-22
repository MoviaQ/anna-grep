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

Blokada przecieku (D-005): żadne zadanie z `--gold` nie może mieć `instance_id` ani
`repo` z przypiętego zbioru SWE-bench Verified (ta sama reguła co `train.tasks`).
Sprawdzenie idzie przed pobraniem wag i startem serwera, więc przeciek kończy się
wyjątkiem, a nie przebiegiem.

Obok wyników powstaje `<out>.meta.json` (model, serwer, polityka, commit), a każdy
rekord niesie `model`; wznowienie innym modelem do tego samego pliku jest odrzucane.

Treść zgłoszenia nie jest częścią rekordu gold (ten sam schemat co Verified), więc
`main` bierze ją z przypiętego zbioru `--problems-dataset` (domyślnie `swegym`, D-005).
Brak wpisu dla zadania to błąd danych, a nie puste zgłoszenie.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from anna_grep.agent.llama import (
    MODELS,
    PRODUCT_MODELS,
    LlamaServerPolicy,
    fetch_model,
    llama_server,
    server_version,
)
from anna_grep.agent.loop import D020, Episode, Policy, run_episode
from anna_grep.answer import Location
from anna_grep.harness.checkout import checkout
from anna_grep.harness.dataset import PINS
from anna_grep.harness.run_baseline import (
    AGENT_LIMITS,
    D033_POLICY,
    D033_SERVER,
    git_commit,
    problem_statements,
)
from anna_grep.harness.scoring import GoldTask, ScoringError, gold_task_from_record, score_task
from anna_grep.tools import Limits, RepoTools
from anna_grep.train.tasks import VerifiedIndex, assert_no_overlap, load_verified_index

log = logging.getLogger("collect")
ROOT = Path(__file__).resolve().parents[3]
TRAIN_DATASET = "swegym"  # D-005: zbiór treningowy to SWE-Gym, rozłączny z Verified

# Parametry polityki wspólne dla wszystkich prób; temperaturę i seed ustawia przebieg.
POLICY_PARAMS: dict[str, Any] = {
    key: value for key, value in D033_POLICY.items() if key not in ("temperature", "seed")
}


class TrainingDataError(Exception):
    """Plik zadań treningowych nie ma wymaganych danych; odmawiamy, nie zgadujemy."""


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


def check_no_leak(tasks: Sequence[TrainingTask], verified: VerifiedIndex) -> None:
    """`OverlapError`, gdy zadanie albo jego repozytorium jest w Verified (D-005, D-026).

    Ta sama reguła co przy budowaniu zbioru (`tasks.assert_no_overlap`), więc ręcznie
    złożony plik `--gold` nie przejdzie przez słabszą kontrolę.
    """
    assert_no_overlap(
        [{"instance_id": t.instance_id, "repo": t.gold.repo} for t in tasks], verified
    )


def _resume_pairs(path: Path, model: str) -> set[tuple[str, int]]:
    """Pary (instance_id, sample) już zapisane w pliku wyników (wznawianie).

    Przerwany zapis zostawia na końcu linię bez znaku nowej linii: odcinamy ją z
    ostrzeżeniem, bo inaczej następny rekord dokleiłby się do niej. Odcinamy dopiero,
    gdy reszta pliku jest poprawna; zły JSON w środku to błąd danych i plik zostaje.
    Rekordy innego modelu albo bez `model` to błąd: plik ma jedno źródło próbek.
    """
    if not path.exists():
        return set()
    data = path.read_bytes()
    complete = len(data) if data.endswith(b"\n") else data.rfind(b"\n") + 1
    pairs: set[tuple[str, int]] = set()
    for line_number, line in enumerate(data[:complete].decode("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise TrainingDataError(f"{path}:{line_number}: zły JSON: {exc.msg}") from None
        if "model" not in record:
            raise TrainingDataError(
                f"{path}:{line_number}: rekord bez pola `model` (format sprzed D-045); "
                "dokończ zbieranie w nowym --out"
            )
        if record["model"] != model:
            raise TrainingDataError(
                f"{path}:{line_number}: próbki modelu {record['model']!r}, a przebieg to "
                f"{model!r}; użyj innego --out"
            )
        try:
            pairs.add((str(record["instance_id"]), int(record["sample"])))
        except (KeyError, TypeError, ValueError) as exc:
            raise TrainingDataError(
                f"{path}:{line_number}: brak instance_id albo sample ({exc})"
            ) from None
    if complete < len(data):
        log.warning("%s: ucięta ostatnia linia (%d B), odcinam", path, len(data) - complete)
        with path.open("r+b") as fh:
            fh.truncate(complete)
    return pairs


# Ustawienia, które decydują o tym, co jest w pliku próbek. Wznowienie musi je mieć
# takie same; liczba prób, limit zadań i commit mogą się zmienić (dopisanie prób).
META_IDENTITY = (
    "model",
    "gold",
    "problems_dataset",
    "temperature",
    "seed_base",
    "server",
    "policy",
    "budget",
    "tool_limits",
)


def write_or_check_meta(path: Path, meta: Mapping[str, Any]) -> None:
    """Zapisuje `.meta.json` przy pierwszym przebiegu; przy wznowieniu sprawdza zgodność.

    Istniejący plik nie jest nadpisywany: opisuje przebieg, który wyprodukował
    pierwsze rekordy. Inne ustawienia z `META_IDENTITY` to błąd przed startem modelu.
    """
    if path.exists():
        previous = json.loads(path.read_text("utf-8"))
        current = json.loads(json.dumps(meta))  # krotki jak w pliku: jako listy
        changed = [key for key in META_IDENTITY if previous.get(key) != current.get(key)]
        if changed:
            raise TrainingDataError(
                f"{path}: wznowienie z innymi ustawieniami ({', '.join(changed)}); "
                "użyj innego --out"
            )
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", "utf-8")


def _sample_temperature(sample: int, temperature: float) -> float:
    """Próba 0 jest deterministyczna; kolejne wymagają temperatury > 0."""
    return 0.0 if sample == 0 else temperature


def sampling_error(samples: int, temperature: float) -> str | None:
    """Powód odmowy dla `--samples`/`--temperature` albo None."""
    if samples < 1:
        return "--samples musi być >= 1"
    if not math.isfinite(temperature):
        return "--temperature musi być skończoną liczbą"
    if samples > 1 and temperature <= 0:
        return "przy --samples > 1 potrzebna jest temperatura > 0"
    return None


def common_meta(
    gold: Path, problems_dataset: str, samples: int, temperature: float, seed_base: int
) -> dict[str, Any]:
    """Pola `.meta.json` wspólne dla `collect` i `teacher`.

    `temperature` to ustawienie prób k >= 1; próba 0 ma zawsze `temperature_sample0`.
    """
    return {
        "gold": str(gold),
        "problems_dataset": problems_dataset,
        "samples": samples,
        "temperature": temperature,
        "temperature_sample0": _sample_temperature(0, temperature),
        "seed_base": seed_base,
        "anna_grep_commit": git_commit(),
        "budget": asdict(D020),
        "tool_limits": asdict(AGENT_LIMITS),
    }


def scored_fields(locations: Sequence[Location], gold: GoldTask) -> dict[str, Any]:
    """Pola rekordu zależne od odpowiedzi: F1 i pozycje. Wspólne dla `collect` i `trim`."""
    score = score_task(locations, gold)
    return {
        "file_f1": score.files.f1,
        "line_f1": None if score.lines is None else score.lines.f1,
        "locations": [[x.path, x.start_line, x.end_line] for x in locations],
    }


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
    model: str,
) -> dict[str, Any]:
    """Rekord przebiegu: model, miary D-014, F1 z `score_task` i pełna historia wiadomości."""
    return {
        "instance_id": task.instance_id,
        "model": model,
        "sample": sample,
        "seed": seed,
        "temperature": temperature,
        "status": episode.status,
        "reason": episode.reason,
        "tool_turns": episode.tool_turns,
        "budget_violations": episode.budget_violations,
        **scored_fields(episode.locations, task.gold),
        "rejected": episode.rejected,
        "answer_lines_seen": episode.answer_lines_seen,
        "answer_lines_total": episode.answer_lines_total,
        "messages": episode.messages,
    }


# Tyle odrzuconych zadań z rzędu (nie prób) znaczy, że zawodzi konfiguracja, a nie zadanie.
MAX_REJECTED_IN_A_ROW = 5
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
    *,
    model: str,
    limits: Limits = AGENT_LIMITS,
    checkout_fn: CheckoutFn = checkout,
    task_errors: tuple[type[Exception], ...] = (),
) -> dict[str, int]:
    """Przebiegi na wszystkich parach (zadanie, próba), które nie są jeszcze w `out`.

    Każdy rekord jest dopisywany i wypychany na dysk od razu, więc przerwany przebieg
    wznawia się bez powtarzania policzonych par. `policy_for(seed, temperature)` buduje
    politykę próby (`seed = seed_base + k`). Treść zgłoszenia pochodzi z `statements`;
    brak wpisu dla zadania to błąd danych. Wyjątek z `task_errors` zostawia resztę prób
    zadania bez rekordu (wznowienie spróbuje jeszcze raz), a `MAX_REJECTED_IN_A_ROW`
    odrzuconych zadań z rzędu przerywa; zadanie z zapisaną próbą zeruje licznik.
    Zwraca liczbę nowych i pominiętych par oraz odrzuconych zadań.
    """
    if error := sampling_error(samples, temperature):
        raise ValueError(error)
    done = _resume_pairs(out, model)
    new = skipped = rejected = in_a_row = 0
    for task in tasks:
        statement = statements.get(task.instance_id)
        if not isinstance(statement, str) or not statement.strip():
            raise TrainingDataError(
                f"{task.instance_id}: brak treści zgłoszenia w zbiorze (nie zgadujemy)"
            )
        pending = [k for k in range(samples) if (task.instance_id, k) not in done]
        skipped += samples - len(pending)
        if len(pending) < samples:
            in_a_row = 0
        if not pending:
            log.info("%s: wszystkie %d prób już zapisane", task.instance_id, samples)
            continue
        tree = checkout_fn(work_dir, task.gold.repo, task.base_commit)
        tools = RepoTools(tree, limits)
        for sample in pending:
            seed = seed_base + sample
            temp = _sample_temperature(sample, temperature)
            policy = policy_for(seed, temp)
            try:
                episode = run_episode(policy, tools, statement, D020)
            except task_errors as exc:
                rejected += 1
                in_a_row += 1
                log.error("%s sample=%d: odrzucone, bez rekordu: %s", task.instance_id, sample, exc)
                if in_a_row >= MAX_REJECTED_IN_A_ROW:
                    raise
                break
            in_a_row = 0
            record = sample_record(episode, task, sample, seed, temp, model)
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
    log.info(
        "zapisano %s: %d nowych przebiegów, %d pominięto (już były), %d odrzucono",
        out,
        new,
        skipped,
        rejected,
    )
    return {"new": new, "skipped": skipped, "rejected": rejected}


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
    parser.add_argument("--model", required=True, choices=PRODUCT_MODELS)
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
    parser.add_argument(
        "--cache", type=Path, default=ROOT / "eval" / "cache", help="przypięte zbiory (Verified)"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if error := sampling_error(args.samples, args.temperature):
        parser.error(error)

    tasks = load_training_tasks(args.gold)
    # Przeciek sprawdzamy PRZED pobraniem wag i startem serwera.
    check_no_leak(tasks, load_verified_index(args.cache))
    if args.max_tasks:
        tasks = tasks[: args.max_tasks]
    statements = problem_statements(args.problems_dataset)

    config = replace(D033_SERVER, threads=args.threads or os.cpu_count() or 1)
    meta = {
        "model": asdict(MODELS[args.model]),
        **common_meta(
            args.gold, args.problems_dataset, args.samples, args.temperature, args.seed_base
        ),
        "max_tasks": args.max_tasks,
        "llama_server_version": server_version(args.llama_server),
        "server": asdict(config),
        "policy": POLICY_PARAMS,
    }
    # Zgodność wznowienia sprawdzamy przed pobraniem wag i startem serwera.
    write_or_check_meta(args.out.with_name(args.out.name + ".meta.json"), meta)
    model = fetch_model(args.model, ROOT / "eval" / "models", args.llama_quantize)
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
            model=args.model,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
