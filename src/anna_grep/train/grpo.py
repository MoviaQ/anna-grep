"""Trening GRPO (LoRA) MiniCPM5-2B na zadaniach z `rl_tasks`, w pętli produktu.

TRL liczy stratę i aktualizuje wagi, a przebiegi robi nasz `rollout_func`: `run_episode`
z budżetem D-020, narzędziami `RepoTools` i nagrodą z `score_task`. Dlaczego nie
`environment_factory`: zob. `rollout`. Tokeny spoza modelu są wyłączone ze straty (`env_mask`).

Kolumna `prompt` zbioru to samo `instance_id`: właściwy prompt buduje pętla, a TRL używa
kolumny tylko do grupowania prób. TRL podaje każde zadanie `num_generations` razy.

Wyjście w `--out`: `adapter/` (PEFT), `checkpoints/`, `rollouts.jsonl` (każdy przebieg z nagrodą),
`validation.jsonl`, `log_history.json` i `grpo.meta.json`. `--resume` wznawia przerwany trening
albo wydłuża go do większego `--max-steps`. Konwersja do GGUF i pomiar jak po SFT (D-046).

Uruchomienie (GPU, zob. `notebooks/grpo_colab.ipynb`); `--prepare-only` sprawdza dane bez GPU:

    python -m anna_grep.train.grpo --tasks eval/tasks/rl_train.jsonl \\
        --tasks-sha256 <suma> --out eval/work/grpo-pilot --max-steps 20
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
import sys
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import fmean
from typing import Any

from anna_grep.agent.llama import D033_CONTEXT
from anna_grep.agent.loop import D020, run_episode
from anna_grep.agent.prompts import TOOL_SPECS
from anna_grep.harness.checkout import AccessRefusedError, CheckoutError, checkout
from anna_grep.harness.dataset import PINS
from anna_grep.harness.run_baseline import D033_POLICY, git_commit, problem_statements
from anna_grep.limits import AGENT_LIMITS
from anna_grep.tools import RepoTools
from anna_grep.train.common import (
    ROOT,
    TrainingDataError,
    TrainingTask,
    check_no_leak,
    load_training_tasks,
)
from anna_grep.train.rl_tasks import has_signal
from anna_grep.train.rollout import (
    END_TOKENS,
    GenerateBatch,
    RewardWeights,
    Sampled,
    Submit,
    TokenPolicy,
    Trajectory,
    run_parallel,
    score_answer,
)
from anna_grep.train.run_state import (
    best_step,
    check_same_order,
    checkpoint_step,
    compare_to_start,
    confirmed_drop,
    last_checkpoint,
    read_rows,
    seal_checkpoint,
    write_rows,
)
from anna_grep.train.sft import HF_REPO, HF_REVISION, chat_renderer
from anna_grep.train.tasks import load_verified_index

log = logging.getLogger("grpo")

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
CheckoutFn = Callable[[Path, str, str], Path]
REFUSAL_WAITS = (60, 120, 300, 600)
REFUSALS_PER_ROUND = 20


@dataclass(frozen=True)
class ReadyTask:
    """Zadanie z gotowym drzewem repozytorium i treścią zgłoszenia."""

    task: TrainingTask
    statement: str
    tree: Path


def load_statements(tasks: Sequence[TrainingTask]) -> dict[str, str]:
    keys = {pin.label: key for key, pin in PINS.items()}
    by_label: dict[str, dict[str, str]] = {}
    for label in sorted({t.dataset for t in tasks}):
        if label not in keys:
            raise TrainingDataError(f"nieznany zbiór zadań: {label!r}")
        by_label[label] = problem_statements(keys[label])
    return {
        t.instance_id: by_label[t.dataset][t.instance_id]
        for t in tasks
        if t.instance_id in by_label[t.dataset]
    }


def prepare_tasks(
    tasks: Sequence[TrainingTask],
    statements: Mapping[str, str],
    work_dir: Path,
    needed: int,
    *,
    checkout_fn: CheckoutFn = checkout,
    workers: int = 8,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[list[ReadyTask], dict[str, str]]:
    """Pierwsze `needed` zadań, których repozytorium udało się pobrać, oraz pominięte z powodem.

    Każde zadanie ma własny katalog, bo w jednym kroku mogą być dwa commity tego samego projektu.
    Gdy GitHub odmawia dostępu, odmówione zadania czekają `REFUSAL_WAITS` sekund i idą od nowa;
    pominięte są dopiero po wszystkich przerwach bez ani jednego udanego pobrania.
    """
    failed: dict[str, str] = {}
    refused: dict[str, str] = {}

    def prepare(task: TrainingTask) -> ReadyTask | None:
        statement = statements.get(task.instance_id)
        if not statement or not statement.strip():
            raise TrainingDataError(f"{task.instance_id}: brak treści zgłoszenia")
        try:
            tree = checkout_fn(work_dir / task.instance_id, task.gold.repo, task.base_commit)
        except AccessRefusedError as exc:
            refused[task.instance_id] = str(exc)
            return None
        except CheckoutError as exc:
            log.warning("%s: pominięte, brak drzewa: %s", task.instance_id, exc)
            failed[task.instance_id] = str(exc)
            return None
        return ReadyTask(task, statement, tree)

    def prepare_until_blocked(task: TrainingTask) -> ReadyTask | None:
        return prepare(task) if len(refused) < REFUSALS_PER_ROUND else None

    def prepare_batch(pool: ThreadPoolExecutor, batch: Sequence[TrainingTask]) -> list[ReadyTask]:
        done: dict[str, ReadyTask] = {}
        waiting = list(batch)
        waits = iter(REFUSAL_WAITS)
        while True:
            refused.clear()
            fresh = [r for r in pool.map(prepare_until_blocked, waiting) if r is not None]
            done |= {r.task.instance_id: r for r in fresh}
            waiting = [
                t for t in waiting if t.instance_id not in done and t.instance_id not in failed
            ]
            if not waiting:
                break
            waiting.sort(key=lambda t: t.instance_id in refused)
            if fresh:
                waits = iter(REFUSAL_WAITS)
            pause = next(waits, None)
            if pause is None:
                break
            log.warning(
                "GitHub odmawia dostępu, zostało %d zadań; czekam %d s", len(waiting), pause
            )
            sleep(pause)
        for task in waiting:
            failed[task.instance_id] = refused.get(task.instance_id, "GitHub odmawia dostępu")
            log.warning("%s: pominięte, GitHub odmawia dostępu", task.instance_id)
        return [done[t.instance_id] for t in batch if t.instance_id in done]

    ready: list[ReadyTask] = []
    position = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while len(ready) < needed and position < len(tasks):
            batch = tasks[position : position + needed - len(ready)]
            position += len(batch)
            ready += prepare_batch(pool, batch)
    if len(ready) < needed:
        raise TrainingDataError(f"gotowych zadań {len(ready)}, potrzeba {needed}")
    return ready, failed


class Rollouts:
    """`rollout_func` dla TRL: przebiegi, nagrody i dziennik `rollouts.jsonl`."""

    def __init__(
        self,
        tasks: Sequence[ReadyTask],
        tokenizer: Any,
        journal: Path,
        *,
        weights: RewardWeights,
        grep_rank: bool,
        grep_scope: bool,
        generate: Callable[[Any], GenerateBatch] | None = None,
    ) -> None:
        self.tasks = {t.task.instance_id: t for t in tasks}
        self.tokenizer = tokenizer
        self.journal = journal
        self.weights = weights
        self.grep_rank = grep_rank
        self.grep_scope = grep_scope
        self.generate = generate or trainer_generate
        self.render = chat_renderer(tokenizer, TOOL_SPECS)

    def _encode(self, text: str) -> list[int]:
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def _decode(self, ids: list[int]) -> str:
        return self.tokenizer.decode(
            ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )

    def _episode(self, ready: ReadyTask, submit: Submit) -> tuple[Trajectory, dict[str, Any]]:
        policy = TokenPolicy(
            render=self.render,
            encode=self._encode,
            decode=self._decode,
            submit=submit,
            max_tokens=D033_POLICY["max_tokens"],
            max_context=D033_CONTEXT,
        )
        tools = RepoTools(
            ready.tree, AGENT_LIMITS, grep_rank=self.grep_rank, grep_scope=self.grep_scope
        )
        episode = run_episode(policy, tools, ready.statement, D020)
        reward, file_f1, line_f1 = score_answer(episode.locations, ready.task.gold, self.weights)
        trajectory = policy.trajectory
        if not trajectory.completion_ids:
            raise TrainingDataError(
                f"{ready.task.instance_id}: zgłoszenie nie mieści się w limicie"
            )
        return trajectory, {
            "instance_id": ready.task.instance_id,
            "reward": reward,
            "file_f1": file_f1,
            "line_f1": line_f1,
            "status": episode.status,
            "reason": episode.reason,
            "tool_turns": episode.tool_turns,
            "calls": [c.status for t in episode.turns for c in t.calls],
            "locations": [[x.path, x.start_line, x.end_line] for x in episode.locations],
            "prompt_tokens": len(trajectory.prompt_ids),
            "completion_tokens": len(trajectory.completion_ids),
            "sampled_tokens": sum(trajectory.mask),
            "drift_turns": trajectory.drift_turns,
            "rejected_answers": trajectory.rejected_answers,
            "blocked_answer": trajectory.blocked_answer,
        }

    def play(self, prompts: Sequence[str], trainer: Any) -> list[tuple[Trajectory, dict[str, Any]]]:
        episodes = [
            lambda submit, ready=self.tasks[p]: self._episode(ready, submit) for p in prompts
        ]
        return run_parallel(episodes, self.generate(trainer))

    def record(
        self, label: str, step: int, records: Sequence[Mapping[str, Any]], started: float
    ) -> None:
        with self.journal.open("a", encoding="utf-8") as fh:
            for record in records:
                fh.write(json.dumps({"step": step, **record}, ensure_ascii=False) + "\n")
        summary = summarize(records, time.perf_counter() - started)
        log.info("%s %d: %s", label, step, json.dumps(summary))

    def __call__(self, prompts: list[str], trainer: Any) -> dict[str, Any]:
        started = time.perf_counter()
        done = self.play(prompts, trainer)
        records = [record for _, record in done]
        self.record("krok", trainer.state.global_step, records, started)
        trajectories = [t for t, _ in done]
        has_logprobs = all(t.has_logprobs for t in trajectories)
        return {
            "prompt_ids": [t.prompt_ids for t in trajectories],
            "completion_ids": [t.completion_ids for t in trajectories],
            "logprobs": [t.logprobs for t in trajectories] if has_logprobs else None,
            "env_mask": [t.mask for t in trajectories],
            "rollout_reward": [r["reward"] for r in records],
        }


def summarize(records: Sequence[Mapping[str, Any]], seconds: float) -> dict[str, float]:
    """Liczby jednego kroku; `no_signal` to udział grup, w których wszystkie nagrody są równe."""
    groups: dict[str, list[float]] = {}
    for r in records:
        groups.setdefault(r["instance_id"], []).append(r["reward"])
    return {
        "reward": round(fmean(r["reward"] for r in records), 4),
        "file_f1": round(fmean(r["file_f1"] for r in records), 4),
        "failed": sum(r["status"] != "ok" for r in records),
        "malformed": sum(r["calls"].count("malformed") for r in records),
        "no_signal": round(fmean(not has_signal(g) for g in groups.values()), 4),
        "drift_turns": sum(r["drift_turns"] for r in records),
        "rejected_answers": sum(r["rejected_answers"] for r in records),
        "blocked_answers": sum(r["blocked_answer"] for r in records),
        "completion_tokens_max": max(r["completion_tokens"] for r in records),
        "seconds": round(seconds, 1),
    }


VAL_BATCH = 64


class Validation:
    """Pomiar na odłożonych zadaniach: te same narzędzia, temperatura i losowanie co w treningu."""

    def __init__(self, rollouts: Rollouts, samples: int) -> None:
        self.rollouts = rollouts
        self.samples = samples
        self.repo_of = {i: t.task.gold.repo for i, t in rollouts.tasks.items()}

    def rows(self, step: int) -> list[dict[str, Any]]:
        return read_rows(self.rollouts.journal, step)

    def measure(self, trainer: Any) -> list[str]:
        step = trainer.state.global_step
        rows = self.rows(step)
        counts = Counter(r["instance_id"] for r in rows if r["step"] == step)
        if counts != dict.fromkeys(self.rollouts.tasks, self.samples):
            write_rows(self.rollouts.journal, [r for r in rows if r["step"] != step])
            started = time.perf_counter()
            prompts = [i for i in self.rollouts.tasks for _ in range(self.samples)]
            records: list[dict[str, Any]] = []
            for start in range(0, len(prompts), VAL_BATCH):
                done = self.rollouts.play(prompts[start : start + VAL_BATCH], trainer)
                records += [record for _, record in done]
            self.rollouts.record("walidacja", step, records, started)
        if step == 0:
            return []
        rows = self.rows(step)
        change = compare_to_start(rows, step, self.repo_of)
        log.info("zmiana %d: %s", step, json.dumps(change))
        return confirmed_drop(rows, self.repo_of)


def run_callback(trainer: Any, validation: Validation | None) -> Any:
    from transformers import TrainerCallback  # pyright: ignore[reportMissingImports]

    class RunCallback(TrainerCallback):
        def on_train_begin(self, args: Any, state: Any, control: Any, **_: Any) -> None:
            if validation and state.global_step == 0:
                validation.measure(trainer)

        def on_step_end(self, args: Any, state: Any, control: Any, **_: Any) -> None:
            if state.global_step % args.save_steps and state.global_step < state.max_steps:
                return
            control.should_save = True
            if validation and (dropped := validation.measure(trainer)):
                log.warning("zatrzymuję: spadek w dwóch pomiarach z rzędu: %s", ", ".join(dropped))
                control.should_training_stop = True

        def on_save(self, args: Any, state: Any, control: Any, **_: Any) -> None:
            seal_checkpoint(Path(args.output_dir) / f"checkpoint-{state.global_step}")

    return RunCallback()


def rollout_reward(
    prompts: list[str], completions: list[str], rollout_reward: list[float], **_: Any
) -> list[float]:
    """Nagroda policzona w `Rollouts`; TRL przekazuje ją jako dodatkowe pole."""
    return rollout_reward


def trainer_generate(trainer: Any) -> GenerateBatch:
    """Silnik TRL: vLLM (z logprobami) albo `transformers`. Prywatne API TRL 1.20.0."""

    def generate(prompts: list[list[int]]) -> list[Sampled]:
        ids, logprobs, _ = trainer._generate_single_turn(prompts, None, {}, 1)
        if logprobs is None:
            return [Sampled(list(i)) for i in ids]
        return [Sampled(list(i), list(lp)) for i, lp in zip(ids, logprobs, strict=True)]

    return generate


def build_trainer(
    model: Any, tokenizer: Any, rollouts: Rollouts, args: argparse.Namespace, *, use_vllm: bool
) -> Any:
    """`GRPOTrainer` na jednym procesie: paczka 1, a cały krok to akumulacja gradientu."""
    from datasets import Dataset  # pyright: ignore[reportMissingImports]
    from peft import LoraConfig  # pyright: ignore[reportMissingImports]

    from anna_grep.train.trl_check import load_trl

    _, _, (GRPOTrainer, GRPOConfig) = load_trl()
    per_step = args.prompts_per_step * args.num_generations
    generation: dict[str, Any] = {}
    if use_vllm:
        generation = {
            "use_vllm": True,
            "vllm_mode": "colocate",
            "vllm_max_model_length": D033_CONTEXT,
            "vllm_gpu_memory_utilization": args.vllm_memory,
        }
    config = GRPOConfig(
        output_dir=str(args.out / "checkpoints"),
        max_steps=args.max_steps,
        learning_rate=args.lr,
        lr_scheduler_type="constant",
        per_device_train_batch_size=1,
        gradient_accumulation_steps=per_step,
        num_generations=args.num_generations,
        max_completion_length=D033_POLICY["max_tokens"],
        temperature=args.temperature,
        loss_type="dr_grpo",
        scale_rewards="none",
        beta=0.0,
        vllm_importance_sampling_mode=args.is_mode,
        gradient_checkpointing=True,
        bf16=use_vllm,
        shuffle_dataset=False,
        logging_steps=1,
        save_strategy="steps",
        save_steps=args.save_steps,
        report_to=[],
        seed=args.seed,
        **generation,
    )
    trainer = GRPOTrainer(
        model=model,
        args=config,
        train_dataset=Dataset.from_dict({"prompt": list(rollouts.tasks)}),
        processing_class=tokenizer,
        reward_funcs=rollout_reward,
        rollout_func=rollouts,
        peft_config=LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.0,
            target_modules=LORA_TARGETS,
            task_type="CAUSAL_LM",
        ),
    )
    missing = set(tokenizer.convert_tokens_to_ids(list(END_TOKENS))) - set(trainer.eos_token_ids)
    if missing:
        raise TrainingDataError(f"silnik nie kończy tury na tokenach {sorted(missing)}")
    return trainer


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--tasks", required=True, type=Path, help="plik z `rl_tasks`")
    parser.add_argument("--tasks-sha256", required=True, help="oczekiwana suma pliku zadań")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument("--prompts-per-step", type=int, default=2, help="zadań w kroku")
    parser.add_argument("--num-generations", type=int, default=8, help="prób na zadanie")
    parser.add_argument("--temperature", type=float, default=0.8, help="jak w D-047")
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--file-weight", type=float, default=RewardWeights.file)
    parser.add_argument("--grep-rank", action="store_true", help="wariant narzędzi AG-013")
    parser.add_argument("--grep-scope", action="store_true", help="wariant narzędzi AG-011")
    parser.add_argument(
        "--is-mode",
        choices=("token_truncate", "sequence_mask"),
        default="token_truncate",
        help="korekta różnicy między vLLM a treningiem (D-065)",
    )
    parser.add_argument("--vllm-memory", type=float, default=0.3, help="część GPU dla vLLM")
    parser.add_argument(
        "--save-steps", type=int, default=10, help="co ile kroków punkt kontrolny i walidacja"
    )
    parser.add_argument("--val", type=Path, help="odłożone zadania do pomiaru w trakcie")
    parser.add_argument("--val-sha256", help="oczekiwana suma pliku --val")
    parser.add_argument("--val-samples", type=int, default=2, help="prób na zadanie walidacyjne")
    parser.add_argument(
        "--resume", action="store_true", help="wznów od ostatniego punktu kontrolnego w --out"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--work-dir", type=Path, default=ROOT / "eval" / "work" / "rl")
    parser.add_argument("--cache", type=Path, default=ROOT / "eval" / "cache")
    parser.add_argument(
        "--prepare-only", action="store_true", help="dane i repozytoria, bez GPU i bez treningu"
    )
    return parser


RESUMABLE_CHANGES = {
    "cache",
    "is_mode",
    "max_steps",
    "out",
    "prepare_only",
    "resume",
    "tasks",
    "val",
    "vllm_memory",
    "work_dir",
}


def _checked_tasks(path: Path, expected: str | None, cache: Path) -> list[TrainingTask]:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected:
        raise TrainingDataError(f"{path}: suma {digest}, oczekiwana {expected}")
    tasks = load_training_tasks(path)
    check_no_leak(tasks, load_verified_index(cache))
    return tasks


def _write_meta(path: Path, meta: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", "utf-8")


def _previous_meta(path: Path, settings: Mapping[str, Any]) -> dict[str, Any]:
    previous = json.loads(path.read_text("utf-8"))
    changed = sorted(k for k, v in settings.items() if previous["settings"].get(k) != v)
    if changed:
        raise TrainingDataError(f"wznowienie z innymi ustawieniami: {', '.join(changed)}")
    return previous


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    tasks = _checked_tasks(args.tasks, args.tasks_sha256, args.cache)
    val_tasks = _checked_tasks(args.val, args.val_sha256, args.cache) if args.val else []
    if shared := {t.gold.repo for t in tasks} & {t.gold.repo for t in val_tasks}:
        raise TrainingDataError(f"projekty wspólne z walidacją: {sorted(shared)[:5]}")
    if shutil.which("rg") is None:
        raise SystemExit("nie znaleziono `rg` (ripgrep) w PATH")
    journal = args.out / "rollouts.jsonl"
    validation_journal = args.out / "validation.jsonl"
    if not args.resume and (journal.exists() or validation_journal.exists()):
        raise TrainingDataError(f"{args.out}: jest tu już przebieg, użyj innego --out")
    weights = RewardWeights(file=args.file_weight, line=1 - args.file_weight)
    arguments = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    settings: dict[str, Any] = {
        **{k: v for k, v in arguments.items() if k not in RESUMABLE_CHANGES},
        "base": {"repo": HF_REPO, "revision": HF_REVISION},
        "budget": asdict(D020),
        "tool_limits": asdict(AGENT_LIMITS),
        "reward_weights": asdict(weights),
    }
    meta_path = args.out / "grpo.meta.json"
    checkpoint = last_checkpoint(args.out / "checkpoints") if args.resume else None
    previous = _previous_meta(meta_path, settings) if checkpoint else {}
    if checkpoint and checkpoint_step(checkpoint) >= args.max_steps:
        raise TrainingDataError(f"{checkpoint.name} jest już na końcu --max-steps {args.max_steps}")

    failed: dict[str, str] = previous.get("tasks_without_tree", {})
    tasks = [t for t in tasks if t.instance_id not in failed]
    needed = args.max_steps * args.prompts_per_step
    if needed > len(tasks):
        raise TrainingDataError(f"potrzeba {needed} różnych zadań, jest {len(tasks)}")
    statements = load_statements([*tasks, *val_tasks])
    val_ready, _ = prepare_tasks(val_tasks, statements, args.work_dir, len(val_tasks))
    ready, new_failed = prepare_tasks(tasks, statements, args.work_dir, needed)
    if checkpoint:
        step = checkpoint_step(checkpoint)
        rows = read_rows(journal, step - 1)
        order = [r.task.instance_id for r in ready]
        check_same_order(rows, order, args.prompts_per_step, step)
        write_rows(journal, rows)
        write_rows(validation_journal, read_rows(validation_journal, step))
    elif args.resume:
        log.warning("%s: brak pełnego punktu kontrolnego, zaczynam od kroku 0", args.out)
        journal.unlink(missing_ok=True)
        validation_journal.unlink(missing_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    meta: dict[str, Any] = {
        "settings": settings,
        "arguments": arguments,
        "tasks_used": len(ready),
        "tasks_without_tree": failed | new_failed,
        "val_tasks_used": len(val_ready),
        "runs": previous.get("runs", []),
    }
    _write_meta(meta_path, meta)
    log.info(
        "gotowe zadania: %d, walidacyjne: %d, pominięte: %d",
        len(ready),
        len(val_ready),
        len(failed | new_failed),
    )
    if args.prepare_only:
        return 0
    run: dict[str, Any] = {
        "anna_grep_commit": git_commit(),
        "from_step": checkpoint_step(checkpoint) if checkpoint else 0,
        "max_steps": args.max_steps,
        "is_mode": args.is_mode,
    }
    meta["runs"].append(run)
    _write_meta(meta_path, meta)
    run |= _train(args, ready, val_ready, weights, checkpoint)
    _write_meta(meta_path, meta)
    return 0


def _train(
    args: argparse.Namespace,
    ready: Sequence[ReadyTask],
    val_ready: Sequence[ReadyTask],
    weights: RewardWeights,
    checkpoint: Path | None,
) -> dict[str, Any]:
    from importlib.metadata import version

    import torch  # pyright: ignore[reportMissingImports]
    from huggingface_hub import snapshot_download  # pyright: ignore[reportMissingImports]
    from transformers import (  # pyright: ignore[reportMissingImports]
        AutoModelForCausalLM,
        AutoTokenizer,
    )

    if not torch.cuda.is_available():
        raise SystemExit("trening GRPO wymaga GPU CUDA (np. Colab); --prepare-only działa bez")
    base = snapshot_download(HF_REPO, revision=HF_REVISION)
    tokenizer = AutoTokenizer.from_pretrained(base)
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16)

    def rollouts(tasks: Sequence[ReadyTask], journal: str) -> Rollouts:
        return Rollouts(
            tasks,
            tokenizer,
            args.out / journal,
            weights=weights,
            grep_rank=args.grep_rank,
            grep_scope=args.grep_scope,
        )

    trainer = build_trainer(
        model, tokenizer, rollouts(ready, "rollouts.jsonl"), args, use_vllm=True
    )
    validation = (
        Validation(rollouts(val_ready, "validation.jsonl"), args.val_samples) if val_ready else None
    )
    result = run_training(trainer, args.out, validation, checkpoint)
    return {
        **result,
        "peak_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "gpu": torch.cuda.get_device_name(),
        "versions": {n: version(n) for n in ("torch", "transformers", "trl", "peft", "vllm")},
    }


def run_training(
    trainer: Any, out: Path, validation: Validation | None, checkpoint: Path | None
) -> dict[str, Any]:
    trainer.add_callback(run_callback(trainer, validation))
    started = time.perf_counter()
    trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)
    trainer.model.save_pretrained(out / "adapter")
    (out / "log_history.json").write_text(
        json.dumps(trainer.state.log_history, indent=2) + "\n", "utf-8"
    )
    step = trainer.state.global_step
    result: dict[str, Any] = {
        "to_step": step,
        "train_seconds": round(time.perf_counter() - started, 1),
    }
    if validation:
        rows = validation.rows(step)
        result["best_step"] = best_step(rows)
        result["change"] = compare_to_start(rows, step, validation.repo_of)
        result["dropped"] = confirmed_drop(rows, validation.repo_of)
    return result


if __name__ == "__main__":
    sys.exit(main())
