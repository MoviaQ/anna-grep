"""Uruchamia system (baseline albo agenta) na jednym podziale i zapisuje odpowiedzi.

Użycie:

    uv run python -m anna_grep.harness.run_baseline --system rg --split dev-tune
    uv run python -m anna_grep.harness.run_baseline --system agent --model qwen3-1.7b-q4_k_m \\
        --split dev-tune --llama-server /ścieżka/do/llama-server

Badanie D-042: `--path-example none|fixed|repo` wybiera wariant przykładu ścieżki
w prompcie agenta (domyślnie `none`, jak po D-041). AG-017: `--answer-format python` każe
MiniCPM5 zapisać `finish` literałem Pythona zamiast JSON-em. Podział `heldout` to 120 zadań
SWE-Gym odłożonych od treningu (D-056).

Wynik: `eval/results/<system>-<split>.predictions.jsonl` (agent: `...-path-<wariant>`),
plus `.meta.json` z wersjami i ustawieniami, a dla modelu `.server.log`; jeden rekord na zadanie:
status (`ok`/`failed`/`skipped`), zwalidowane pozycje, odrzucone pozycje z powodem, czas i dane
diagnostyczne systemu. Punktuje `anna_grep.harness.score`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import platform
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from anna_grep.agent.llama import (
    ANSWER_FORMATS,
    D033_CONTEXT,
    MODELS,
    LlamaServerPolicy,
    ServerConfig,
    fetch_model,
    llama_server,
    lora_server_args,
    server_version,
)
from anna_grep.agent.loop import D020, Policy, episode_record, run_episode
from anna_grep.agent.oracle import OraclePolicy
from anna_grep.answer import validate_answer
from anna_grep.baselines.rg_baseline import run_rg_baseline
from anna_grep.harness import fresh
from anna_grep.harness.checkout import checkout
from anna_grep.harness.dataset import PINS, fetch
from anna_grep.harness.path_example import (
    PATH_EXAMPLE_MODES,
    PathExampleUnavailable,
    path_example,
)
from anna_grep.harness.scoring import GoldTask, load_gold
from anna_grep.limits import AGENT_LIMITS, RG_LIMITS
from anna_grep.tools import RepoTools, ToolError

log = logging.getLogger("run_baseline")
ROOT = Path(__file__).resolve().parents[3]
HELDOUT = "heldout"
FRESH_EXTRA = "fresh-extra"
REBENCH_VAL = "rebench-val"
WHOLE_FILE_SPLITS = (HELDOUT, FRESH_EXTRA, REBENCH_VAL)


def gold_path(split: str) -> Path:
    """Plik wzorca dla podziału: `fresh`, `fresh-extra`, `heldout` i `rebench-val` mają osobne."""
    if split == fresh.SPLIT:
        return fresh.GOLD_PATH
    if split == FRESH_EXTRA:
        return fresh.EXTRA_GOLD_PATH
    if split == HELDOUT:
        return ROOT / "eval" / "results" / "sft-v3-v5" / "heldout" / "gold.jsonl"
    if split == REBENCH_VAL:
        return ROOT / "eval" / "tasks" / "rebench_val.jsonl"
    return ROOT / "eval" / "tasks" / "gold.jsonl"


def split_statements(split: str) -> dict[str, str]:
    if split == fresh.SPLIT:
        return fresh.load_statements()
    if split == FRESH_EXTRA:
        return fresh.load_statements(fresh.EXTRA_PROBLEMS_PATH, fresh.EXTRA_GOLD_PATH)
    datasets = {HELDOUT: "swegym", REBENCH_VAL: "rebench"}
    return problem_statements(datasets.get(split, "verified"))


def problem_statements(dataset_key: str) -> dict[str, str]:
    path = fetch(PINS[dataset_key], ROOT / "eval" / "cache")
    rows = pq.read_table(path, columns=["instance_id", "problem_statement"]).to_pylist()
    return {r["instance_id"]: r["problem_statement"] for r in rows}


D033_SERVER = ServerConfig(context=D033_CONTEXT, threads=1)
D033_POLICY: dict[str, Any] = {
    "max_tokens": 1024,
    "temperature": 0.0,
    "seed": 0,
    "enable_thinking": False,
}


def _rg_record(tools: RepoTools, statement: str) -> dict[str, Any]:
    try:
        result = run_rg_baseline(tools, statement)
    except ToolError as exc:
        return {"status": "failed", "reason": str(exc), "locations": [], "rejected": []}
    raw = [
        {"path": loc.path, "start_line": loc.start_line, "end_line": loc.end_line}
        for loc in result.locations
    ]
    checked = validate_answer(raw, tools)
    return {
        "status": "ok" if checked.locations else "failed",
        "reason": None if checked.locations else "pusta odpowiedź (brak trafień)",
        "locations": [[x.path, x.start_line, x.end_line] for x in checked.locations],
        "rejected": [{"index": r.index, "reason": r.reason} for r in checked.rejected],
        "terms": result.terms,
        "dropped_terms": result.dropped_terms,
        "notes": result.notes,
    }


Body = Callable[[GoldTask, Path, str], dict[str, Any]]


def run(body: Body, system: str, split: str, work_dir: Path, out: Path, max_tasks: int | None):
    """Uruchamia `body` dla zadań podziału; każdy rekord zapisuje od razu (dopisanie do pliku)."""
    gold = gold_path(split)
    tasks = load_gold(gold, None if split in WHOLE_FILE_SPLITS else split)[:max_tasks]
    statements = split_statements(split)
    with gold.open(encoding="utf-8") as fh:
        base_commits = {r["instance_id"]: r["base_commit"] for r in map(json.loads, fh)}
    partial = out.with_name(out.name + ".part")
    out.parent.mkdir(parents=True, exist_ok=True)
    failed = 0
    with partial.open("w", encoding="utf-8") as fh:
        for i, task in enumerate(tasks, start=1):
            tree = checkout(work_dir, task.repo, base_commits[task.instance_id])
            started = time.perf_counter()
            record: dict[str, Any] = {
                "instance_id": task.instance_id,
                "system": system,
                **body(task, tree, statements[task.instance_id]),
            }
            record["seconds"] = round(time.perf_counter() - started, 3)
            failed += record["status"] == "failed"
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            fh.flush()
            log.info(
                "[%d/%d] %s %s %.1f s",
                i,
                len(tasks),
                task.instance_id,
                record["status"],
                record["seconds"],
            )
    partial.replace(out)
    log.info("zapisano %s: %d zadań, %d awarii", out, len(tasks), failed)


def git_commit() -> str:
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
    )
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return proc.stdout.strip() + ("-dirty" if dirty else "")


def agent_record(
    policy: Policy,
    tools: RepoTools,
    statement: str,
    example_mode: str,
    finish_now: bool = False,
) -> dict[str, Any]:
    """Rekord agenta z przykładem ścieżki użytym w prompcie (D-042).

    Wariant `repo` bez pliku `.py` w katalogu głównym nie uruchamia modelu: zadanie dostaje
    status `skipped` z powodem (decyzja właściciela, 2026-12-14). `score` liczy je jako 0,
    a raport D-042 porównuje wszystkie warianty na zadaniach wspólnych.
    """
    try:
        example = path_example(example_mode, tools)
    except PathExampleUnavailable as exc:
        return {
            "status": "skipped",
            "reason": f"D-042: {exc}",
            "locations": [],
            "rejected": [],
            "path_example": None,
        }
    record = episode_record(run_episode(policy, tools, statement, D020, example, finish_now))
    return {**record, "path_example": example}


def system_name(system: str, model: str | None) -> str:
    return system if system != "agent" else f"agent-{model}"


def results_name(
    system: str,
    model: str | None,
    split: str,
    max_tasks: int | None,
    example_mode: str,
    lora: str | None = None,
    lora_scale: float = 1.0,
    answer_format: str = "json",
    grep_scope: bool = False,
    path_hints: bool = False,
    grep_rank: bool = False,
    finish_now: bool = False,
    tool_turn_tokens: int | None = None,
) -> str:
    """Nazwa plików wyników; u agenta z wariantem D-042, żeby przebiegi się nie nadpisywały.

    `lora` to sha256 adaptera: każdy wytrenowany adapter ma własne pliki wyników.
    Skala inna niż 1 (np. kontrola `0`) dokłada `-x<skala>`.
    """
    name = system_name(system, model)
    variant = f"-path-{example_mode}" if system == "agent" else ""
    adapter = f"-lora-{lora[:8]}" if lora else ""
    if lora and lora_scale != 1.0:
        short = int(lora_scale) if lora_scale.is_integer() else lora_scale
        adapter += f"-x{short}"
    answer = f"-answer-{answer_format}" if answer_format != "json" else ""
    scope = "-grep-scope" if grep_scope else ""
    hints = "-hints" if path_hints else ""
    ranked = "-grep-rank" if grep_rank else ""
    finish = "-finish-now" if finish_now else ""
    turn = f"-turn-{tool_turn_tokens}" if tool_turn_tokens else ""
    suffix = f"-first{max_tasks}" if max_tasks else ""
    return f"{name}-{split}{variant}{adapter}{answer}{scope}{hints}{ranked}{finish}{turn}{suffix}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--system", required=True, choices=["rg", "oracle-agent", "agent"])
    parser.add_argument(
        "--split",
        required=True,
        choices=["dev-tune", "dev-select", "test", fresh.SPLIT, *WHOLE_FILE_SPLITS],
    )
    parser.add_argument("--model", choices=sorted(MODELS), help="dla --system agent")
    parser.add_argument("--llama-server", default="llama-server", help="ścieżka do llama-server")
    parser.add_argument(
        "--llama-quantize",
        help="ścieżka do llama-quantize; potrzebna tylko modelom z własną kwantyzacją (D-037)",
    )
    parser.add_argument("--threads", type=int, help="wątki llama-server (domyślnie: wszystkie)")
    parser.add_argument("--max-tasks", type=int, help="tylko N pierwszych zadań (test dymny)")
    parser.add_argument(
        "--path-example",
        choices=PATH_EXAMPLE_MODES,
        default="none",
        help="przykład ścieżki w prompcie agenta (D-042): brak, `src/app.py` albo pierwszy "
        "plik .py z katalogu głównego repozytorium",
    )
    parser.add_argument(
        "--path-hints",
        action="store_true",
        help="błąd „nie ma takiej ścieżki” podaje najbliższe istniejące pliki (AG-012)",
    )
    parser.add_argument(
        "--lora",
        type=Path,
        help="adapter LoRA w GGUF (z treningu SFT) nakładany na przypięty model; "
        "sha256 trafia do nazwy wyników i do .meta.json",
    )
    parser.add_argument(
        "--lora-scale",
        type=float,
        default=1.0,
        help="skala adaptera w llama-server (domyślnie 1; 0 = kontrola: adapter wczytany, "
        "bez wpływu na wynik)",
    )
    parser.add_argument(
        "--answer-format",
        choices=ANSWER_FORMATS,
        default="json",
        help="zapis `locations` w kroku tylko-odpowiedź (AG-017); `python` tylko dla MiniCPM5",
    )
    parser.add_argument(
        "--grep-scope",
        action="store_true",
        help="nazwa i zakres funkcji lub klasy przy trafieniu grep (AG-011)",
    )
    parser.add_argument(
        "--grep-rank",
        action="store_true",
        help="kolejność trafień grep z AG-013 (tylko --system agent)",
    )
    parser.add_argument(
        "--finish-now",
        action="store_true",
        help="prompt każe wywołać finish od razu, bez wyjaśnień (AG-RL-8)",
    )
    parser.add_argument(
        "--tool-turn-tokens",
        type=int,
        help="limit tokenów na turę z narzędziami; krok tylko-odpowiedź bez zmian (AG-RL-8)",
    )
    parser.add_argument("--work-dir", type=Path, default=ROOT / "eval" / "work")
    args = parser.parse_args(argv)
    if args.split == "test":
        parser.error("podział test jest zamknięty (D-026)")
    if (args.system == "agent") != (args.model is not None):
        parser.error("--model jest wymagane dla --system agent i tylko dla niego")
    if args.system != "agent" and args.path_example != "none":
        parser.error("--path-example dotyczy tylko --system agent")
    if args.answer_format == "python" and not (args.model or "").startswith("minicpm5"):
        parser.error("--answer-format python działa tylko z modelami MiniCPM5")
    if args.grep_scope and args.system != "agent":
        parser.error("--grep-scope dotyczy tylko --system agent")
    if args.path_hints and args.system != "agent":
        parser.error("--path-hints dotyczy tylko --system agent")
    if args.lora is not None and args.system != "agent":
        parser.error("--lora dotyczy tylko --system agent")
    if args.grep_rank and args.system != "agent":
        parser.error("--grep-rank dotyczy tylko --system agent")
    if args.finish_now and args.system != "agent":
        parser.error("--finish-now dotyczy tylko --system agent")
    if args.tool_turn_tokens is not None and args.system != "agent":
        parser.error("--tool-turn-tokens dotyczy tylko --system agent")
    if args.tool_turn_tokens is not None and args.tool_turn_tokens < 1:
        parser.error("--tool-turn-tokens musi być dodatnie")
    if not math.isfinite(args.lora_scale):
        parser.error("--lora-scale musi być skończoną liczbą")
    if args.lora_scale != 1.0 and args.lora is None:
        parser.error("--lora-scale wymaga --lora")
    if args.lora is not None and not args.lora.is_file():
        parser.error(f"--lora: nie ma pliku {args.lora}")
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    name = system_name(args.system, args.model)
    lora_sha = hashlib.sha256(args.lora.read_bytes()).hexdigest() if args.lora else None
    stem = results_name(
        args.system,
        args.model,
        args.split,
        args.max_tasks,
        args.path_example,
        lora_sha,
        args.lora_scale,
        args.answer_format,
        args.grep_scope,
        args.path_hints,
        args.grep_rank,
        args.finish_now,
        args.tool_turn_tokens,
    )
    out = ROOT / "eval" / "results" / f"{stem}.predictions.jsonl"
    meta: dict[str, Any] = {
        "system": name,
        "split": args.split,
        "max_tasks": args.max_tasks,
        "anna_grep_commit": git_commit(),
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
        },
    }

    if args.system == "rg":
        run(
            lambda t, tree, st: _rg_record(RepoTools(tree, RG_LIMITS), st),
            name,
            args.split,
            args.work_dir,
            out,
            args.max_tasks,
        )
    elif args.system == "oracle-agent":

        def oracle(task: GoldTask, tree: Path, statement: str) -> dict[str, Any]:
            policy = OraclePolicy(task, D020.max_calls_per_turn)
            return episode_record(
                run_episode(policy, RepoTools(tree, AGENT_LIMITS), statement, D020)
            )

        run(oracle, name, args.split, args.work_dir, out, args.max_tasks)
    else:
        model = fetch_model(args.model, ROOT / "eval" / "models", args.llama_quantize)
        config = replace(D033_SERVER, threads=args.threads or os.cpu_count() or 1)
        if args.lora is not None:
            config = replace(
                config,
                extra_args=(*config.extra_args, *lora_server_args(args.lora, args.lora_scale)),
            )
            meta["lora"] = {
                "file": args.lora.name,
                "sha256": lora_sha,
                "size": args.lora.stat().st_size,
                "scale": args.lora_scale,
            }
        meta.update(
            model=asdict(MODELS[args.model]),
            llama_server_version=server_version(args.llama_server),
            server=asdict(config),
            policy=D033_POLICY,
            budget=asdict(D020),
            tool_limits=asdict(AGENT_LIMITS),
            path_example=args.path_example,
            answer_format=args.answer_format,
            grep_scope=args.grep_scope,
            path_hints=args.path_hints,
            grep_rank=args.grep_rank,
            finish_now=args.finish_now,
            tool_turn_tokens=args.tool_turn_tokens,
        )
        log_path = out.with_name(out.name.replace(".predictions.jsonl", ".server.log"))
        with llama_server(args.llama_server, model, config, log_path) as base_url:
            policy = LlamaServerPolicy(
                base_url=base_url,
                answer_prefill=MODELS[args.model].answer_prefill,
                answer_format=args.answer_format,
                tool_turn_tokens=args.tool_turn_tokens,
                **D033_POLICY,
            )

            def agent(task: GoldTask, tree: Path, statement: str) -> dict[str, Any]:
                tools = RepoTools(
                    tree,
                    AGENT_LIMITS,
                    path_hints=args.path_hints,
                    grep_rank=args.grep_rank,
                    grep_scope=args.grep_scope,
                )
                return agent_record(policy, tools, statement, args.path_example, args.finish_now)

            run(agent, name, args.split, args.work_dir, out, args.max_tasks)
    meta_path = out.with_name(out.name.replace(".predictions.jsonl", ".meta.json"))
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
