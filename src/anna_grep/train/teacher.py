"""Zbieranie przebiegów mocniejszego modelu (nauczyciela) przez Hugging Face Inference Providers.

SFT na własnych trafieniach modelu (D-048, D-049) wzmacnia to, co model już robi. Tutaj
te same zadania, narzędzia i budżet D-020 dostaje model z otwartymi wagami, a rekordy
mają format `anna_grep.train.collect`, więc filtruje je ten sam `anna_grep.train.select`.

Użycie (token tylko w `.env`, który jest w `.gitignore`):

    uv run --env-file .env python -m anna_grep.train.teacher \\
        --teacher deepseek-v4.1-flash --gold eval/cache/train-gold.jsonl \\
        --max-usd 1 --out eval/cache/teacher.jsonl

Limit wydatków `--max-usd` jest twardy: przed każdym zapytaniem rezerwujemy jego
najwyższy możliwy koszt i odmawiamy, gdy suma przekroczyłaby limit. Wydatki są w
`<out>.usage.jsonl`, więc limit obejmuje też wznowienia. Awaria API albo brak środków
przerywa przebieg wyjątkiem i nie zapisuje rekordu: to nie jest porażka modelu.
"""

from __future__ import annotations

import argparse
import http.client
import json
import logging
import math
import os
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from anna_grep.agent.llama import NoRedirectHandler, parse_response
from anna_grep.agent.loop import D020, AssistantTurn, Policy, ToolChoice
from anna_grep.harness.run_baseline import AGENT_LIMITS, git_commit, problem_statements
from anna_grep.train.collect import (
    ROOT,
    TRAIN_DATASET,
    check_no_leak,
    collect,
    load_training_tasks,
    write_or_check_meta,
)
from anna_grep.train.tasks import load_verified_index

log = logging.getLogger("teacher")
BASE_URL = "https://router.huggingface.co/v1"
# Tylko wagi na licencji MIT albo Apache-2.0 (D-010).
TEACHERS = {
    "deepseek-v4.1-flash": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
    "glm-5.3-flash": "zai-org/GLM-5.3-Flash",
    "mimo-v2.6-flash": "XiaomiMiMo/MiMo-V2.6-Flash-RL",
    "qwen4-35b": "Qwen/Qwen4-35B-A3B",
}
# Dostawca jest przypięty, bo różni dostawcy podają różne kwantyzacje.
PROVIDER = "deepinfra"
MAX_TOKENS = 8192  # razem z rozumowaniem, które nie trafia do historii
ATTEMPTS = 4
RETRY_STATUS = frozenset({408, 429, 500, 502, 503, 504})
# Przekierowanie wysłałoby token pod inny adres, więc 3xx to błąd.
_OPENER = urllib.request.build_opener(NoRedirectHandler)


class TeacherAbort(Exception):
    """Dalsze zapytania nie mają sensu (limit, brak środków, awaria API). Przerywa przebieg.

    Celowo nie dziedziczy po `PolicyError`: pętla zapisałaby awarię API jako porażkę modelu.
    """


@dataclass(frozen=True)
class Price:
    """Cena w USD za milion tokenów, bez zniżki za cache."""

    input: float
    output: float

    def __post_init__(self) -> None:
        if not all(math.isfinite(x) and x > 0 for x in (self.input, self.output)):
            raise ValueError("cena musi być dodatnią liczbą")

    def cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (prompt_tokens * self.input + completion_tokens * self.output) / 1e6


def price_from_listing(listing: Any, model: str, provider: str) -> Price:
    """Cena z `/v1/models` routera; brak modelu, dostawcy albo ceny to odmowa."""
    for entry in listing["data"]:
        if entry["id"] != model:
            continue
        for option in entry["providers"]:
            if option["provider"] == provider and option.get("pricing"):
                return Price(option["pricing"]["input"], option["pricing"]["output"])
    raise TeacherAbort(f"router nie podaje ceny {model} u dostawcy {provider}")


class Ledger:
    """Wydatki przebiegu zapisywane na dysk; pilnuje limitu także po wznowieniu."""

    def __init__(self, path: Path, max_usd: float) -> None:
        if not (math.isfinite(max_usd) and max_usd > 0):
            raise ValueError("--max-usd musi być > 0")
        self.path = path
        self.max_usd = max_usd
        self.spent = 0.0
        if path.exists():
            for line in path.read_text("utf-8").splitlines():
                self.spent += json.loads(line)["usd"]

    def check(self, worst_case_usd: float) -> None:
        if self.spent + worst_case_usd > self.max_usd:
            raise TeacherAbort(
                f"limit {self.max_usd} USD: wydano {self.spent:.4f}, "
                f"następne zapytanie to najwyżej {worst_case_usd:.4f}"
            )

    def charge(self, usd: float, **details: Any) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"usd": usd, **details}) + "\n")
        self.spent += usd


@dataclass
class TeacherPolicy:
    """Polityka dla `run_episode`: jedno zapytanie czatu na turę, z limitem wydatków."""

    model: str
    token: str
    price: Price
    ledger: Ledger
    seed: int
    temperature: float
    open_url: Callable[..., Any] = _OPENER.open
    sleep: Callable[[float], None] = time.sleep
    timeout: float = 300.0

    def __call__(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        tool_choice: ToolChoice,
    ) -> AssistantTurn:
        body = json.dumps(
            {
                "model": self.model,
                "messages": messages,
                "tools": tools,
                "tool_choice": tool_choice,
                "temperature": self.temperature,
                "seed": self.seed,
                "max_tokens": MAX_TOKENS,
            }
        ).encode()
        # Token ma co najmniej jeden bajt, więc liczba bajtów to górna granica wejścia.
        worst_case = self.price.cost(len(body), MAX_TOKENS)
        payload = self._send(body, worst_case)
        turn = parse_response(payload)
        if turn.prompt_tokens is None or turn.completion_tokens is None:
            self.ledger.charge(worst_case, note="brak usage")
            raise TeacherAbort("odpowiedź bez liczby tokenów, nie da się policzyć kosztu")
        self.ledger.charge(
            self.price.cost(turn.prompt_tokens, turn.completion_tokens),
            prompt_tokens=turn.prompt_tokens,
            completion_tokens=turn.completion_tokens,
            reported_usd=payload["usage"].get("cost"),
        )
        return turn

    def _send(self, body: bytes, worst_case: float) -> Any:
        error = ""
        for attempt in range(ATTEMPTS):
            if attempt:
                self.sleep(5.0 * 2 ** (attempt - 1))
            self.ledger.check(worst_case)
            request = urllib.request.Request(
                f"{BASE_URL}/chat/completions",
                data=body,
                headers={
                    "Authorization": f"Bearer {self.token}",
                    "Content-Type": "application/json",
                },
            )
            try:
                with self.open_url(request, timeout=self.timeout) as response:
                    return json.loads(response.read())
            except urllib.error.HTTPError as exc:
                error = f"HTTP {exc.code}: {exc.read()[:300].decode('utf-8', 'replace')}"
                if exc.code not in RETRY_STATUS:
                    raise TeacherAbort(error) from None
            except (OSError, http.client.HTTPException, ValueError) as exc:
                # Odpowiedź mogła powstać i zostać policzona, więc liczymy najgorszy przypadek.
                error = f"{type(exc).__name__}: {exc}"
                self.ledger.charge(worst_case, note=error)
            log.warning("próba %d/%d: %s", attempt + 1, ATTEMPTS, error)
        raise TeacherAbort(f"API nie odpowiada po {ATTEMPTS} próbach: {error}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--teacher", required=True, choices=sorted(TEACHERS))
    parser.add_argument("--gold", required=True, type=Path, help="zadania treningowe (jsonl)")
    parser.add_argument("--out", required=True, type=Path, help="plik wyników (jsonl)")
    parser.add_argument("--max-usd", required=True, type=float, help="twardy limit wydatków")
    parser.add_argument("--samples", type=int, default=1, help="prób na zadanie")
    parser.add_argument("--temperature", type=float, default=0.8, help="temperatura prób k >= 1")
    parser.add_argument("--seed-base", type=int, default=0, help="seed próby k to S + k")
    parser.add_argument("--work-dir", type=Path, default=ROOT / "eval" / "work")
    parser.add_argument("--cache", type=Path, default=ROOT / "eval" / "cache")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    token = os.environ.get("HF_TOKEN")
    if not token:
        parser.error("brak HF_TOKEN w środowisku (uv run --env-file .env ...)")

    tasks = load_training_tasks(args.gold)
    check_no_leak(tasks, load_verified_index(args.cache))
    statements = problem_statements(TRAIN_DATASET)
    with _OPENER.open(f"{BASE_URL}/models", timeout=60) as response:
        price = price_from_listing(json.loads(response.read()), TEACHERS[args.teacher], PROVIDER)
    ledger = Ledger(args.out.with_name(args.out.name + ".usage.jsonl"), args.max_usd)
    model = f"{TEACHERS[args.teacher]}:{PROVIDER}"
    meta = {
        "model": model,
        "gold": str(args.gold),
        "problems_dataset": TRAIN_DATASET,
        "samples": args.samples,
        "temperature": args.temperature,
        "seed_base": args.seed_base,
        "anna_grep_commit": git_commit(),
        "server": {"base_url": BASE_URL},
        "policy": {"max_tokens": MAX_TOKENS},
        "budget": asdict(D020),
        "tool_limits": asdict(AGENT_LIMITS),
        "price_usd_per_mtok": asdict(price),
    }
    write_or_check_meta(args.out.with_name(args.out.name + ".meta.json"), meta)

    def policy_for(seed: int, temperature: float) -> Policy:
        return TeacherPolicy(model, token, price, ledger, seed, temperature)

    try:
        collect(
            tasks,
            statements,
            policy_for,
            args.work_dir,
            args.out,
            args.samples,
            args.temperature,
            args.seed_base,
            model=model,
        )
    except TeacherAbort as exc:
        log.error("przerwano: %s", exc)
        return 1
    finally:
        log.info("wydano najwyżej %.4f USD z %.2f", ledger.spent, ledger.max_usd)
    return 0


if __name__ == "__main__":
    sys.exit(main())
