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
Gdy dostawca policzy więcej niż rezerwacja, kwoty nie da się cofnąć: przebieg kończy się
błędem. Drugim zabezpieczeniem jest limit wydatków po stronie dostawcy.
"""

from __future__ import annotations

import argparse
import fcntl
import http.client
import json
import logging
import math
import os
import sys
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, TypeGuard

from anna_grep.agent.chat import NoRedirectHandler, parse_response
from anna_grep.agent.loop import AssistantTurn, Policy, PolicyError, ToolChoice
from anna_grep.harness.run_baseline import problem_statements
from anna_grep.train.collect import (
    collect,
    common_meta,
    sampling_error,
    write_or_check_meta,
)
from anna_grep.train.common import (
    ROOT,
    TRAIN_DATASET,
    check_no_leak,
    load_training_tasks,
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
# Odrzucone jest samo zapytanie (np. za długi kontekst): dotyczy zadania, nie całego API.
REJECTED_STATUS = frozenset({400, 413, 422})
# Inny powód zakończenia (np. brak zasobów) to awaria dostawcy, nie odpowiedź modelu.
MODEL_FINISH_REASONS = frozenset({None, "stop", "tool_calls", "length", "eos"})
# Przekierowanie wysłałoby token pod inny adres, więc 3xx to błąd.
_OPENER = urllib.request.build_opener(NoRedirectHandler)


class TeacherAbort(Exception):
    """Dalsze zapytania nie mają sensu (limit, brak środków, awaria API). Przerywa przebieg.

    Celowo nie dziedziczy po `PolicyError`: pętla zapisałaby awarię API jako porażkę modelu.
    """


class TaskRejected(Exception):
    """API odrzuciło zapytanie tego zadania. Zadanie zostaje bez rekordu, przebieg idzie dalej."""


def check_token(token: str) -> None:
    """Token z białym albo nieASCII znakiem trafiłby w treść błędu nagłówka, a stamtąd do logu."""
    if not token or not (token.isascii() and token.isprintable()) or " " in token:
        raise ValueError("HF_TOKEN jest pusty albo ma spację, koniec linii lub inny zły znak")


@dataclass(frozen=True)
class Price:
    """Cena w USD za milion tokenów, bez zniżki za cache."""

    input: float
    output: float

    def __post_init__(self) -> None:
        if not all(math.isfinite(x) and x > 0 for x in (self.input, self.output)):
            raise ValueError("cena musi być dodatnią liczbą")

    def cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        try:
            return (prompt_tokens * self.input + completion_tokens * self.output) / 1e6
        except OverflowError:
            return math.inf  # wywołujący traktuje to jak brak wiarygodnej kwoty


def _number(value: Any) -> TypeGuard[int | float]:
    """Liczba, którą da się policzyć: bez bool, NaN, nieskończoności i int spoza float."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def price_from_listing(listing: Any, model: str, provider: str) -> Price:
    """Cena z `/v1/models` routera; brak modelu, dostawcy, ceny albo zły kształt to odmowa."""
    data = listing.get("data") if isinstance(listing, dict) else None
    if not isinstance(data, list):
        raise TeacherAbort("router: lista modeli bez pola `data` (zły kształt odpowiedzi)")
    for entry in data:
        if not isinstance(entry, dict) or entry.get("id") != model:
            continue
        providers = entry.get("providers")
        if not isinstance(providers, list):
            raise TeacherAbort(f"router: brak listy dostawców dla {model}")
        for option in providers:
            if not isinstance(option, dict) or option.get("provider") != provider:
                continue
            pricing = option.get("pricing")
            if not pricing:
                continue
            if not isinstance(pricing, dict) or not all(
                _number(pricing.get(k)) for k in ("input", "output")
            ):
                raise TeacherAbort(f"router: zła cena {model} u dostawcy {provider}")
            try:
                return Price(pricing["input"], pricing["output"])
            except ValueError as exc:
                raise TeacherAbort(f"router: {exc} ({model} u dostawcy {provider})") from None
    raise TeacherAbort(f"router nie podaje ceny {model} u dostawcy {provider}")


def fetch_price(model: str, provider: str, open_url: Callable[..., Any] = _OPENER.open) -> Price:
    """Pobiera listę modeli routera; błąd sieci, HTTP albo JSON to `TeacherAbort`."""
    try:
        with open_url(f"{BASE_URL}/models", timeout=60) as response:
            listing = json.loads(response.read())
    except (OSError, http.client.HTTPException, ValueError, RecursionError) as exc:
        raise TeacherAbort(f"nie pobrano listy modeli: {type(exc).__name__}: {exc}") from None
    return price_from_listing(listing, model, provider)


def _has_tool_calls(payload: Any) -> bool:
    """Czy odpowiedź ma listę wywołań w kształcie API; inny kształt to awaria dostawcy."""
    try:
        calls = payload["choices"][0]["message"]["tool_calls"]
    except (KeyError, IndexError, TypeError):
        return False
    return isinstance(calls, list) and bool(calls) and all(isinstance(c, dict) for c in calls)


class Reservation:
    """Otwarta rezerwacja w `Ledger`; wywołujący rozlicza ją raz przez `settle`."""

    def __init__(self, ledger: Ledger, entry_id: str, worst_case_usd: float) -> None:
        self._ledger = ledger
        self.entry_id = entry_id
        self.worst_case_usd = worst_case_usd
        self.settled = False

    def settle(self, usd: float, **details: Any) -> None:
        if self.settled:
            return
        self._ledger.settle(self.entry_id, usd, **details)
        self.settled = True


class Ledger:
    """Wydatki przebiegu zapisywane na dysk; pilnuje limitu także po wznowieniu.

    Przed wysłaniem zapytania `reserve` zapisuje najwyższy możliwy koszt, a `settle` z tym
    samym `id` zastępuje go faktycznym. Proces zabity w środku zostawia rezerwację, która
    liczy się jako wydatek. Wpisy bez `id` (starszy format) liczą się każdy osobno.
    """

    def __init__(self, path: Path, max_usd: float) -> None:
        if not (math.isfinite(max_usd) and max_usd > 0):
            raise ValueError("--max-usd musi być > 0")
        self.path = path
        self.max_usd = max_usd
        self._load()

    def _load(self) -> None:
        self.spent = 0.0
        self._amounts: dict[str, float] = {}
        if self.path.exists():
            for number, line in enumerate(self.path.read_text("utf-8").splitlines(), start=1):
                if line.strip():
                    self._count(*self._entry(line, number))

    def _entry(self, line: str, number: int) -> tuple[float, str | None]:
        """Kwota i `id` z wpisu; uszkodzony wpis to błąd, bo nie znamy faktycznych wydatków."""
        usd = entry_id = None
        try:
            entry = json.loads(line)
            usd = entry["usd"]
            entry_id = entry.get("id")
        except (ValueError, KeyError, TypeError):
            pass
        if not _number(usd) or usd < 0 or not isinstance(entry_id, str | None):
            raise TeacherAbort(
                f"{self.path}:{number}: uszkodzony wpis wydatków; limit nie ma na czym się "
                "oprzeć, sprawdź plik ręcznie (np. ucięty zapis)"
            )
        return float(usd), entry_id

    def _count(self, usd: float, entry_id: str | None) -> None:
        if entry_id is None:
            self.spent += usd
            return
        self.spent += usd - self._amounts.get(entry_id, 0.0)
        self._amounts[entry_id] = usd

    def _write(self, usd: float, entry_id: str, **details: Any) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"usd": usd, "id": entry_id, **details}) + "\n")
        self._count(usd, entry_id)

    def reserve(self, worst_case_usd: float) -> str:
        """Odmawia ponad limit, inaczej zapisuje rezerwację i zwraca jej `id`.

        Pod blokadą pliku czyta wydatki od nowa, więc dwa przebiegi na jednym `--out` dzielą
        jeden limit.
        """
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            self._load()
            if self.spent + worst_case_usd > self.max_usd:
                raise TeacherAbort(
                    f"limit {self.max_usd} USD: wydano {self.spent:.4f}, "
                    f"następne zapytanie to najwyżej {worst_case_usd:.4f}"
                )
            entry_id = uuid.uuid4().hex
            self._write(worst_case_usd, entry_id)
        return entry_id

    def settle(self, entry_id: str, usd: float, **details: Any) -> None:
        self._write(usd, entry_id, **details)

    @contextmanager
    def hold(self, worst_case_usd: float) -> Iterator[Reservation]:
        """Rezerwuje `worst_case_usd` i gwarantuje rozliczenie nawet przy wyjątku."""
        reservation = Reservation(self, self.reserve(worst_case_usd), worst_case_usd)
        try:
            yield reservation
        finally:
            if not reservation.settled:
                reservation.settle(worst_case_usd, note="nierozliczona rezerwacja")


@dataclass
class TeacherPolicy:
    """Polityka dla `run_episode`: jedno zapytanie czatu na turę, z limitem wydatków."""

    model: str
    token: str = field(repr=False)
    price: Price
    ledger: Ledger
    seed: int
    temperature: float
    open_url: Callable[..., Any] = _OPENER.open
    sleep: Callable[[float], None] = time.sleep
    timeout: float = 300.0

    def __post_init__(self) -> None:
        check_token(self.token)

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
        error = ""
        for attempt in range(ATTEMPTS):
            if attempt:
                self.sleep(5.0 * 2 ** (attempt - 1))
            request = urllib.request.Request(
                f"{BASE_URL}/chat/completions",
                data=body,
                headers={
                    "Authorization": f"Bearer {self.token}",
                    "Content-Type": "application/json",
                },
            )
            with self.ledger.hold(worst_case) as claim:
                try:
                    with self.open_url(request, timeout=self.timeout) as response:
                        # Token wycinamy przed parsowaniem: komunikat błędu jest przycinany i
                        # połówki tokenu nie dałoby się już znaleźć.
                        payload = json.loads(self._redact(response.read().decode("utf-8-sig")))
                except urllib.error.HTTPError as exc:
                    # 4xx to odmowa przed generowaniem. Przy 408 i 5xx dostawca mógł już policzyć
                    # odpowiedź, więc zostaje najgorszy przypadek.
                    billed = worst_case if exc.code == 408 or exc.code >= 500 else 0.0
                    claim.settle(billed, note=f"HTTP {exc.code}")
                    try:
                        detail = self._redact(exc.read().decode("utf-8", "replace"))[:300]
                    except (OSError, http.client.HTTPException) as read_error:
                        detail = f"treść błędu nieczytelna ({type(read_error).__name__})"
                    error = f"HTTP {exc.code}: {detail}"
                    if exc.code in REJECTED_STATUS:
                        raise TaskRejected(error) from None
                    if exc.code not in RETRY_STATUS:
                        raise TeacherAbort(error) from None
                    log.warning("próba %d/%d: %s", attempt + 1, ATTEMPTS, error)
                    continue
                except (OSError, http.client.HTTPException, ValueError, RecursionError) as exc:
                    # Odpowiedź mogła powstać i zostać policzona, więc liczymy najgorszy przypadek.
                    error = self._redact(f"{type(exc).__name__}: {exc}")
                    claim.settle(worst_case, note=error)
                    log.warning("próba %d/%d: %s", attempt + 1, ATTEMPTS, error)
                    continue
                return self._finish_turn(payload, claim, worst_case)
        raise TeacherAbort(f"API nie odpowiada po {ATTEMPTS} próbach: {error}")

    def _finish_turn(self, payload: Any, claim: Reservation, worst_case: float) -> AssistantTurn:
        try:
            turn = parse_response(payload)
        except PolicyError as exc:
            # Zapytanie poszło, więc kosztuje; zła odpowiedź 200 to awaria API, nie błąd modelu.
            reason = str(exc)
            claim.settle(worst_case, note=f"zła odpowiedź: {reason}")
            if _has_tool_calls(payload):
                # Model odpowiedział, ale wywołanie jest nie do użycia: dotyczy tego zadania.
                raise TaskRejected(f"zepsute wywołanie narzędzia: {reason}") from None
            raise TeacherAbort(f"nieoczekiwana odpowiedź API: {reason}") from None
        if turn.finish_reason not in MODEL_FINISH_REASONS:
            note = f"dostawca zakończył odpowiedź: {turn.finish_reason}"
            claim.settle(worst_case, note=note)
            # Filtr treści dotyczy tego zadania i przy wznowieniu zadziałałby znowu.
            if turn.finish_reason == "content_filter":
                raise TaskRejected(note)
            raise TeacherAbort(note)
        if turn.prompt_tokens is None or turn.completion_tokens is None:
            claim.settle(worst_case, note="brak usage")
            raise TeacherAbort("odpowiedź bez liczby tokenów, nie da się policzyć kosztu")
        cost = self.price.cost(turn.prompt_tokens, turn.completion_tokens)
        reported = payload["usage"].get("cost")
        # Gdy dostawca podaje wyższą kwotę niż wynika z tokenów, liczymy jego.
        if _number(reported):
            cost = max(cost, reported)
        if not math.isfinite(cost):
            cost = worst_case
        claim.settle(
            cost,
            prompt_tokens=turn.prompt_tokens,
            completion_tokens=turn.completion_tokens,
            reported_usd=reported,
        )
        # Kwota wyższa niż rezerwacja mogła przebić limit: zapisana, ale przebieg nie jest udany.
        if self.ledger.spent > self.ledger.max_usd:
            raise TeacherAbort(
                f"limit {self.ledger.max_usd} USD przekroczony: wydano {self.ledger.spent:.4f}"
            )
        return turn

    def _redact(self, text: str) -> str:
        """Serwer może odesłać nagłówek w treści błędu, a ta trafia do logu i rejestru."""
        return text.replace(self.token, "***")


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
    if error := sampling_error(args.samples, args.temperature):
        parser.error(error)
    if not (math.isfinite(args.max_usd) and args.max_usd > 0):
        parser.error("--max-usd musi być > 0")
    token = os.environ.get("HF_TOKEN")
    if not token:
        parser.error("brak HF_TOKEN w środowisku (uv run --env-file .env ...)")
    try:
        check_token(token)
    except ValueError as exc:
        parser.error(str(exc))

    tasks = load_training_tasks(args.gold)
    check_no_leak(tasks, load_verified_index(args.cache))
    statements = problem_statements(TRAIN_DATASET)
    try:
        price = fetch_price(TEACHERS[args.teacher], PROVIDER)
        ledger = Ledger(args.out.with_name(args.out.name + ".usage.jsonl"), args.max_usd)
    except TeacherAbort as exc:
        log.error("przerwano: %s", exc)
        return 1
    model = f"{TEACHERS[args.teacher]}:{PROVIDER}"
    meta = {
        "model": model,
        **common_meta(args.gold, TRAIN_DATASET, args.samples, args.temperature, args.seed_base),
        "server": {"base_url": BASE_URL},
        "policy": {"max_tokens": MAX_TOKENS},
        "price_usd_per_mtok": asdict(price),
    }
    write_or_check_meta(args.out.with_name(args.out.name + ".meta.json"), meta)

    def policy_for(seed: int, temperature: float) -> Policy:
        return TeacherPolicy(model, token, price, ledger, seed, temperature)

    try:
        result = collect(
            tasks,
            statements,
            policy_for,
            args.work_dir,
            args.out,
            args.samples,
            args.temperature,
            args.seed_base,
            model=model,
            task_errors=(TaskRejected,),
        )
    except (TeacherAbort, TaskRejected) as exc:
        log.error("przerwano: %s", exc)
        return 1
    finally:
        log.info("wydano najwyżej %.4f USD z %.2f", ledger.spent, ledger.max_usd)
    return 1 if result["rejected"] else 0


if __name__ == "__main__":
    sys.exit(main())
