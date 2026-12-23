"""Przebiegi do GRPO w tej samej pętli co produkt (`run_episode`), z zapisem tokenów.

Trening ma uczyć model tego, co zobaczy w użyciu, więc nie korzystamy z `environment_factory`
z TRL (inny schemat `finish`, brak not o budżecie i kroku tylko-odpowiedź, zob. D-045).
`TokenPolicy` jest zwykłą polityką dla `run_episode`: renderuje historię szablonem czatu,
prosi silnik o tokeny i zapamiętuje je dosłownie. Wynik to jedna sekwencja na przebieg:
`prompt_ids`, `completion_ids` i `mask` (1: token wylosowany przez model, 0: wyniki narzędzi,
noty o budżecie i prefill). Uczymy tylko tokenów z maską 1.

Sekwencja jest tylko dopisywana. Tekst między turami bierzemy z szablonu, a tury modelu
zostają takie, jak je wylosował. llama-server renderuje turę modelu od nowa z odczytanych
wywołań, więc gdy model napisze ją inaczej niż szablon, oba konteksty się różnią;
`Trajectory.drift_turns` liczy takie tury, żeby było widać, jak często to się zdarza.

Gramatyka: llama-server wymusza JSON w wartościach, a tu próbkowanie jest swobodne. MiniCPM5
bez gramatyki pisze `[{'path': …}]` i `False`, bo tak renderuje je szablon czatu. Dlatego:
- w kroku tylko-odpowiedź prefill obejmuje cały początek, na którym gramatyka nie zostawia
  wyboru (`ANSWER_PREFILL`), więc model kończy odpowiedź w JSON, jak w produkcie;
- `parse_reply` przyjmuje też literał Pythona. Wywołania, którego nie da się odczytać w żadnym
  z tych zapisów, nie zgadujemy: to `MalformedReply`, czyli strata tury albo nagroda 0;
- liczba całkowita w cudzysłowie (`"55"`) to liczba (`_integers`);
- turę z wywołaniem `finish`, którego gramatyka by nie przepuściła (nieczytelne albo niezgodne
  ze schematem po odczycie jak wyżej), losujemy od nowa, najwyżej `MAX_ANSWER_ATTEMPTS` razy.
  Gramatyki w vLLM nie włączamy: TRL 1.20.0 przy `rollout_func` gubi `sampling_mask`, więc
  logproby po odcięciu tokenów zepsułyby poprawkę importance sampling.

Moduł nie importuje PyTorcha ani TRL, więc testy biegną w CI.
"""

from __future__ import annotations

import ast
import json
import re
import threading
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from anna_grep.agent.loop import (
    FINISH,
    AssistantTurn,
    MalformedReply,
    PolicyError,
    ToolCall,
    ToolChoice,
)
from anna_grep.answer import Location, truncate
from anna_grep.harness.scoring import GoldTask, score_task
from anna_grep.limits import DEFAULT_MAX_LINES, MAX_FILES
from anna_grep.train.sft import IM_END, Encode, Render

END_TOKENS = (IM_END, "</s>")


class RolloutError(Exception):
    """Błąd infrastruktury przebiegu. Przerywa trening; nigdy nie staje się nagrodą 0."""


@dataclass(frozen=True)
class Sampled:
    """Tokeny jednej tury; `logprobs` jest None, gdy silnik ich nie podaje (transformers)."""

    ids: list[int]
    logprobs: Sequence[float | None] | None = None


ANSWER_PREFILL = '<function name="finish"><param name="locations">[{"path": "'

MAX_ANSWER_ATTEMPTS = 8

Submit = Callable[[list[int]], Sampled]
GenerateBatch = Callable[[list[list[int]]], list[Sampled]]


_CALL_OPEN = re.compile(r'<function name="([^"]*)">')
_PARAM_OPEN = re.compile(r'\s*<param name="([^"]*)">')
_CALL_CLOSE = re.compile(r"\s*</function>")
_CDATA_OPEN, _CDATA_CLOSE = "<![CDATA[", "]]>"
_PARAM_CLOSE = "</param>"


def _integers(value: Any, spec: dict[str, Any]) -> Any:
    """Napis z samych cyfr tam, gdzie schemat chce liczby całkowitej, jako liczba.

    MiniCPM5 bez gramatyki pisze czasem `"start_line": "55"`. Gramatyka llama-server dopuszcza
    w tym miejscu tylko 55, więc w produkcie ta sama odpowiedź jest poprawna.
    """
    kind = spec.get("type")
    if kind == "integer" and isinstance(value, str) and re.fullmatch(r"[0-9]+", value):
        return int(value)
    if kind == "array" and isinstance(value, list):
        return [_integers(item, spec["items"]) for item in value]
    if kind == "object" and isinstance(value, dict):
        fields = spec["properties"]
        return {k: _integers(v, fields.get(k, {})) for k, v in value.items()}
    return value


def _param_value(text: str, pos: int) -> tuple[str, int]:
    """Surowa wartość parametru od `pos` i pozycja za `</param>`."""
    if text.startswith(_CDATA_OPEN, pos):
        start = pos + len(_CDATA_OPEN)
        end = text.find(_CDATA_CLOSE + _PARAM_CLOSE, start)
        after = end + len(_CDATA_CLOSE + _PARAM_CLOSE)
    else:
        start = pos
        end = text.find(_PARAM_CLOSE, start)
        after = end + len(_PARAM_CLOSE)
    if end < 0:
        raise MalformedReply("niedomknięty parametr wywołania")
    return text[start:end], after


def _python_literal(where: str, raw: str) -> Any:
    try:
        value = ast.literal_eval(raw.strip())
        json.dumps(value)
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError) as exc:
        raise MalformedReply(f"{where}: ani JSON, ani literał Pythona ({exc})") from None
    return value


def _literal(where: str, raw: str) -> Any:
    """Wartość zapisana jako JSON albo literał Pythona (tak pisze szablon MiniCPM5)."""
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return _python_literal(where, raw)


def parse_reply(text: str, tools: Sequence[dict[str, Any]]) -> tuple[str, list[ToolCall]]:
    """Treść i wywołania z tekstu tury MiniCPM5 (bez `<|im_end|>`).

    Typ wartości wynika ze schematu narzędzia: napis zostaje dosłowny (wzorzec `123` to napis),
    reszta to JSON albo literał Pythona. Nieznane narzędzie lub parametr przechodzi dalej, bo błąd
    nazywa pętla, tak samo jak przy llama-server.
    """
    first = _CALL_OPEN.search(text)
    if first is None:
        return text.strip(), []
    schemas = {t["function"]["name"]: t["function"]["parameters"]["properties"] for t in tools}
    calls: list[ToolCall] = []
    match: re.Match[str] | None = first
    while match is not None:
        name, pos = match.group(1), match.end()
        args: dict[str, Any] = {}
        while (param := _PARAM_OPEN.match(text, pos)) is not None:
            key = param.group(1)
            raw, pos = _param_value(text, param.end())
            spec = schemas[name].get(key, {}) if name in schemas else {"type": "string"}
            if spec.get("type") == "string":
                args[key] = raw
                continue
            args[key] = _integers(_literal(f"{name}.{key}", raw), spec)
        close = _CALL_CLOSE.match(text, pos)
        if close is None:
            raise MalformedReply(f"niedomknięte wywołanie {name!r}")
        arguments = json.dumps(args, ensure_ascii=False)
        calls.append(ToolCall(id=f"call-{len(calls)}", name=name, arguments=arguments))
        match = _CALL_OPEN.search(text, close.end())
    return text[: first.start()].strip(), calls


def _conforms(value: Any, spec: dict[str, Any]) -> bool:
    kind = spec["type"]
    if kind == "string":
        return isinstance(value, str)
    if kind == "integer":
        return type(value) is int and value >= spec["minimum"]
    if kind == "array":
        return (
            isinstance(value, list)
            and len(value) <= spec["maxItems"]
            and all(_conforms(item, spec["items"]) for item in value)
        )
    fields = spec["properties"]
    return (
        isinstance(value, dict)
        and set(spec["required"]) <= value.keys() <= fields.keys()
        and all(_conforms(v, fields[k]) for k, v in value.items())
    )


def grammar_blocks(text: str, tools: Sequence[dict[str, Any]]) -> bool:
    """Czy tura z wywołaniem `finish` ma postać, której gramatyka llama-server nie przepuści."""
    if f'<function name="{FINISH}">' not in text:
        return False
    try:
        _, calls = parse_reply(text, tools)
    except MalformedReply:
        return True
    spec = next(t["function"]["parameters"] for t in tools if t["function"]["name"] == FINISH)
    return any(not _conforms(json.loads(c.arguments), spec) for c in calls if c.name == FINISH)


def template_messages(messages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Historia pętli w postaci dla szablonu: argumenty jako obiekt, nie napis JSON (D-045)."""
    out: list[dict[str, Any]] = []
    for message in messages:
        if message.get("tool_calls"):
            calls = [
                {
                    **c,
                    "function": {
                        "name": c["function"]["name"],
                        "arguments": json.loads(c["function"]["arguments"]),
                    },
                }
                for c in message["tool_calls"]
            ]
            out.append({**message, "tool_calls": calls})
        else:
            out.append(message)
    return out


@dataclass
class Trajectory:
    """Jeden przebieg jako sekwencja tokenów dla trenera."""

    prompt_ids: list[int] = field(default_factory=list)
    completion_ids: list[int] = field(default_factory=list)
    mask: list[int] = field(default_factory=list)
    logprobs: list[float | None] = field(default_factory=list)
    has_logprobs: bool = True
    drift_turns: int = 0
    rejected_answers: int = 0
    blocked_answer: bool = False

    @property
    def context(self) -> list[int]:
        return self.prompt_ids + self.completion_ids

    def add_context(self, ids: list[int]) -> None:
        self.completion_ids += ids
        self.mask += [0] * len(ids)
        self.logprobs += [0.0] * len(ids)

    def add_sampled(self, sampled: Sampled) -> None:
        self.completion_ids += sampled.ids
        self.mask += [1] * len(sampled.ids)
        if sampled.logprobs is None:
            self.has_logprobs = False
            self.logprobs += [0.0] * len(sampled.ids)
            return
        if len(sampled.logprobs) != len(sampled.ids):
            raise RolloutError("silnik zwrócił inną liczbę logprobów niż tokenów")
        self.logprobs += sampled.logprobs


@dataclass
class TokenPolicy:
    """Polityka `run_episode` na tokenach; jedna instancja na przebieg."""

    render: Render
    encode: Encode
    decode: Callable[[list[int]], str]
    submit: Submit
    max_tokens: int
    max_context: int
    trajectory: Trajectory = field(default_factory=Trajectory)
    _accounted: int = 0
    _tail: str = ""
    _reply_text: str = ""

    def _advance(self, messages: list[dict[str, Any]]) -> None:
        """Dopisuje do sekwencji wszystko, co pętla dodała od ostatniej tury."""
        history = template_messages(messages)
        full = self.render(history, True)
        if not self.trajectory.prompt_ids:
            self.trajectory.prompt_ids = self.encode(full)
            self._accounted = len(messages)
            return
        before = self.render(history[: self._accounted], True)
        done = self._accounted
        replied = messages[done]["role"] == "assistant"
        done += replied
        base = self.render(history[:done], False)
        if not full.startswith(base):
            raise RolloutError("szablon zmienia wcześniejszy tekst rozmowy")
        if replied and base != before + self._reply_text + self._tail:
            self.trajectory.drift_turns += 1
        self.trajectory.add_context(self.encode(self._tail + full[len(base) :]))
        self._accounted = len(messages)

    def _sample(
        self, context: list[int], prefill: str, tools: list[dict[str, Any]]
    ) -> tuple[Sampled, str, str]:
        """Tura modelu, jej tekst i token końca; odrzucone losowania nie trafiają do sekwencji."""
        rejected = 0
        while True:
            sampled = self.submit(context)
            if not sampled.ids:
                raise RolloutError("silnik zwrócił pustą turę")
            text = self.decode(sampled.ids)
            end = next((token for token in END_TOKENS if text.endswith(token)), "")
            blocked = grammar_blocks(prefill + text.removesuffix(end), tools)
            if not blocked or rejected == MAX_ANSWER_ATTEMPTS - 1:
                self.trajectory.rejected_answers += rejected
                self.trajectory.blocked_answer |= blocked
                return sampled, text, end
            rejected += 1

    def __call__(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        tool_choice: ToolChoice,
    ) -> AssistantTurn:
        self._advance(messages)
        prefill = ANSWER_PREFILL if isinstance(tool_choice, dict) else ""
        if prefill:
            self.trajectory.add_context(self.encode(prefill))
        context = self.trajectory.context
        if len(context) + self.max_tokens > self.max_context:
            raise PolicyError(f"kontekst {len(context)} tokenów nie mieści się w limicie")
        sampled, text, end = self._sample(context, prefill, tools)
        self.trajectory.add_sampled(sampled)
        self._reply_text = prefill + text
        self._tail = "\n" if end == IM_END else f"{IM_END}\n"
        content, calls = parse_reply(prefill + text.removesuffix(end), tools)
        return AssistantTurn(
            content=content,
            tool_calls=calls,
            prompt_tokens=len(context),
            completion_tokens=len(sampled.ids),
            finish_reason="stop" if end else "length",
        )


@dataclass(frozen=True)
class RewardWeights:
    """Wagi F1 plików i F1 linii; suma 1, więc nagroda jest w [0, 1]."""

    file: float = 0.5
    line: float = 0.5

    def __post_init__(self) -> None:
        if self.file < 0 or self.line < 0 or abs(self.file + self.line - 1) > 1e-9:
            raise ValueError("wagi nagrody muszą być nieujemne i dawać sumę 1")


def reward_from_scores(file_f1: float, line_f1: float | None, weights: RewardWeights) -> float:
    """Zadanie bez metryki linii (D-031) oceniamy samym F1 plików, bez zgadywania zera."""
    if line_f1 is None:
        return file_f1
    return weights.file * file_f1 + weights.line * line_f1


def score_answer(
    locations: Sequence[Location], gold: GoldTask, weights: RewardWeights
) -> tuple[float, float, float | None]:
    """(nagroda, F1 plików, F1 linii) odpowiedzi uciętej jak w `locate` (D-029); pusta daje 0."""
    kept = truncate(list(locations), max_files=MAX_FILES, max_lines=DEFAULT_MAX_LINES).locations
    score = score_task(kept, gold)
    line_f1 = None if score.lines is None else score.lines.f1
    return reward_from_scores(score.files.f1, line_f1, weights), score.files.f1, line_f1


def run_parallel[T](episodes: Sequence[Callable[[Submit], T]], generate: GenerateBatch) -> list[T]:
    """Prowadzi przebiegi równolegle i łączy ich zapytania w jedną paczkę na turę.

    Każdy przebieg ma wątek, a `generate` biegnie zawsze w wątku wywołującym (CUDA). Paczka
    rusza, gdy wszystkie żywe przebiegi czekają na model. Błąd silnika przerywa od razu, błąd
    przebiegu po dokończeniu pozostałych.
    """
    if not episodes:
        return []
    ready = threading.Condition()
    pending: dict[int, tuple[list[int], Future[Sampled]]] = {}
    alive = len(episodes)

    def work(index: int, episode: Callable[[Submit], T]) -> T:
        nonlocal alive

        def submit(ids: list[int]) -> Sampled:
            future: Future[Sampled] = Future()
            with ready:
                pending[index] = (ids, future)
                ready.notify_all()
            return future.result()

        try:
            return episode(submit)
        finally:
            with ready:
                alive -= 1
                ready.notify_all()

    def answer(batch: list[tuple[list[int], Future[Sampled]]]) -> None:
        replies: list[Sampled] = []
        try:
            replies = generate([ids for ids, _ in batch])
            if len(replies) != len(batch):
                raise RolloutError(f"{len(replies)} odpowiedzi na {len(batch)} zapytań")
        finally:
            for i, (_, future) in enumerate(batch):
                if len(replies) == len(batch):
                    future.set_result(replies[i])
                else:
                    future.set_exception(RolloutError("silnik nie odpowiedział na paczkę"))

    with ThreadPoolExecutor(max_workers=len(episodes)) as pool:
        running = [pool.submit(work, i, episode) for i, episode in enumerate(episodes)]
        while True:
            with ready:
                ready.wait_for(lambda: len(pending) == alive)
                batch = [pending[i] for i in sorted(pending)]
                pending.clear()
            if not batch:
                break
            answer(batch)
        return [future.result() for future in running]
