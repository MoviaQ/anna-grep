"""Model przez serwer llama.cpp (D-024): przypięte pliki GGUF, start serwera i klient czatu.

Klient używa endpointu `/v1/chat/completions` w formacie OpenAI z narzędziami. Pole
`cache_prompt` każe serwerowi ponownie użyć prefiksu z poprzedniej tury (synteza 2026-12-07,
§1.4); `timings` z odpowiedzi zapisujemy, bo czas prefillu jest główną miarą opóźnienia.
"""

from __future__ import annotations

import ast
import hashlib
import http.client
import json
import math
import re
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal, get_args

from anna_grep.agent.chat import NoRedirectHandler
from anna_grep.agent.chat import parse_response as parse_chat_response
from anna_grep.agent.loop import (
    FINISH,
    AssistantTurn,
    MalformedReply,
    PolicyError,
    ToolCall,
    ToolChoice,
)
from anna_grep.agent.prompts import MAX_LOCATIONS

_LOCAL_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirectHandler())

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost"})


def validate_loopback_url(url: str) -> str:
    """Weryfikuje, że adres `llama-server` to lokalny HTTP na loopback (127.0.0.1/localhost).

    Komunikaty błędów celowo nie zawierają wartości `url`, żeby nie wyciekały poświadczenia
    ani parametry query.
    """
    if not isinstance(url, str) or not url.strip():
        raise ValueError("llama_url musi być niepustym adresem URL")
    stripped = url.strip()
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in stripped):
        raise ValueError("llama_url nie może zawierać białych znaków ani znaków sterujących")
    if "?" in stripped or "#" in stripped:
        raise ValueError("llama_url nie może zawierać poświadczeń, query ani fragmentu")
    try:
        parsed = urllib.parse.urlparse(stripped)
        port = parsed.port if parsed.port is not None else 80
    except ValueError:
        raise ValueError("nieprawidłowy port w llama_url") from None
    if parsed.scheme != "http":
        raise ValueError("llama_url musi używać http:// na loopback")
    if "@" in parsed.netloc or parsed.username is not None or parsed.password is not None:
        raise ValueError("llama_url nie może zawierać poświadczeń, query ani fragmentu")
    if parsed.hostname is None or parsed.hostname.lower() not in LOOPBACK_HOSTS:
        raise ValueError("llama_url musi wskazywać 127.0.0.1 lub localhost")
    if not 1 <= port <= 65535:
        raise ValueError("nieprawidłowy port w llama_url")
    base_path = parsed.path.rstrip("/")
    return f"http://127.0.0.1:{port}{base_path}"


_MALFORMED_MARKER = "Failed to parse tool call"

MAX_WEIGHTS_BYTES = 1_500_000_000


@dataclass(frozen=True)
class HubFile:
    """Plik z Hugging Face przypięty rewizją, rozmiarem i sha256."""

    repo: str
    revision: str
    file: str
    sha256: str
    size: int

    @property
    def url(self) -> str:
        return f"https://huggingface.co/{self.repo}/resolve/{self.revision}/{self.file}"

    def path(self, models_dir: Path) -> Path:
        return models_dir / self.repo.replace("/", "__") / self.revision / self.file


@dataclass(frozen=True)
class ReleaseFile:
    """Plik z GitHub Releases przypięty tagiem, rozmiarem i sha256."""

    repo: str
    tag: str
    file: str
    sha256: str
    size: int

    @property
    def url(self) -> str:
        return f"https://github.com/{self.repo}/releases/download/{self.tag}/{self.file}"

    def path(self, models_dir: Path) -> Path:
        return models_dir / self.repo.replace("/", "__") / self.tag / self.file


WeightSource = HubFile | ReleaseFile


@dataclass(frozen=True)
class Quantization:
    """Własna kwantyzacja pliku źródłowego przez `llama-quantize` (D-037).

    Wynik jest przypięty sha256: ten sam plik wyszedł z dwóch przebiegów na różnej liczbie
    wątków. Czy wychodzi taki sam na innym procesorze, nie sprawdzaliśmy; inny wynik
    kończy się odmową, nie cichą zmianą wag.
    """

    quant_type: str
    llama_cpp_commit: str
    file: str
    sha256: str
    size: int


@dataclass(frozen=True)
class ModelPin:
    """Przypięty model. `answer_prefill` to początek odpowiedzi w kroku tylko-odpowiedź (D-038).

    `reference_only` tylko mierzymy (rywal albo za duży model), nie jest kandydatem na
    produkt: limit D-019 go nie dotyczy (D-004, D-022, AG-016).
    """

    source: WeightSource
    quantization: Quantization | None
    answer_prefill: str
    note: str
    reference_only: bool = False
    default_tool_turn_tokens: int | None = None

    @property
    def weights_size(self) -> int:
        return self.quantization.size if self.quantization else self.source.size


_QWEN_PREFILL = "<tool_call>\n"
_MINICPM5_PREFILL = '<function name="finish">'

AnswerFormat = Literal["json", "python"]
ANSWER_FORMATS: tuple[AnswerFormat, ...] = get_args(AnswerFormat)
PYTHON_ANSWER_PREFILL = _MINICPM5_PREFILL + '<param name="locations">['
PYTHON_ANSWER_GRAMMAR = rf"""
root ::= (item (", " item){{0,{MAX_LOCATIONS - 1}}})? "]"
item ::= "{{'path': '" [^'\\\n]+ "', 'start_line': " line ", 'end_line': " line "}}"
line ::= [1-9] [0-9]{{0,8}}
"""

MODELS = {
    "anna-grep-minicpm5-2b-q4_k_s": ModelPin(
        source=ReleaseFile(
            repo="MoviaQ/anna-grep",
            tag="weights-v0.1",
            file="anna-grep-minicpm5-2b-step300-Q4_K_S.gguf",
            sha256="58bcb2cc9022e2d3c394fea0fcb7a648b0a5a85b4f779c9993da0e54ad6a6c5d",
            size=1_498_481_632,
        ),
        quantization=None,
        answer_prefill=_MINICPM5_PREFILL,
        note=(
            "MiniCPM5-2B po treningu GRPO (krok 300, AG-RL-3), LoRA wtopiona w F16 "
            "i skwantyzowana do Q4_K_S (llama.cpp 6e782a1)"
        ),
        default_tool_turn_tokens=512,
    ),
    "qwen3-1.7b-q4_k_m": ModelPin(
        source=HubFile(
            repo="unsloth/Qwen3-1.7B-GGUF",
            revision="d7f544eead698dbd1f15126ef60b45a1e1933222",
            file="Qwen3-1.7B-Q4_K_M.gguf",
            sha256="b139949c5bd74937ad8ed8c8cf3d9ffb1e99c866c823204dc42c0d91fa181897",
            size=1_107_409_472,
        ),
        quantization=None,
        answer_prefill=_QWEN_PREFILL,
        note="kwantyzacja zewnętrzna (Unsloth), nie Qwen",
    ),
    "qwen3.5-2b-q4_k_m": ModelPin(
        source=HubFile(
            repo="unsloth/Qwen3.5-2B-GGUF",
            revision="f6d5376be1edb4d416d56da11e5397a961aca8ae",
            file="Qwen3.5-2B-Q4_K_M.gguf",
            sha256="aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223",
            size=1_280_835_840,
        ),
        quantization=None,
        answer_prefill=_QWEN_PREFILL,
        note="kwantyzacja zewnętrzna (Unsloth), nie Qwen",
    ),
    "qwen3.5-0.8b-q4_k_m": ModelPin(
        source=HubFile(
            repo="unsloth/Qwen3.5-0.8B-GGUF",
            revision="6ab461498e2023f6e3c1baea90a8f0fe38ab64d0",
            file="Qwen3.5-0.8B-Q4_K_M.gguf",
            sha256="bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517",
            size=532_517_120,
        ),
        quantization=None,
        answer_prefill=_QWEN_PREFILL,
        note="kwantyzacja zewnętrzna (Unsloth), nie Qwen",
    ),
    "minicpm5-2b-q4_k_s": ModelPin(
        source=HubFile(
            repo="openbmb/MiniCPM5-2B-GGUF",
            revision="8ad02b786ab81e33d465e1c80562640c55ab2877",
            file="MiniCPM5-2B-F16.gguf",
            sha256="0ffba3682a853295566b98bc38c0ab755d6b2d91b994bc031ed727a08cfcdf25",
            size=5_039_006_688,
        ),
        quantization=Quantization(
            quant_type="Q4_K_S",
            llama_cpp_commit="6e782a1",
            file="MiniCPM5-2B-Q4_K_S.gguf",
            sha256="bf4493ab24bb75b42d124279529f5e6fa32d2bed48b99f7f92f1fd77120541ad",
            size=1_498_481_632,
        ),
        answer_prefill=_MINICPM5_PREFILL,
        note="własna kwantyzacja Q4_K_S z F16 autorów (OpenBMB)",
    ),
    "lfm3-1.7b-q4_k_m": ModelPin(
        source=HubFile(
            repo="LiquidAI/LFM3-1.7B-GGUF",
            revision="cd0c74c575b5c416f3011b5b4c298077f26ca8c2",
            file="LFM3-1.7B-Q4_K_M.gguf",
            sha256="3793e1e6e2266919d6e015287221b41100175a98eddaba92e111aed3b05c93c4",
            size=1_099_627_808,
        ),
        quantization=None,
        answer_prefill=_QWEN_PREFILL,
        note="kwantyzacja autorów (Liquid AI); licencja LFM Open License v1.0",
    ),
    "qwen3.5-4b-q4_k_s": ModelPin(
        source=HubFile(
            repo="unsloth/Qwen3.5-4B-GGUF",
            revision="e87f176479d0855a907a41277aca2f8ee7a09523",
            file="Qwen3.5-4B-Q4_K_S.gguf",
            sha256="27caeb0e4b999d92ce0a9fdbdd1a7ba5112908d9de125645883732274be2ea77",
            size=2_590_430_368,
        ),
        quantization=None,
        answer_prefill=_QWEN_PREFILL,
        note="kwantyzacja zewnętrzna (Unsloth), nie Qwen",
        reference_only=True,
    ),
    "minicpm5-1b-q4_k_m": ModelPin(
        source=HubFile(
            repo="openbmb/MiniCPM5-1B-GGUF",
            revision="5385560dd3e232bcc3577fd9442c332cad2facbd",
            file="MiniCPM5-1B-Q4_K_M.gguf",
            sha256="81b64d05a23b17b34c475f42b3e72fbde62d4b92cc34541f7a8031d0752deafa",
            size=688_065_920,
        ),
        quantization=None,
        answer_prefill=_MINICPM5_PREFILL,
        note="kwantyzacja autorów (OpenBMB)",
    ),
    "colgrep-agent-2b-q8_0": ModelPin(
        source=HubFile(
            repo="lightonai/colgrep-agent-2B-GGUF",
            revision="c2e69958d03af9188af9ebf89582f8887f0bf534",
            file="colgrep-agent-2B-Q8_0.gguf",
            sha256="f238da91e6e95b1de1aaf7fefdacd6db8eb47edb60ee038d3a6a6642e9a97ccf",
            size=2_679_710_912,
        ),
        quantization=None,
        answer_prefill=_MINICPM5_PREFILL,
        note="kwantyzacja autorów (LightOn); trenowany z innymi narzędziami niż nasze",
        reference_only=True,
    ),
}
DEFAULT_MODEL = "anna-grep-minicpm5-2b-q4_k_s"
PRODUCT_MODELS = sorted(key for key, pin in MODELS.items() if not pin.reference_only)


class ModelError(Exception):
    pass


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify(path: Path, size: int, sha256: str) -> None:
    got = path.stat().st_size
    if got != size:
        raise ModelError(f"plik {path} ma rozmiar {got}, oczekiwano {size}; usuń go")
    digest = _sha256(path)
    if digest != sha256:
        raise ModelError(f"plik {path} ma sha256 {digest}, oczekiwano {sha256}; usuń go")


def _download(source: WeightSource, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    try:
        with urllib.request.urlopen(source.url, timeout=600) as response, partial.open("wb") as fh:
            while chunk := response.read(1 << 20):
                fh.write(chunk)
        _verify(partial, source.size, source.sha256)
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)


def _same_commit(found: str, pinned: str) -> bool:
    """`pinned` to skrót commita; git wypisuje go dłużej, gdy klon ma więcej obiektów."""
    return found.lower().startswith(pinned.lower())


def _quantize(binary: str, source: Path, quant: Quantization, target: Path) -> None:
    partial = target.with_name(target.name + ".part")
    try:
        proc = subprocess.run(
            [binary, str(source), str(partial), quant.quant_type],
            capture_output=True,
            text=True,
            check=False,
        )
        output = proc.stdout + "\n" + proc.stderr
        version = re.search(r"^version: .*\(build \d+, commit (\w+)\)$", output, re.MULTILINE)
        if version is None or not _same_commit(version.group(1), quant.llama_cpp_commit):
            found = version.group(0) if version else "brak wiersza version"
            raise ModelError(f"{binary} nie jest z llama.cpp {quant.llama_cpp_commit} ({found})")
        if proc.returncode != 0:
            raise ModelError(f"{binary} zakończył się kodem {proc.returncode}: {output[-500:]}")
        _verify(partial, quant.size, quant.sha256)
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)


def fetch_model(key: str, models_dir: Path, llama_quantize: str | None = None) -> Path:
    """Ścieżka do przypiętego pliku GGUF; pobiera go (i kwantyzuje) oraz sprawdza sha256."""
    pin = MODELS[key]
    if not pin.reference_only and pin.weights_size > MAX_WEIGHTS_BYTES:
        raise ModelError(
            f"{key}: {pin.weights_size} B przekracza limit D-019 ({MAX_WEIGHTS_BYTES} B)"
        )
    source = pin.source.path(models_dir)
    quant = pin.quantization
    if quant is None:
        if not source.exists():
            _download(pin.source, source)
        _verify(source, pin.source.size, pin.source.sha256)
        return source
    target = source.with_name(quant.file)
    if not target.exists():
        if llama_quantize is None:
            raise ModelError(f"{key} wymaga kwantyzacji: podaj ścieżkę do llama-quantize")
        if not source.exists():
            _download(pin.source, source)
        _verify(source, pin.source.size, pin.source.sha256)
        _quantize(llama_quantize, source, quant, target)
    _verify(target, quant.size, quant.sha256)
    return target


D033_CONTEXT = 32768


def lora_server_args(adapter: Path, scale: float) -> tuple[str, ...]:
    """Flagi llama-server: `--lora` przy skali 1, inaczej `--lora-scaled PLIK:SKALA`."""
    if scale == 1.0:
        return ("--lora", str(adapter))
    return ("--lora-scaled", f"{adapter}:{scale}")


@dataclass(frozen=True)
class ServerConfig:
    """Ustawienia serwera zapisywane razem z wynikami (D-033)."""

    context: int
    threads: int
    extra_args: tuple[str, ...] = ()

    def args(self) -> list[str]:
        return [
            "--ctx-size",
            str(self.context),
            "--threads",
            str(self.threads),
            "--parallel",
            "1",
            "--jinja",
            *self.extra_args,
        ]


def server_version(binary: str) -> str:
    proc = subprocess.run([binary, "--version"], capture_output=True, text=True, check=False)
    text = (proc.stdout + proc.stderr).strip()
    if proc.returncode != 0:
        raise ModelError(f"{binary} --version: {text}")
    return text


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@contextmanager
def llama_server(
    binary: str, model: Path, config: ServerConfig, log_path: Path, start_timeout: float = 300
) -> Iterator[str]:
    """Jak `running_llama_server` na wolnym porcie, ale zwraca tylko bazowy URL."""
    with running_llama_server(binary, model, config, log_path, start_timeout=start_timeout) as (
        url,
        _,
    ):
        yield url


@contextmanager
def running_llama_server(
    binary: str,
    model: Path,
    config: ServerConfig,
    log_path: Path,
    *,
    port: int | None = None,
    start_timeout: float = 300,
) -> Iterator[tuple[str, subprocess.Popen[bytes]]]:
    """Uruchamia `llama-server` tylko na 127.0.0.1; zwraca URL i proces. Zatrzymuje go na końcu."""
    port = port if port is not None else _free_port()
    cmd = [binary, "--model", str(model), "--host", "127.0.0.1", "--port", str(port)]
    cmd += config.args()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        base = f"http://127.0.0.1:{port}"
        try:
            deadline = time.monotonic() + start_timeout
            last_error = "brak odpowiedzi"
            while True:
                if proc.poll() is not None:
                    raise ModelError(
                        f"llama-server zakończył się kodem {proc.returncode}; {log_path}"
                    )
                try:
                    with _LOCAL_OPENER.open(f"{base}/health", timeout=5) as r:
                        if r.status == 200:
                            break
                except (
                    urllib.error.URLError,
                    http.client.HTTPException,
                    OSError,
                    TimeoutError,
                ) as exc:
                    last_error = str(exc)
                if time.monotonic() > deadline:
                    raise ModelError(
                        f"llama-server nie wstał w {start_timeout} s ({last_error}); {log_path}"
                    )
                time.sleep(1)
            yield base, proc
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                log.write("llama-server nie zakończył się po SIGTERM; SIGKILL\n")
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()


PROBE_TIMEOUT_S = 5.0
_MAX_PROBE_BYTES = 65_536


class ModelLoading(ModelError):
    pass


def _get_models(port: int) -> tuple[int, bytes]:
    """`GET /v1/models` z limitem czasu na całą odpowiedź, nie na pojedynczy odczyt."""
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=PROBE_TIMEOUT_S)
    connection.connect()
    sock = connection.sock
    expired = threading.Event()

    def expire() -> None:
        expired.set()
        with suppress(OSError):
            sock.shutdown(socket.SHUT_RDWR)

    timer = threading.Timer(PROBE_TIMEOUT_S, expire)
    timer.daemon = True
    timer.start()
    try:
        connection.request("GET", "/v1/models")
        response = connection.getresponse()
        reply = response.status, response.read(_MAX_PROBE_BYTES)
    except (OSError, http.client.HTTPException) as exc:
        if expired.is_set():
            raise TimeoutError from exc
        raise
    finally:
        timer.cancel()
        connection.close()
    if expired.is_set():
        raise TimeoutError
    return reply


def _json_path(body: bytes, *path: str | int) -> Any:
    try:
        value = json.loads(body)
        for key in path:
            value = value[key]
    except (ValueError, LookupError, TypeError, RecursionError):
        return None
    return value


def served_model(port: int) -> str | None:
    """Nazwa modelu na porcie; `None`, gdy nikt nie słucha.

    `ModelLoading`, gdy `llama-server` wczytuje model; `ModelError`, gdy to inny program.
    Treść obcej odpowiedzi nie trafia do komunikatu, bo czyta go agent.
    """
    try:
        status, body = _get_models(port)
    except ConnectionRefusedError:
        return None
    except TimeoutError as exc:
        raise ModelError(f"port {port} nie odpowiada") from exc
    except (OSError, http.client.HTTPException) as exc:
        reason = type(exc).__name__
        raise ModelError(f"na porcie {port} odpowiada inny program ({reason})") from exc
    if status == 503 and _json_path(body, "error", "type") == "unavailable_error":
        raise ModelLoading(f"model na porcie {port} wciąż się wczytuje")
    name = _json_path(body, "data", 0, "id") if status == 200 else None
    if not isinstance(name, str):
        raise ModelError(f"na porcie {port} odpowiada inny program (HTTP {status})")
    return name


def _parse_timings(payload: Any) -> dict[str, Any] | None:
    """Waliduje pole `timings` specyficzne dla llama.cpp (prefill, dekodowanie)."""
    timings = payload.get("timings")
    if timings is None:
        return None
    if not isinstance(timings, dict):
        raise PolicyError("niepoprawne pole timings w odpowiedzi serwera")
    for key in ("prompt_n", "predicted_n", "cache_n"):
        if key in timings:
            value = timings[key]
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise PolicyError(f"niepoprawne pole timings.{key} w odpowiedzi serwera")
    for key in ("prompt_ms", "predicted_ms"):
        if key in timings:
            value = timings[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise PolicyError(f"niepoprawne pole timings.{key} w odpowiedzi serwera")
            if isinstance(value, float) and (not math.isfinite(value) or value < 0):
                raise PolicyError(f"niepoprawne pole timings.{key} w odpowiedzi serwera")
            if isinstance(value, int) and value < 0:
                raise PolicyError(f"niepoprawne pole timings.{key} w odpowiedzi serwera")
    for key in ("prompt_n", "prompt_ms", "predicted_ms"):
        if key not in timings:
            raise PolicyError(f"brak pola timings.{key} w odpowiedzi serwera")
    return timings


def parse_response(payload: Any) -> AssistantTurn:
    """Parsuje odpowiedź czatu OpenAI i sprawdza pole `timings` z llama.cpp."""
    turn = parse_chat_response(payload)
    return replace(turn, timings=_parse_timings(payload))


def parse_python_answer(payload: Any) -> AssistantTurn:
    """Dalszy ciąg `PYTHON_ANSWER_PREFILL` z `/completion` jako wywołanie `finish` z JSON-em."""
    if not isinstance(payload, dict) or not isinstance(payload.get("content"), str):
        raise PolicyError("odpowiedź /completion bez pola content")
    content = payload["content"]
    try:
        locations = ast.literal_eval("[" + content)
    except (ValueError, SyntaxError) as exc:
        reason = payload.get("stop_type")
        raise MalformedReply(f"nieczytelna lista ({reason}): {content[-200:]!r}: {exc}") from None
    return AssistantTurn(
        content="",
        tool_calls=[ToolCall("answer", FINISH, json.dumps({"locations": locations}))],
        prompt_tokens=payload.get("tokens_evaluated"),
        completion_tokens=payload.get("tokens_predicted"),
        finish_reason="tool_calls",
        timings=_parse_timings(payload),
    )


@dataclass
class LlamaServerPolicy:
    """Polityka dla `run_episode`: jedno zapytanie czatu na turę."""

    base_url: str
    max_tokens: int
    temperature: float
    seed: int
    enable_thinking: bool
    answer_prefill: str
    timeout: float = 900.0
    answer_format: AnswerFormat = "json"
    tool_turn_tokens: int | None = None

    def __post_init__(self) -> None:
        if not self.answer_prefill:
            raise ValueError("answer_prefill nie może być pusty (D-038)")
        if self.answer_format == "python" and self.answer_prefill != _MINICPM5_PREFILL:
            raise ValueError("answer_format=python działa tylko z szablonem MiniCPM5 (AG-017)")
        if self.tool_turn_tokens is not None and self.tool_turn_tokens < 1:
            raise ValueError("tool_turn_tokens musi być dodatnie")
        self.base_url = validate_loopback_url(self.base_url)

    def request_body(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        tool_choice: ToolChoice,
    ):
        max_tokens = self.tool_turn_tokens or self.max_tokens
        if isinstance(tool_choice, dict):
            messages = [*messages, {"role": "assistant", "content": self.answer_prefill}]
            max_tokens = self.max_tokens
        return {
            "messages": messages,
            "tools": tools,
            "tool_choice": tool_choice,
            "parallel_tool_calls": True,
            "temperature": self.temperature,
            "seed": self.seed,
            "max_tokens": max_tokens,
            "cache_prompt": True,
            "chat_template_kwargs": {"enable_thinking": self.enable_thinking},
        }

    def __call__(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        tool_choice: ToolChoice,
    ) -> AssistantTurn:
        if self.answer_format == "python" and isinstance(tool_choice, dict):
            return self._python_answer(messages, tools)
        body = self.request_body(messages, tools, tool_choice)
        return parse_response(self._post("/v1/chat/completions", body))

    def _python_answer(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> AssistantTurn:
        """Krok tylko-odpowiedź z własną gramatyką: czat z narzędziami jej nie przyjmuje."""
        template = {
            "messages": messages,
            "tools": tools,
            "chat_template_kwargs": {"enable_thinking": self.enable_thinking},
        }
        rendered = self._post("/apply-template", template)
        if not isinstance(rendered, dict) or not isinstance(rendered.get("prompt"), str):
            raise PolicyError("odpowiedź /apply-template bez pola prompt")
        body = {
            "prompt": rendered["prompt"] + PYTHON_ANSWER_PREFILL,
            "grammar": PYTHON_ANSWER_GRAMMAR,
            "temperature": self.temperature,
            "seed": self.seed,
            "n_predict": self.max_tokens,
            "cache_prompt": True,
        }
        return parse_python_answer(self._post("/completion", body))

    def _post(self, path: str, body: dict[str, Any]) -> Any:
        data = json.dumps(body).encode()
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=data,
            headers={"Content-Type": "application/json"},
        )
        try:
            with _LOCAL_OPENER.open(req, timeout=self.timeout) as response:
                raw = response.read()
        except urllib.error.HTTPError as exc:
            try:
                detail = exc.read().decode("utf-8", errors="backslashreplace")[:500]
            except (http.client.HTTPException, OSError) as read_exc:
                detail = f"(nie udało się odczytać treści błędu: {read_exc})"
            if exc.code == 500 and _MALFORMED_MARKER in detail:
                raise MalformedReply(f"HTTP 500: {detail}") from None
            raise PolicyError(f"HTTP {exc.code}: {detail}") from None
        except (
            urllib.error.URLError,
            http.client.HTTPException,
            OSError,
            TimeoutError,
        ) as exc:
            raise PolicyError(f"serwer nie odpowiada: {exc}") from None
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError, RecursionError) as exc:
            raise PolicyError(f"niepoprawny JSON z serwera: {exc}") from None
