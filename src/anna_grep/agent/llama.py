"""Model przez serwer llama.cpp (D-024): przypięte pliki GGUF, start serwera i klient czatu.

Klient używa endpointu `/v1/chat/completions` w formacie OpenAI z narzędziami. Pole
`cache_prompt` każe serwerowi ponownie użyć prefiksu z poprzedniej tury (synteza 2026-12-07,
§1.4); `timings` z odpowiedzi zapisujemy, bo czas prefillu jest główną miarą opóźnienia.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import math
import re
import socket
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from anna_grep.agent.loop import AssistantTurn, MalformedReply, PolicyError, ToolCall, ToolChoice


class NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Blokuje przekierowania HTTP: żądanie na loopback nie ucieknie na inny host, a token HF
    (`train.teacher`) nie trafi pod inny adres."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        return None


# Ruch do lokalnego llama-server pomija zmienne http_proxy/HTTP_PROXY i nie śledzi 3xx.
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


# Tekst błędu llama-server, gdy model wypisał wywołanie narzędzia, którego nie da się
# sparsować. Jeśli serwer zmieni komunikat, błąd stanie się zwykłym PolicyError (widocznym).
_MALFORMED_MARKER = "Failed to parse tool call"

# D-019: limit 1,5 GB dotyczy pliku wag. GB liczone dziesiętnie (jak „1,107 GB” w D-033).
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
    """Przypięty model. `answer_prefill` to początek odpowiedzi w kroku tylko-odpowiedź (D-038)."""

    source: HubFile
    quantization: Quantization | None
    answer_prefill: str
    note: str

    @property
    def weights_size(self) -> int:
        return self.quantization.size if self.quantization else self.source.size


# D-038: znacznik wywołania narzędzia z szablonu czatu. Qwen3 i Qwen3.5 zaczynają wywołanie
# tokenem `<tool_call>`. MiniCPM5 ma format `<function name="...">`, a llama.cpp 6e782a1 nie
# wymusza w nim nazwanego `tool_choice` (gramatyka dopuszcza wszystkie narzędzia, w próbie
# model wywołał `grep`), więc prefill zawiera też nazwę `finish`.
_QWEN_PREFILL = "<tool_call>\n"
_MINICPM5_PREFILL = '<function name="finish">'

MODELS = {
    # Qwen publikuje Qwen3-1.7B w GGUF tylko jako Q8_0, a D-023 wymaga Q4, więc bierzemy
    # kwantyzację Unsloth (Apache-2.0, jak model bazowy). Plik 1,107 GB < 1,5 GB (D-019).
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
    # Kandydaci D-023 (D-037). Qwen nie publikuje Qwen3.5-2B w Q4, więc znów Unsloth.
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
    # D-039: mniejsza kontrola dodana przez właściciela (2026-12-10).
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
    # D-037: jedyny Q4 od autorów ma 1,561 GB, więc kwantyzujemy ich F16 do Q4_K_S.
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
}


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


def _download(hub: HubFile, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    try:
        with urllib.request.urlopen(hub.url, timeout=600) as response, partial.open("wb") as fh:
            while chunk := response.read(1 << 20):
                fh.write(chunk)
        _verify(partial, hub.size, hub.sha256)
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
    if pin.weights_size > MAX_WEIGHTS_BYTES:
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
            "1",  # jeden slot: cache prefiksu należy do bieżącego zadania
            "--jinja",  # szablon czatu z modelu, potrzebny do wywołań narzędzi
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
    """Uruchamia `llama-server` tylko na 127.0.0.1 i zwraca bazowy URL. Zatrzymuje go na końcu."""
    port = _free_port()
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
                    last_error = str(exc)  # serwer jeszcze ładuje model (503) albo nie słucha
                if time.monotonic() > deadline:
                    raise ModelError(
                        f"llama-server nie wstał w {start_timeout} s ({last_error}); {log_path}"
                    )
                time.sleep(1)
            yield base
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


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

    def __post_init__(self) -> None:
        if not self.answer_prefill:
            raise ValueError("answer_prefill nie może być pusty (D-038)")
        self.base_url = validate_loopback_url(self.base_url)

    def request_body(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        tool_choice: ToolChoice,
    ):
        if isinstance(tool_choice, dict):
            # D-038: wymuszony `finish` w kroku tylko-odpowiedź. Gramatyka llama.cpp dopuszcza
            # dowolny tekst przed wywołaniem, więc zaczynamy odpowiedź od znacznika wywołania.
            # Prefill nie trafia do historii pętli; po tej turze epizod się kończy.
            messages = [*messages, {"role": "assistant", "content": self.answer_prefill}]
        return {
            "messages": messages,
            "tools": tools,
            "tool_choice": tool_choice,
            "parallel_tool_calls": True,  # prompt zachęca do kilku wywołań w turze
            "temperature": self.temperature,
            "seed": self.seed,
            "max_tokens": self.max_tokens,
            "cache_prompt": True,
            "chat_template_kwargs": {"enable_thinking": self.enable_thinking},
        }

    def __call__(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        tool_choice: ToolChoice,
    ) -> AssistantTurn:
        data = json.dumps(self.request_body(messages, tools, tool_choice)).encode()
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=data,
            headers={"Content-Type": "application/json"},
        )
        try:
            with _LOCAL_OPENER.open(req, timeout=self.timeout) as response:
                raw = response.read()
        except urllib.error.HTTPError as exc:
            try:
                body = exc.read().decode("utf-8", errors="backslashreplace")[:500]
            except (http.client.HTTPException, OSError) as read_exc:
                body = f"(nie udało się odczytać treści błędu: {read_exc})"
            if exc.code == 500 and _MALFORMED_MARKER in body:
                raise MalformedReply(f"HTTP 500: {body}") from None
            raise PolicyError(f"HTTP {exc.code}: {body}") from None
        except (
            urllib.error.URLError,
            http.client.HTTPException,
            OSError,
            TimeoutError,
        ) as exc:
            raise PolicyError(f"serwer nie odpowiada: {exc}") from None
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError, RecursionError) as exc:
            raise PolicyError(f"niepoprawny JSON z serwera: {exc}") from None
        return parse_response(payload)


def parse_response(payload: Any) -> AssistantTurn:
    if not isinstance(payload, dict):
        raise PolicyError(f"nieoczekiwana odpowiedź serwera: {str(payload)[:300]}")
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise PolicyError(f"nieoczekiwana odpowiedź serwera: {str(payload)[:300]}")
    choice = choices[0]
    message = choice.get("message")
    if not isinstance(message, dict):
        raise PolicyError(f"nieoczekiwana odpowiedź serwera: {str(payload)[:300]}")
    raw_calls = message.get("tool_calls")
    if raw_calls is None:
        raw_calls = []
    if not isinstance(raw_calls, list):
        raise PolicyError("niepoprawne pole tool_calls w odpowiedzi serwera")
    calls: list[ToolCall] = []
    for i, c in enumerate(raw_calls):
        if not isinstance(c, dict):
            raise PolicyError("niepoprawny element tool_calls w odpowiedzi serwera")
        fn = c.get("function")
        if not isinstance(fn, dict):
            raise PolicyError("brak obiektu function w wywołaniu narzędzia")
        name = fn.get("name")
        if not isinstance(name, str) or not name:
            raise PolicyError("brak nazwy narzędzia w odpowiedzi serwera")
        raw_args = fn.get("arguments")
        if raw_args is None:
            arguments = ""
        elif isinstance(raw_args, str):
            arguments = raw_args
        else:
            raise PolicyError("pole arguments w wywołaniu narzędzia musi być napisem")
        calls.append(ToolCall(id=str(c.get("id") or f"call-{i}"), name=name, arguments=arguments))
    usage = payload.get("usage")
    if usage is None:
        usage = {}
    if not isinstance(usage, dict):
        raise PolicyError("niepoprawne pole usage w odpowiedzi serwera")
    for key in ("prompt_tokens", "completion_tokens"):
        value = usage.get(key)
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int) or value < 0
        ):
            raise PolicyError(f"niepoprawne pole {key} w odpowiedzi serwera")
    content = message.get("content")
    if content is not None and not isinstance(content, str):
        raise PolicyError("niepoprawne pole content w odpowiedzi serwera")
    finish_reason = choice.get("finish_reason")
    if finish_reason is not None and not isinstance(finish_reason, str):
        raise PolicyError("niepoprawne pole finish_reason w odpowiedzi serwera")
    timings = payload.get("timings")
    if timings is not None:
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
    return AssistantTurn(
        content=content,
        tool_calls=calls,
        prompt_tokens=usage.get("prompt_tokens"),
        completion_tokens=usage.get("completion_tokens"),
        finish_reason=finish_reason,
        timings=timings,
    )
