"""Model przez serwer llama.cpp (D-024): przypięte pliki GGUF, start serwera i klient czatu.

Klient używa endpointu `/v1/chat/completions` w formacie OpenAI z narzędziami. Pole
`cache_prompt` każe serwerowi ponownie użyć prefiksu z poprzedniej tury (synteza 2026-12-07,
§1.4); `timings` z odpowiedzi zapisujemy, bo czas prefillu jest główną miarą opóźnienia.
"""

from __future__ import annotations

import hashlib
import json
import socket
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from anna_grep.agent.loop import AssistantTurn, MalformedReply, PolicyError, ToolCall, ToolChoice

# Tekst błędu llama-server, gdy model wypisał wywołanie narzędzia, którego nie da się
# sparsować. Jeśli serwer zmieni komunikat, błąd stanie się zwykłym PolicyError (widocznym).
_MALFORMED_MARKER = "Failed to parse tool call"

# D-019: limit 1,5 GB dotyczy pliku wag. GB liczone dziesiętnie (jak „1,107 GB” w D-033).
MAX_WEIGHTS_BYTES = 1_500_000_000


@dataclass(frozen=True)
class ModelPin:
    repo: str
    revision: str
    file: str
    sha256: str
    size: int
    note: str

    @property
    def url(self) -> str:
        return f"https://huggingface.co/{self.repo}/resolve/{self.revision}/{self.file}"


MODELS = {
    # Qwen publikuje Qwen3-1.7B w GGUF tylko jako Q8_0, a D-023 wymaga Q4, więc bierzemy
    # kwantyzację Unsloth (Apache-2.0, jak model bazowy). Plik 1,107 GB < 1,5 GB (D-019).
    "qwen3-1.7b-q4_k_m": ModelPin(
        repo="unsloth/Qwen3-1.7B-GGUF",
        revision="d7f544eead698dbd1f15126ef60b45a1e1933222",
        file="Qwen3-1.7B-Q4_K_M.gguf",
        sha256="b139949c5bd74937ad8ed8c8cf3d9ffb1e99c866c823204dc42c0d91fa181897",
        size=1_107_409_472,
        note="kwantyzacja zewnętrzna (Unsloth), nie Qwen",
    ),
    # Kandydaci D-023 (D-037). Qwen nie publikuje Qwen3.5-2B w Q4, więc znów Unsloth.
    "qwen3.5-2b-q4_k_m": ModelPin(
        repo="unsloth/Qwen3.5-2B-GGUF",
        revision="f6d5376be1edb4d416d56da11e5397a961aca8ae",
        file="Qwen3.5-2B-Q4_K_M.gguf",
        sha256="aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223",
        size=1_280_835_840,
        note="kwantyzacja zewnętrzna (Unsloth), nie Qwen",
    ),
    # D-039: mniejsza kontrola dodana przez właściciela (2026-12-10).
    "qwen3.5-0.8b-q4_k_m": ModelPin(
        repo="unsloth/Qwen3.5-0.8B-GGUF",
        revision="6ab461498e2023f6e3c1baea90a8f0fe38ab64d0",
        file="Qwen3.5-0.8B-Q4_K_M.gguf",
        sha256="bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517",
        size=532_517_120,
        note="kwantyzacja zewnętrzna (Unsloth), nie Qwen",
    ),
    "minicpm5-1b-q4_k_m": ModelPin(
        repo="openbmb/MiniCPM5-1B-GGUF",
        revision="5385560dd3e232bcc3577fd9442c332cad2facbd",
        file="MiniCPM5-1B-Q4_K_M.gguf",
        sha256="81b64d05a23b17b34c475f42b3e72fbde62d4b92cc34541f7a8031d0752deafa",
        size=688_065_920,
        note="kwantyzacja autorów (OpenBMB)",
    ),
    "lfm2.5-1.2b-q4_k_m": ModelPin(
        repo="LiquidAI/LFM2.5-1.2B-Instruct-GGUF",
        revision="8ed288026e23958ad9dfa92d53ed773a8eee7125",
        file="LFM2.5-1.2B-Instruct-Q4_K_M.gguf",
        sha256="b1b3de114215d9507409a662a501a631095a479a419584e8a2ded6304b19b4f5",
        size=730_895_168,
        note="kwantyzacja autorów (Liquid AI); licencja LFM Open License v1.0, nie Apache",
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


def fetch_model(key: str, models_dir: Path) -> Path:
    """Ścieżka do przypiętego pliku GGUF; pobiera go i sprawdza sha256."""
    pin = MODELS[key]
    if pin.size > MAX_WEIGHTS_BYTES:
        raise ModelError(f"{pin.file}: {pin.size} B przekracza limit D-019 ({MAX_WEIGHTS_BYTES} B)")
    target = models_dir / pin.repo.replace("/", "__") / pin.revision / pin.file
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".part")
        try:
            with urllib.request.urlopen(pin.url, timeout=600) as response, partial.open("wb") as fh:
                while chunk := response.read(1 << 20):
                    fh.write(chunk)
            got = partial.stat().st_size
            if got != pin.size:
                raise ModelError(f"rozmiar {pin.file} to {got}, oczekiwano {pin.size}")
            digest = _sha256(partial)
            if digest != pin.sha256:
                raise ModelError(f"sha256 {pin.file} to {digest}, oczekiwano {pin.sha256}")
            partial.replace(target)
        finally:
            partial.unlink(missing_ok=True)
    if target.stat().st_size != pin.size:
        raise ModelError(f"plik {target} ma rozmiar {target.stat().st_size}, oczekiwano {pin.size}")
    digest = _sha256(target)
    if digest != pin.sha256:
        raise ModelError(f"plik {target} ma sha256 {digest}, oczekiwano {pin.sha256}; usuń go")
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
                    with urllib.request.urlopen(f"{base}/health", timeout=5) as r:
                        if r.status == 200:
                            break
                except (urllib.error.URLError, ConnectionError, TimeoutError) as exc:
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
    timeout: float = 900.0

    def request_body(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        tool_choice: ToolChoice,
    ):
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
            with urllib.request.urlopen(req, timeout=self.timeout) as response:
                payload = json.load(response)
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="backslashreplace")[:500]
            if exc.code == 500 and _MALFORMED_MARKER in body:
                raise MalformedReply(f"HTTP 500: {body}") from None
            raise PolicyError(f"HTTP {exc.code}: {body}") from None
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            raise PolicyError(f"serwer nie odpowiada: {exc}") from None
        return parse_response(payload)


def parse_response(payload: dict[str, Any]) -> AssistantTurn:
    try:
        choice = payload["choices"][0]
        message = choice["message"]
    except (KeyError, IndexError, TypeError):
        raise PolicyError(f"nieoczekiwana odpowiedź serwera: {str(payload)[:300]}") from None
    calls = [
        ToolCall(
            id=str(c.get("id") or f"call-{i}"),
            name=c["function"]["name"],
            arguments=c["function"].get("arguments") or "",
        )
        for i, c in enumerate(message.get("tool_calls") or [])
    ]
    usage = payload.get("usage") or {}
    return AssistantTurn(
        content=message.get("content"),
        tool_calls=calls,
        prompt_tokens=usage.get("prompt_tokens"),
        completion_tokens=usage.get("completion_tokens"),
        finish_reason=choice.get("finish_reason"),
        timings=payload.get("timings"),
    )
