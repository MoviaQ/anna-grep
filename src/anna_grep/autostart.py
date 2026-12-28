"""Automatyczny start `anna-grep serve` na potrzeby serwera MCP (AG-019).

Serwer modelu jest wspólny dla wszystkich klientów na danym porcie i działa we własnej sesji,
więc zostaje po zamknięciu klienta. Pamięć zwalnia `llama-server` po czasie bezczynności.
"""

from __future__ import annotations

import fcntl
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from anna_grep.agent.llama import PRODUCT_MODELS, ModelError, ModelLoading, served_model
from anna_grep.serve import DEFAULT_MODELS_DIR, served_name

DEFAULT_SLEEP_IDLE_S = 600
_POLL_S = 0.25
_MAX_REASON_CHARS = 300


def state_dir() -> Path:
    return DEFAULT_MODELS_DIR.parent.expanduser()


def lock_path(port: int) -> Path:
    return state_dir() / f"serve-{port}.lock"


@dataclass(frozen=True)
class AutoServe:
    model: str
    port: int
    llama_server: str = "llama-server"
    lora: Path | None = None
    models_dir: Path = DEFAULT_MODELS_DIR
    sleep_idle_seconds: int = DEFAULT_SLEEP_IDLE_S
    start_timeout_s: float = 60.0

    def __post_init__(self) -> None:
        if self.model not in PRODUCT_MODELS:
            raise ValueError("--auto-serve wymaga --model z listy przypiętych modeli")
        if self.sleep_idle_seconds < 1:
            raise ValueError("--sleep-idle-seconds musi być >= 1")
        program = Path(self.llama_server).expanduser()
        if "/" in self.llama_server and not program.is_absolute():
            raise ValueError("--llama-server musi być pełną ścieżką albo samą nazwą programu")
        object.__setattr__(self, "llama_server", str(program))
        object.__setattr__(self, "models_dir", self.models_dir.expanduser().absolute())
        if self.lora is not None:
            object.__setattr__(self, "lora", self.lora.expanduser().absolute())

    @property
    def log_path(self) -> Path:
        return state_dir() / f"serve-{self.port}.log"

    def ensure(self) -> None:
        """Wraca, gdy na porcie odpowiada ten model; w razie potrzeby go uruchamia."""
        deadline = time.monotonic() + self.start_timeout_s
        expected = served_name(self.model, self.lora)
        if self._state(expected) == "ready":
            return
        with self._start_lock(deadline):
            self._start_or_wait(expected, deadline)

    def _state(self, expected: str) -> Literal["ready", "loading", "absent"]:
        try:
            found = served_model(self.port)
        except ModelLoading:
            return "loading"
        if found is None:
            return "absent"
        if found != expected:
            raise ModelError(f"na porcie {self.port} działa inny model, oczekiwano {expected}")
        return "ready"

    @contextmanager
    def _start_lock(self, deadline: float) -> Iterator[None]:
        path = lock_path(self.port)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w") as lock:
            while True:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() > deadline:
                        raise ModelError(
                            f"inny klient od {self.start_timeout_s:.0f} s uruchamia model "
                            f"na porcie {self.port}"
                        ) from None
                    time.sleep(_POLL_S)
            yield

    def _start_or_wait(self, expected: str, deadline: float) -> None:
        proc: subprocess.Popen[bytes] | None = None
        ready = False
        try:
            while (state := self._state(expected)) != "ready":
                if state == "absent":
                    if proc is None:
                        proc = self._spawn()
                    elif proc.poll() is not None:
                        raise ModelError(f"model nie wystartował: {self._last_log_line()}")
                if time.monotonic() > deadline:
                    raise ModelError(self._timeout_reason(proc))
                time.sleep(_POLL_S)
            ready = True
        finally:
            if proc is not None and not ready:
                proc.terminate()
                proc.wait()

    def _spawn(self) -> subprocess.Popen[bytes]:
        with self.log_path.open("w") as log:
            return subprocess.Popen(
                serve_command(self),
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                cwd=state_dir(),
                start_new_session=True,
            )

    def _timeout_reason(self, proc: subprocess.Popen[bytes] | None) -> str:
        if proc is None:
            return f"serwer na porcie {self.port} wciąż wczytuje model"
        return f"model nie wstał w {self.start_timeout_s:.0f} s; {self.log_path}"

    def _last_log_line(self) -> str:
        lines = self.log_path.read_text(encoding="utf-8", errors="replace").split("\n")
        last = next((line for line in reversed(lines) if line.strip()), str(self.log_path))
        return last[:_MAX_REASON_CHARS]


def serve_command(config: AutoServe) -> list[str]:
    command = [
        sys.executable,
        "-I",
        "-m",
        "anna_grep.cli",
        "serve",
        "--model",
        config.model,
        "--port",
        str(config.port),
        "--llama-server",
        config.llama_server,
        "--models-dir",
        str(config.models_dir),
        "--log",
        str(state_dir() / f"llama-server-{config.port}.log"),
        "--sleep-idle-seconds",
        str(config.sleep_idle_seconds),
    ]
    if config.lora is not None:
        command += ["--lora", str(config.lora)]
    return command
