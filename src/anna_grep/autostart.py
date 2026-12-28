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

from anna_grep.agent.llama import PRODUCT_MODELS, ModelError, served_model
from anna_grep.serve import DEFAULT_MODELS_DIR, port_in_use, served_name

DEFAULT_SLEEP_IDLE_S = 600
_POLL_S = 0.25


@dataclass(frozen=True)
class AutoServe:
    model: str
    port: int
    llama_server: str = "llama-server"
    lora: Path | None = None
    models_dir: Path = DEFAULT_MODELS_DIR
    sleep_idle_seconds: int = DEFAULT_SLEEP_IDLE_S
    start_timeout_s: float = 120.0

    def __post_init__(self) -> None:
        if self.model not in PRODUCT_MODELS:
            raise ValueError("--auto-serve wymaga --model z listy przypiętych modeli")
        if self.sleep_idle_seconds < 1:
            raise ValueError("--sleep-idle-seconds musi być >= 1")
        object.__setattr__(self, "models_dir", self.models_dir.expanduser().absolute())
        if self.lora is not None:
            object.__setattr__(self, "lora", self.lora.expanduser().absolute())

    @property
    def log_path(self) -> Path:
        return self.models_dir.parent / f"serve-{self.port}.log"

    def ensure(self) -> None:
        """Wraca, gdy na porcie odpowiada ten model; w razie potrzeby go uruchamia."""
        if self._is_ready():
            return
        with self._start_lock():
            if self._is_ready():
                return
            if port_in_use(self.port):
                self._wait_until_ready(None)
            else:
                self._start()

    def _is_ready(self) -> bool:
        found = served_model(f"http://127.0.0.1:{self.port}")
        expected = served_name(self.model, self.lora)
        if found is not None and found != expected:
            raise ModelError(
                f"na porcie {self.port} działa inny model ({found}), oczekiwano {expected}"
            )
        return found is not None

    @contextmanager
    def _start_lock(self) -> Iterator[None]:
        lock_path = self.log_path.with_suffix(".lock")
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def _start(self) -> None:
        with self.log_path.open("w") as log:
            proc = subprocess.Popen(
                serve_command(self),
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        ready = False
        try:
            self._wait_until_ready(proc)
            ready = True
        finally:
            if not ready:
                proc.terminate()
                proc.wait()

    def _wait_until_ready(self, proc: subprocess.Popen[bytes] | None) -> None:
        deadline = time.monotonic() + self.start_timeout_s
        while not self._is_ready():
            if proc is not None and proc.poll() is not None:
                raise ModelError(f"model nie wystartował: {self._last_log_line()}")
            if time.monotonic() > deadline:
                raise ModelError(f"model nie wstał w {self.start_timeout_s:.0f} s; {self.log_path}")
            time.sleep(_POLL_S)

    def _last_log_line(self) -> str:
        lines = self.log_path.read_text(encoding="utf-8", errors="replace").split("\n")
        return next((line for line in reversed(lines) if line.strip()), str(self.log_path))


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
        "--sleep-idle-seconds",
        str(config.sleep_idle_seconds),
    ]
    if config.lora is not None:
        command += ["--lora", str(config.lora)]
    return command
