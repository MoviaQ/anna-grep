"""`anna-grep serve`: przypięty model na lokalnym `llama-server`, do Ctrl+C, SIGTERM albo SIGHUP.

Ustawienia serwera jak w D-033. Na `stdout` jeden wiersz JSON, gdy serwer jest gotowy.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import signal
import socket
import sys
from pathlib import Path
from types import FrameType

from anna_grep.agent.llama import (
    D033_CONTEXT,
    DEFAULT_MODEL,
    ModelError,
    ServerConfig,
    fetch_model,
    lora_server_args,
    running_llama_server,
)

DEFAULT_PORT = 8080
DEFAULT_MODELS_DIR = Path("~/.cache/anna-grep/models")

_STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)


class _Stop(BaseException):
    pass


def _stop(_signum: int, _frame: FrameType | None) -> None:
    raise _Stop


def _port_in_use(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(1)
        return s.connect_ex(("127.0.0.1", port)) == 0


def served_name(model_key: str, lora: Path | None, lora_scale: float = 1.0) -> str:
    name = f"anna-grep:{model_key}"
    if lora is not None:
        with lora.open("rb") as adapter:
            name += f"+{hashlib.file_digest(adapter, 'sha256').hexdigest()[:12]}"
    if lora_scale != 1.0:
        name += f"@{lora_scale}"
    return name


def serve(
    model_key: str = DEFAULT_MODEL,
    *,
    lora: Path | None = None,
    lora_scale: float = 1.0,
    port: int = DEFAULT_PORT,
    llama_server: str = "llama-server",
    llama_quantize: str | None = None,
    models_dir: Path = DEFAULT_MODELS_DIR,
    context: int = D033_CONTEXT,
    threads: int | None = None,
    log_path: Path | None = None,
    sleep_idle_seconds: int | None = None,
) -> int:
    """Kod wyjścia: 0 po sygnale zatrzymania, 1 po awarii pobierania albo serwera."""
    if not 1 <= port <= 65535:
        raise ValueError("--port musi być z zakresu 1-65535")
    threads = threads if threads is not None else os.cpu_count() or 1
    if context < 1 or threads < 1:
        raise ValueError("--context i --threads muszą być >= 1")
    if sleep_idle_seconds is not None and sleep_idle_seconds < 1:
        raise ValueError("--sleep-idle-seconds musi być >= 1")
    if not math.isfinite(lora_scale):
        raise ValueError("--lora-scale musi być skończoną liczbą")
    if lora is None and lora_scale != 1.0:
        raise ValueError("--lora-scale wymaga --lora")
    if lora is not None and not lora.is_file():
        raise ValueError(f"--lora: nie ma pliku {lora}")
    binary = shutil.which(llama_server)
    if binary is None:
        raise ValueError(f"nie znaleziono programu {llama_server!r}; podaj --llama-server")
    if _port_in_use(port):
        raise ValueError(f"port {port} jest zajęty; zatrzymaj tamten program albo podaj --port")

    models_dir = models_dir.expanduser()
    log_path = log_path or models_dir.parent / f"llama-server-{port}.log"
    extra = ("--alias", served_name(model_key, lora, lora_scale))
    if lora is not None:
        extra += lora_server_args(lora, lora_scale)
    if sleep_idle_seconds is not None:
        extra += ("--sleep-idle-seconds", str(sleep_idle_seconds))
    config = ServerConfig(context=context, threads=threads, extra_args=extra)

    previous = {sig: signal.signal(sig, _stop) for sig in _STOP_SIGNALS}
    try:
        model = fetch_model(model_key, models_dir, llama_quantize)
        with running_llama_server(binary, model, config, log_path, port=port) as (url, proc):
            ready = {
                "llama_url": url,
                "model": model_key,
                "lora": None if lora is None else str(lora),
                "log": str(log_path),
            }
            print(json.dumps(ready, ensure_ascii=False), flush=True)
            print("Serwer działa; Ctrl+C zatrzymuje.", file=sys.stderr, flush=True)
            code = proc.wait()
            raise ModelError(f"llama-server zakończył się kodem {code}; {log_path}")
    except _Stop:
        return 0
    except (ModelError, OSError) as exc:
        print(f"anna-grep error: {exc}", file=sys.stderr)
        return 1
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
