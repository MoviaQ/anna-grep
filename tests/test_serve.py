"""`anna-grep serve`: start i zatrzymanie llama-server z CLI (z atrapą serwera)."""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

from anna_grep import cli, serve

MODEL = "minicpm5-2b-q4_k_s"

FAKE_SERVER = """
import json, os, signal, sys
from http.server import BaseHTTPRequestHandler, HTTPServer

args = sys.argv[1:]
if os.environ.get("FAKE_IGNORE_TERM"):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
with open(os.environ["FAKE_STATE"], "w") as fh:
    json.dump({"args": args, "pid": os.getpid()}, fh)
if os.environ.get("FAKE_EXIT_AFTER_HEALTH") == "boot":
    sys.exit(3)

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        if self.path == "/v1/models":
            name = args[args.index("--alias") + 1]
            self.wfile.write(json.dumps({"data": [{"id": name}]}).encode())
        if os.environ.get("FAKE_EXIT_AFTER_HEALTH") == "ready":
            self.wfile.flush()
            os._exit(7)

    def log_message(self, *args):
        pass

HTTPServer(("127.0.0.1", int(args[args.index("--port") + 1])), Handler).serve_forever()
"""

RUNNER = """
import sys
from pathlib import Path
from anna_grep import cli, serve

serve.fetch_model = lambda key, models_dir, quantize=None: Path(sys.argv[1])
raise SystemExit(cli.main(sys.argv[2:]))
"""


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _fake_server(tmp_path: Path) -> Path:
    script = tmp_path / "fake_server.py"
    script.write_text(FAKE_SERVER)
    wrapper = tmp_path / "llama-server"
    wrapper.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n')
    wrapper.chmod(0o755)
    return wrapper


def _argv(tmp_path: Path, port: int, *extra: str) -> list[str]:
    return [
        "serve",
        "--model",
        MODEL,
        "--llama-server",
        str(_fake_server(tmp_path)),
        "--port",
        str(port),
        "--log",
        str(tmp_path / "server.log"),
        *extra,
    ]


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


@pytest.fixture
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "state.json"
    monkeypatch.setenv("FAKE_STATE", str(path))
    monkeypatch.delenv("FAKE_EXIT_AFTER_HEALTH", raising=False)
    monkeypatch.delenv("FAKE_IGNORE_TERM", raising=False)
    monkeypatch.setattr(serve, "fetch_model", lambda *a, **k: tmp_path / "m.gguf")
    return path


def test_serve_passes_alias_and_sleep(
    tmp_path: Path, state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_EXIT_AFTER_HEALTH", "ready")
    adapter = tmp_path / "adapter.gguf"
    adapter.write_bytes(b"x")
    argv = _argv(tmp_path, _free_port(), "--lora", str(adapter), "--sleep-idle-seconds", "600")
    cli.main(argv)
    args = json.loads(state.read_text())["args"]
    assert args[args.index("--alias") + 1] == f"anna-grep:{MODEL}+2d711642b726"
    assert args[args.index("--sleep-idle-seconds") + 1] == "600"


def test_serve_does_not_sleep_by_default(
    tmp_path: Path, state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_EXIT_AFTER_HEALTH", "ready")
    cli.main(_argv(tmp_path, _free_port()))
    assert "--sleep-idle-seconds" not in json.loads(state.read_text())["args"]


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT, signal.SIGHUP])
def test_serve_prints_url_and_stops_server_on_signal(
    tmp_path: Path, state: Path, sig: signal.Signals
) -> None:
    adapter = tmp_path / "adapter.gguf"
    adapter.write_bytes(b"x")
    port = _free_port()
    argv = _argv(tmp_path, port, "--lora", str(adapter), "--threads", "2")
    proc = subprocess.Popen(
        [sys.executable, "-c", RUNNER, str(tmp_path / "m.gguf"), *argv],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout is not None
        ready = json.loads(proc.stdout.readline())
        assert ready["llama_url"] == f"http://127.0.0.1:{port}"
        assert ready["model"] == MODEL
        with urllib.request.urlopen(f"{ready['llama_url']}/health", timeout=5) as response:
            assert response.status == 200
        seen = json.loads(state.read_text())
        args = seen["args"]
        assert args[args.index("--host") + 1] == "127.0.0.1"
        assert args[args.index("--ctx-size") + 1] == "32768"
        assert args[args.index("--threads") + 1] == "2"
        assert args[args.index("--lora") + 1] == str(adapter)
        proc.send_signal(sig)
        assert proc.wait(timeout=30) == 0
        deadline = time.monotonic() + 10
        while _alive(seen["pid"]) and time.monotonic() < deadline:
            time.sleep(0.1)
        assert not _alive(seen["pid"])
    finally:
        proc.kill()
        proc.wait()


def test_serve_second_signal_kills_server_that_ignores_sigterm(
    tmp_path: Path, state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_IGNORE_TERM", "1")
    proc = subprocess.Popen(
        [sys.executable, "-c", RUNNER, str(tmp_path / "m.gguf"), *_argv(tmp_path, _free_port())],
        stdout=subprocess.PIPE,
        text=True,
    )
    child = None
    try:
        assert proc.stdout is not None
        proc.stdout.readline()
        child = json.loads(state.read_text())["pid"]
        proc.send_signal(signal.SIGTERM)
        time.sleep(0.5)
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=10) == 0
        assert not _alive(child)
    finally:
        proc.kill()
        proc.wait()
        if child is not None and _alive(child):
            os.kill(child, signal.SIGKILL)


def test_serve_passes_lora_scale(
    tmp_path: Path, state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_EXIT_AFTER_HEALTH", "boot")
    adapter = tmp_path / "adapter.gguf"
    adapter.write_bytes(b"x")
    cli.main(_argv(tmp_path, _free_port(), "--lora", str(adapter), "--lora-scale", "0.5"))
    args = json.loads(state.read_text())["args"]
    assert args[args.index("--lora-scaled") + 1] == f"{adapter}:0.5"


@pytest.mark.parametrize(("when", "code"), [("boot", 3), ("ready", 7)])
def test_serve_fails_when_server_dies(
    tmp_path: Path,
    state: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    when: str,
    code: int,
) -> None:
    monkeypatch.setenv("FAKE_EXIT_AFTER_HEALTH", when)
    assert cli.main(_argv(tmp_path, _free_port())) == 1
    assert f"kodem {code}" in capsys.readouterr().err


def test_serve_refuses_busy_port(
    tmp_path: Path, state: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with socket.socket() as other:
        other.bind(("127.0.0.1", 0))
        other.listen()
        assert cli.main(_argv(tmp_path, other.getsockname()[1])) == 2
    assert "zajęty" in capsys.readouterr().err
    assert not state.exists()


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (("--lora", "brak.gguf"), "--lora: nie ma pliku"),
        (("--lora-scale", "0.5"), "--lora-scale wymaga --lora"),
        (("--llama-server", "brak-takiego-programu"), "nie znaleziono"),
        (("--port", "0"), "--port"),
        (("--context", "0"), "muszą być >= 1"),
        (("--threads", "0"), "muszą być >= 1"),
        (("--lora-scale", "nan"), "skończoną liczbą"),
    ],
)
def test_serve_rejects_bad_arguments(
    tmp_path: Path,
    state: Path,
    capsys: pytest.CaptureFixture[str],
    extra: tuple[str, ...],
    message: str,
) -> None:
    assert cli.main(_argv(tmp_path, _free_port(), *extra)) == 2
    assert message in capsys.readouterr().err
    assert not state.exists()


def test_serve_does_not_offer_reference_only_models() -> None:
    with pytest.raises(SystemExit) as exc:
        cli.build_parser().parse_args(["serve", "--model", "colgrep-agent-2b-q8_0"])
    assert exc.value.code == 2


def test_serve_defaults_to_trained_model() -> None:
    from anna_grep.agent.llama import DEFAULT_MODEL

    args = cli.build_parser().parse_args(["serve"])
    assert args.model == DEFAULT_MODEL
