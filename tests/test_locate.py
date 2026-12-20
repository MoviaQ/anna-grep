from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from anna_grep.agent.loop import AssistantTurn, PolicyError, ToolCall, ToolChoice
from anna_grep.cli import main
from anna_grep.locate import (
    SCHEMA_VERSION,
    locate,
    resolve_model_config,
    validate_loopback_url,
)


def _make_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "app.py").write_text(
        "def compute_invoice_total(items):\n"
        "    total = 0\n"
        "    for item in items:\n"
        "        total += item\n"
        "    return total\n",
        encoding="utf-8",
    )
    (repo / "helpers.py").write_text(
        "def format_currency(amount):\n    return f'{amount:.2f}'\n",
        encoding="utf-8",
    )
    return repo


class _FakePolicy:
    def __init__(self, reply: AssistantTurn | Exception) -> None:
        self.reply = reply

    def __call__(
        self,
        messages: list[dict],
        tools: list[dict],
        tool_choice: ToolChoice,
    ) -> AssistantTurn:
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def _finish_turn(locations: list[dict]) -> AssistantTurn:
    return AssistantTurn(
        content="",
        tool_calls=[
            ToolCall(
                id="c1",
                name="finish",
                arguments=json.dumps({"locations": locations}),
            )
        ],
    )


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("http://127.0.0.1:8080", "http://127.0.0.1:8080"),
        ("http://localhost:8080/", "http://127.0.0.1:8080"),
        ("http://LOCALHOST:8081/llama/", "http://127.0.0.1:8081/llama"),
        ("http://127.0.0.1", "http://127.0.0.1:80"),
    ],
)
def test_validate_loopback_url_accepts_local_http(raw: str, expected: str) -> None:
    assert validate_loopback_url(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "   ",
        "https://127.0.0.1:8080",
        "http://example.com:8080",
        "http://192.168.1.10:8080",
        "http://user:pass@127.0.0.1:8080",
        "http://127.0.0.1:8080?x=1",
        "http://127.0.0.1:8080#frag",
        "http://127.0.0.1:99999",
        "http://127.0.0.1:0",
    ],
)
def test_validate_loopback_url_rejects_unsafe_or_invalid(raw: str) -> None:
    with pytest.raises(ValueError):
        validate_loopback_url(raw)


def test_resolve_model_config() -> None:
    version, prefill = resolve_model_config("minicpm5-2b-q4_k_s", None)
    assert version == "anna-grep:minicpm5-2b-q4_k_s"
    assert prefill == '<function name="finish">'

    assert resolve_model_config("my-model", "<call>") == ("custom:my-model", "<call>")
    assert resolve_model_config(None, "<call>") == ("custom:llama-server", "<call>")

    with pytest.raises(ValueError, match="nie pasuje"):
        resolve_model_config("minicpm5-2b-q4_k_s", "<wrong>")
    with pytest.raises(ValueError, match="nieznany model"):
        resolve_model_config("unknown-model", None)
    with pytest.raises(ValueError, match="podaj --model"):
        resolve_model_config(None, None)
    with pytest.raises(ValueError, match="pusty"):
        resolve_model_config("   ", None)


def test_locate_agent_file_paths_contract(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    policy = _FakePolicy(_finish_turn([{"path": "app.py", "start_line": 1, "end_line": 5}]))
    result = locate(repo, "Bug in compute_invoice_total", mode="agent", policy=policy)

    assert result.status == "ok"
    assert result.reason is None
    assert result.mode == "agent"
    assert result.schema_version == SCHEMA_VERSION
    assert result.truncated is False
    assert result.omitted_lines == 0
    assert result.truncated_snippets is False
    assert result.omitted_chars == 0
    assert result.latency_ms >= 0
    data = json.loads(result.to_json())
    assert data["items"] == [
        {
            "kind": "file_path",
            "source": "anna-grep",
            "path": "app.py",
            "start_line": 1,
            "end_line": 5,
            "content": "",
        }
    ]
    assert set(data["stats"]) == {
        "turns",
        "tool_turns",
        "budget_violations",
        "answer_lines_seen",
        "answer_lines_total",
    }


def test_locate_agent_snippets_and_char_budget(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    policy = _FakePolicy(
        _finish_turn(
            [
                {"path": "app.py", "start_line": 1, "end_line": 5},
                {"path": "helpers.py", "start_line": 1, "end_line": 2},
            ]
        )
    )
    full = locate(
        repo,
        "Bug in compute_invoice_total",
        mode="agent",
        include_snippets=True,
        policy=policy,
    )
    assert full.status == "ok"
    assert [i.kind for i in full.items] == ["file_slice", "file_slice"]
    assert full.items[0].content.startswith("1: def compute_invoice_total(items):")
    assert full.truncated_snippets is False

    # Budżet mieści tylko dwie pierwsze linie `app.py` (36 + 1 + 16 = 53 znaki).
    tight = locate(
        repo,
        "Bug in compute_invoice_total",
        mode="agent",
        include_snippets=True,
        max_snippet_chars=55,
        policy=policy,
    )
    assert tight.status == "ok"
    assert tight.truncated_snippets is True
    assert tight.omitted_chars > 0
    assert len(tight.items) == 1
    assert tight.items[0].path == "app.py"
    assert tight.items[0].start_line == 1
    assert tight.items[0].end_line == 2
    assert len(tight.items[0].content) <= 55

    # Budżet za mały na choćby jedną linię daje jawną abstynencję.
    tiny = locate(
        repo,
        "Bug in compute_invoice_total",
        mode="agent",
        include_snippets=True,
        max_snippet_chars=5,
        policy=policy,
    )
    assert tiny.status == "abstained"
    assert tiny.reason == "snippet_budget_exceeded"
    assert tiny.items == []
    assert tiny.truncated_snippets is True


def test_locate_agent_truncation_abstain_and_failure(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    two_files = _FakePolicy(
        _finish_turn(
            [
                {"path": "app.py", "start_line": 1, "end_line": 5},
                {"path": "helpers.py", "start_line": 1, "end_line": 2},
            ]
        )
    )
    clipped = locate(repo, "Bug", mode="agent", max_files=1, max_lines=3, policy=two_files)
    assert clipped.status == "ok"
    assert clipped.truncated is True
    assert clipped.omitted_lines == 4
    assert len(clipped.items) == 1
    assert clipped.items[0].end_line == 3

    empty = locate(
        repo,
        "Bug",
        mode="agent",
        policy=_FakePolicy(_finish_turn([{"path": "missing.py", "start_line": 1, "end_line": 1}])),
    )
    assert empty.status == "abstained"
    assert empty.reason == "no_matches"
    assert empty.items == []
    assert len(empty.rejected) == 1

    failed = locate(repo, "Bug", mode="agent", policy=_FakePolicy(PolicyError("serwer padł")))
    assert failed.status == "failed"
    assert failed.reason == "błąd modelu: serwer padł"
    assert failed.items == []


def test_locate_agent_against_loopback_http_server(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    seen_bodies: list[dict] = []

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers["Content-Length"])
            seen_bodies.append(json.loads(self.rfile.read(length)))
            payload = {
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call-1",
                                    "function": {
                                        "name": "finish",
                                        "arguments": json.dumps(
                                            {
                                                "locations": [
                                                    {
                                                        "path": "app.py",
                                                        "start_line": 1,
                                                        "end_line": 5,
                                                    }
                                                ]
                                            }
                                        ),
                                    },
                                }
                            ],
                        },
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20},
            }
            data = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args: object) -> None:
            return

    httpd = HTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = httpd.server_address[:2]
        result = locate(
            repo,
            "Fix compute_invoice_total",
            mode="agent",
            llama_url=f"http://localhost:{port}",
            model="qwen3-1.7b-q4_k_m",
            include_snippets=True,
            timeout_s=5.0,
        )
    finally:
        httpd.shutdown()
        httpd.server_close()

    assert result.status == "ok"
    assert result.model_version == "anna-grep:qwen3-1.7b-q4_k_m"
    assert result.items[0].path == "app.py"
    assert result.items[0].kind == "file_slice"
    assert seen_bodies[0]["cache_prompt"] is True
    assert host == "127.0.0.1"


def test_locate_rg_mode_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _make_repo(tmp_path)

    hit = locate(repo, "Bug in `compute_invoice_total`", mode="rg", include_snippets=True)
    assert hit.status == "ok"
    assert hit.model_version == "rg-baseline"
    assert hit.items[0].path == "app.py"
    assert hit.items[0].kind == "file_slice"

    miss = locate(repo, "no identifiers here at all", mode="rg")
    assert miss.status == "abstained"
    assert miss.reason == "no_matches"

    # CLI ze stdin (`--query -`) i kodem wyjścia 0.
    monkeypatch.setattr("sys.stdin", type("S", (), {"read": lambda self: "`format_currency`"})())
    code = main(
        [
            "locate",
            "--workspace",
            str(repo),
            "--query",
            "-",
            "--mode",
            "rg",
            "--no-line-limit",
        ]
    )
    assert code == 0
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "ok"
    assert out["items"][0]["path"] == "helpers.py"

    # CLI w trybie agent z niedostępnym portem zwraca exit 1 i poprawny JSON `failed`.
    code_fail = main(
        [
            "locate",
            "--workspace",
            str(repo),
            "--query",
            "Bug in app",
            "--mode",
            "agent",
            "--llama-url",
            "http://127.0.0.1:9",
            "--model",
            "qwen3-1.7b-q4_k_m",
            "--timeout",
            "1",
        ]
    )
    assert code_fail == 1
    out_fail = json.loads(capsys.readouterr().out)
    assert out_fail["status"] == "failed"

    # CLI z adresem spoza loopback zwraca exit 2 i komunikat na stderr.
    code_bad = main(
        [
            "locate",
            "--workspace",
            str(repo),
            "--query",
            "Bug",
            "--llama-url",
            "http://example.com:8080",
            "--model",
            "qwen3-1.7b-q4_k_m",
        ]
    )
    assert code_bad == 2
    assert "127.0.0.1" in capsys.readouterr().err


def test_locate_input_validation(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    with pytest.raises(ValueError, match="niepustym"):
        locate(repo, "   ", mode="rg")
    with pytest.raises(ValueError, match="nie istnieje"):
        locate(tmp_path / "missing", "q", mode="rg")
    with pytest.raises(ValueError, match="llama_url"):
        locate(repo, "q", mode="agent")
    with pytest.raises(ValueError, match="max_files"):
        locate(repo, "q", mode="rg", max_files=0)
    with pytest.raises(ValueError, match="timeout_s"):
        locate(repo, "q", mode="rg", timeout_s=0)
