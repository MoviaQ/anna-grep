from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from anna_grep import locate as locate_mod
from anna_grep.agent.loop import (
    NO_VALID_LOCATIONS,
    AssistantTurn,
    Episode,
    PolicyError,
    ToolCall,
    ToolChoice,
)
from anna_grep.answer import Location
from anna_grep.cli import main
from anna_grep.limits import RG_LIMITS
from anna_grep.locate import (
    SCHEMA_VERSION,
    LocateOptions,
    LocateStats,
    _finalize_result,
    _run_agent,
    locate,
    resolve_model_config,
    validate_loopback_url,
)
from anna_grep.tools import RepoTools, ToolError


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
    ("raw", "expected"),
    [
        ("", "niepustym"),
        ("   ", "niepustym"),
        ("https://127.0.0.1:8080", "http://"),
        ("http://example.com:8080", "127.0.0.1 lub localhost"),
        ("http://192.168.1.10:8080", "127.0.0.1 lub localhost"),
        ("http://user:secret@127.0.0.1:8080?api_key=SECRET", "poświadczeń"),
        ("http://@127.0.0.1:8080", "poświadczeń"),
        ("http://127.0.0.1:8080?", "poświadczeń"),
        ("http://127.0.0.1:8080#", "poświadczeń"),
        ("http://127.0.0.1:8080?x=1", "poświadczeń"),
        ("http://127.0.0.1:8080#frag", "poświadczeń"),
        ("http://127.0.0.1:8080/a b", "białych znaków"),
        ("http://127.0.0.1:8080/a\nb", "białych znaków"),
        ("http://127.0.0.1:99999", "nieprawidłowy port w llama_url"),
        ("http://127.0.0.1:0", "nieprawidłowy port w llama_url"),
        ("http://127.0.0.1:abc", "nieprawidłowy port w llama_url"),
    ],
)
def test_validate_loopback_url_rejects_unsafe_or_invalid(raw: str, expected: str) -> None:
    with pytest.raises(ValueError, match=expected) as exc_info:
        validate_loopback_url(raw)
    msg = str(exc_info.value)
    assert "SECRET" not in msg and "secret" not in msg and "example.com" not in msg


def test_resolve_model_config() -> None:
    from anna_grep.agent.llama import DEFAULT_MODEL, MODELS

    version, prefill = resolve_model_config("minicpm5-2b-q4_k_s", None)
    assert version == "anna-grep:minicpm5-2b-q4_k_s"
    assert prefill == '<function name="finish">'

    assert resolve_model_config(None, None) == (
        f"anna-grep:{DEFAULT_MODEL}",
        MODELS[DEFAULT_MODEL].answer_prefill,
    )
    assert resolve_model_config("my-model", "<call>") == ("custom:my-model", "<call>")
    assert resolve_model_config(None, "<call>") == ("custom:llama-server", "<call>")

    with pytest.raises(ValueError, match="nie pasuje"):
        resolve_model_config("minicpm5-2b-q4_k_s", "<wrong>")
    with pytest.raises(ValueError, match="nieznany model"):
        resolve_model_config("unknown-model", None)
    with pytest.raises(ValueError, match="podaj --model"):
        resolve_model_config(None, "")
    with pytest.raises(ValueError, match="pusty"):
        resolve_model_config("   ", None)


def test_locate_uses_default_model_and_turn_token_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from anna_grep import locate as locate_mod
    from anna_grep.agent.llama import DEFAULT_MODEL

    repo = _make_repo(tmp_path)
    captured: list[dict[str, object]] = []

    class _SpyPolicy:
        def __init__(self, **kwargs: object) -> None:
            captured.append(kwargs)

        def __call__(self, *_args: object, **_kwargs: object) -> object:
            return _finish_turn([{"path": "app.py", "start_line": 1, "end_line": 5}])

    monkeypatch.setattr(locate_mod, "LlamaServerPolicy", _SpyPolicy)
    res = locate(repo, "Bug in compute_invoice_total", llama_url="http://127.0.0.1:8080")
    assert res.status == "ok"
    assert res.model_version == f"anna-grep:{DEFAULT_MODEL}"
    assert captured[0]["tool_turn_tokens"] == 512

    res_override = locate(
        repo,
        "Bug in compute_invoice_total",
        llama_url="http://127.0.0.1:8080",
        options=LocateOptions(tool_turn_tokens=256),
    )
    assert res_override.status == "ok"
    assert captured[1]["tool_turn_tokens"] == 256

    with pytest.raises(ValueError, match="tool_turn_tokens"):
        LocateOptions(tool_turn_tokens=0)


def test_locate_agent_file_paths_contract(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    policy = _FakePolicy(_finish_turn([{"path": "app.py", "start_line": 1, "end_line": 5}]))
    result = _run_agent(
        repo, "Bug in compute_invoice_total", policy, "test:model", LocateOptions(), 0.0
    )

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
    full = _run_agent(
        repo,
        "Bug in compute_invoice_total",
        policy,
        "test:model",
        LocateOptions(include_snippets=True),
        0.0,
    )
    assert full.status == "ok"
    assert [i.kind for i in full.items] == ["file_slice", "file_slice"]
    assert full.items[0].content.startswith("1: def compute_invoice_total(items):")
    assert full.truncated_snippets is False

    tight = _run_agent(
        repo,
        "Bug in compute_invoice_total",
        policy,
        "test:model",
        LocateOptions(include_snippets=True, max_snippet_chars=55),
        0.0,
    )
    assert tight.status == "ok"
    assert tight.truncated_snippets is True
    assert tight.omitted_chars > 0
    assert len(tight.items) == 1
    assert tight.items[0].path == "app.py"
    assert tight.items[0].start_line == 1
    assert tight.items[0].end_line == 2
    assert len(tight.items[0].content) <= 55

    tiny = _run_agent(
        repo,
        "Bug in compute_invoice_total",
        policy,
        "test:model",
        LocateOptions(include_snippets=True, max_snippet_chars=5),
        0.0,
    )
    assert tiny.status == "abstained"
    assert tiny.reason == "snippet_budget_exceeded"
    assert tiny.items == []
    assert tiny.truncated_snippets is True


def test_locate_agent_truncation_abstain_and_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _make_repo(tmp_path)
    two_files = _FakePolicy(
        _finish_turn(
            [
                {"path": "app.py", "start_line": 1, "end_line": 5},
                {"path": "helpers.py", "start_line": 1, "end_line": 2},
            ]
        )
    )
    clipped = _run_agent(
        repo, "Bug", two_files, "test:model", LocateOptions(max_files=1, max_lines=3), 0.0
    )
    assert clipped.status == "ok"
    assert clipped.truncated is True
    assert clipped.omitted_lines == 4
    assert len(clipped.items) == 1
    assert clipped.items[0].end_line == 3

    empty = _run_agent(
        repo,
        "Bug",
        _FakePolicy(_finish_turn([{"path": "missing.py", "start_line": 1, "end_line": 1}])),
        "test:model",
        LocateOptions(),
        0.0,
    )
    assert empty.status == "abstained"
    assert empty.reason == "no_matches"
    assert empty.items == []
    assert len(empty.rejected) == 1

    def _fake_episode(*_args: object, **_kwargs: object) -> Episode:
        return Episode(
            status="failed",
            reason="zmieniony komunikat",
            reason_code=NO_VALID_LOCATIONS,
            locations=[],
            rejected=[],
            turns=[],
            answer_lines_seen=0,
            answer_lines_total=0,
            messages=[],
        )

    monkeypatch.setattr(locate_mod, "run_episode", _fake_episode)
    abstained = _run_agent(
        repo, "Bug", _FakePolicy(_finish_turn([])), "test:model", LocateOptions(), 0.0
    )
    assert abstained.status == "abstained"
    assert abstained.reason == "no_matches"

    monkeypatch.undo()
    failed = _run_agent(
        repo, "Bug", _FakePolicy(PolicyError("serwer padł")), "test:model", LocateOptions(), 0.0
    )
    assert failed.status == "failed"
    assert failed.reason == "błąd modelu: serwer padł"
    assert failed.items == []


def test_snippet_errors_return_failed_instead_of_escaping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = _make_repo(tmp_path)
    tools = RepoTools(repo, RG_LIMITS)

    oob = _finalize_result(
        mode="rg",
        model_version="rg-baseline",
        locations=[Location("app.py", 1, 999)],
        rejected=[],
        tools=tools,
        options=LocateOptions(include_snippets=True),
        started=time.perf_counter(),
        stats=LocateStats(),
    )
    assert oob.status == "failed"
    assert "poza plikiem" in (oob.reason or "")

    def _boom(self: RepoTools, rel_path: str) -> list[str]:
        raise ToolError("plik zniknął")

    monkeypatch.setattr(
        locate_mod,
        "run_rg_baseline",
        lambda _tools, _query, *, multilang=False: type(
            "R", (), {"locations": [Location("app.py", 1, 2)]}
        )(),
    )
    monkeypatch.setattr(RepoTools, "read_lines", _boom)
    code = main(
        [
            "locate",
            "--workspace",
            str(repo),
            "--query",
            "Bug in `app`",
            "--mode",
            "rg",
            "--include-snippets",
        ]
    )
    assert code == 1
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "failed"
    assert "plik zniknął" in out["reason"]


def test_rg_mode_does_not_reread_files_for_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _make_repo(tmp_path)
    reads: dict[str, int] = {}
    orig_read_lines = RepoTools.read_lines

    def _counting_read(self: RepoTools, rel_path: str) -> list[str]:
        reads[rel_path] = reads.get(rel_path, 0) + 1
        return orig_read_lines(self, rel_path)

    monkeypatch.setattr(RepoTools, "read_lines", _counting_read)
    result = locate(
        repo,
        "Bug in `compute_invoice_total`",
        mode="rg",
        options=LocateOptions(include_snippets=True),
    )
    assert result.status == "ok"
    assert reads == {"app.py": 2}


def test_agent_mode_enables_frozen_grep_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _make_repo(tmp_path)
    seen: list[tuple[bool, bool, bool]] = []
    real_run_episode = locate_mod.run_episode

    def _capture(policy, tools, query, budget, **kwargs):
        seen.append((tools.grep_scope, tools.grep_rank, tools.path_hints))
        return real_run_episode(policy, tools, query, budget, **kwargs)

    monkeypatch.setattr(locate_mod, "run_episode", _capture)
    result = _run_agent(
        repo,
        "Bug in compute_invoice_total",
        _FakePolicy(_finish_turn([{"path": "app.py", "start_line": 1, "end_line": 5}])),
        "test:model",
        LocateOptions(),
        0.0,
    )
    assert result.status == "ok"
    assert seen == [(True, True, False)]


def test_agent_mode_grep_uses_rank_and_scope(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "app.py").write_text(
        "def compute_invoice_total(items):\n    needle = 1\n    return needle\n",
        encoding="utf-8",
    )
    (repo / "tests").mkdir()
    (repo / "tests" / "test_app.py").write_text(
        "def test_needle():\n    needle = 2\n    assert needle\n",
        encoding="utf-8",
    )
    replies = [
        AssistantTurn(
            content="",
            tool_calls=[
                ToolCall(
                    id="g1",
                    name="grep",
                    arguments=json.dumps({"pattern": "needle"}),
                )
            ],
        ),
        _finish_turn([{"path": "app.py", "start_line": 1, "end_line": 3}]),
    ]

    class _SequencePolicy:
        def __init__(self) -> None:
            self.messages: list[list[dict]] = []

        def __call__(self, messages: list[dict], tools: list[dict], tool_choice: ToolChoice):
            self.messages.append([dict(message) for message in messages])
            return replies.pop(0)

    policy = _SequencePolicy()
    result = _run_agent(repo, "Find needle", policy, "test:model", LocateOptions(), 0.0)
    assert result.status == "ok"
    content = next(
        message["content"] for message in policy.messages[1] if message["role"] == "tool"
    )
    assert "app.py:2:    needle = 1  [funkcja compute_invoice_total, linie 1–3]" in content
    assert content.index("app.py:2:") < content.index("tests/test_app.py:2:")


def test_rg_mode_keeps_default_grep_tools(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = _make_repo(tmp_path)
    seen: list[tuple[bool, bool, bool, bool]] = []
    real_run_rg_baseline = locate_mod.run_rg_baseline

    def _capture(tools, query, *, multilang=False):
        seen.append((tools.grep_scope, tools.grep_rank, tools.path_hints, multilang))
        return real_run_rg_baseline(tools, query, multilang=multilang)

    monkeypatch.setattr(locate_mod, "run_rg_baseline", _capture)
    result = locate(repo, "Bug in `compute_invoice_total`", mode="rg")
    assert result.status == "ok"
    assert seen == [(False, False, False, True)]


def test_locate_agent_against_loopback_http_server(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    seen_bodies: list[dict] = []

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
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

        def log_message(self, format: str, *args: object) -> None:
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
            options=LocateOptions(include_snippets=True, timeout_s=5.0),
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

    hit = locate(
        repo,
        "Bug in `compute_invoice_total`",
        mode="rg",
        options=LocateOptions(include_snippets=True),
    )
    assert hit.status == "ok"
    assert hit.model_version == "rg-baseline"
    assert hit.items[0].path == "app.py"
    assert hit.items[0].kind == "file_slice"

    miss = locate(repo, "no identifiers here at all", mode="rg")
    assert miss.status == "abstained"
    assert miss.reason == "no_matches"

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


def test_locate_rg_mode_supports_non_python_repos(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    lines = [f"export const filler{i} = {i};" for i in range(1, 31)]
    lines[14] = "export function calculateInvoiceTotal(amount: number) { return amount * 2; }"
    (tmp_path / "src" / "invoice.ts").write_text("\n".join(lines) + "\n")
    (tmp_path / "src" / "invoice.test.ts").write_text("calculateInvoiceTotal(1);\n")

    result = locate(
        tmp_path,
        "Wrong rounding in `calculateInvoiceTotal`",
        mode="rg",
        options=LocateOptions(include_snippets=True),
    )
    assert result.status == "ok"
    assert [item.path for item in result.items] == ["src/invoice.ts"]
    assert result.items[0].kind == "file_slice"
    assert result.items[0].start_line == 5
    assert result.items[0].end_line == 25
    assert "calculateInvoiceTotal" in result.items[0].content


def test_locate_input_validation(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    with pytest.raises(ValueError, match="niepustym"):
        locate(repo, "   ", mode="rg")
    with pytest.raises(ValueError, match="nie istnieje"):
        locate(tmp_path / "missing", "q", mode="rg")
    with pytest.raises(ValueError, match="llama_url"):
        locate(repo, "q", mode="agent")
    with pytest.raises(ValueError, match="max_files"):
        LocateOptions(max_files=0)
    with pytest.raises(ValueError, match="timeout_s"):
        LocateOptions(timeout_s=0)
    with pytest.raises(ValueError, match="timeout_s"):
        LocateOptions(timeout_s="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="budget"):
        LocateOptions(budget="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="limits"):
        LocateOptions(limits="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="include_snippets"):
        LocateOptions(include_snippets="no")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="timeout_s"):
        LocateOptions(timeout_s=10**400)  # type: ignore[arg-type]


def test_locate_fallback_rg_validation(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    with pytest.raises(ValueError, match="fallback"):
        locate(repo, "Bug in app", mode="rg", fallback="rg")
    with pytest.raises(ValueError, match="fallback"):
        locate(
            repo,
            "Bug in app",
            mode="agent",
            llama_url="http://127.0.0.1:8080",
            model="qwen3-1.7b-q4_k_m",
            fallback="unknown",  # type: ignore[arg-type]
        )


def test_locate_fallback_rg_triggers_on_failed(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    failed = locate(
        repo,
        "Bug in `compute_invoice_total`",
        mode="agent",
        llama_url="http://127.0.0.1:9",
        model="qwen3-1.7b-q4_k_m",
        fallback="rg",
        options=LocateOptions(timeout_s=1.0),
    )
    assert failed.status == "ok"
    assert failed.mode == "rg"
    assert failed.model_version == "rg-baseline"
    assert failed.items[0].path == "app.py"
    assert failed.fallback_used is True
    assert failed.fallback is not None
    assert failed.fallback.from_mode == "agent"
    assert failed.fallback.to_mode == "rg"
    assert failed.fallback.trigger_status == "failed"
    assert failed.fallback.trigger_reason is not None
    assert failed.fallback.trigger_model_version == "anna-grep:qwen3-1.7b-q4_k_m"
    data = json.loads(failed.to_json())
    assert data["fallback_used"] is True
    assert data["fallback"] == {
        "from_mode": "agent",
        "to_mode": "rg",
        "trigger_status": "failed",
        "trigger_reason": failed.fallback.trigger_reason,
        "trigger_model_version": "anna-grep:qwen3-1.7b-q4_k_m",
    }


def test_locate_fallback_rg_triggers_on_abstained(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _make_repo(tmp_path)
    monkeypatch.setattr(
        locate_mod,
        "_run_agent",
        lambda *_args, **_kwargs: locate_mod.LocateResult(
            status="abstained",
            reason="no_matches",
            mode="agent",
            model_version="anna-grep:qwen3-1.7b-q4_k_m",
            stats=LocateStats(turns=1),
        ),
    )
    abstained = locate(
        repo,
        "Bug in `format_currency`",
        mode="agent",
        llama_url="http://127.0.0.1:8080",
        model="qwen3-1.7b-q4_k_m",
        fallback="rg",
    )
    assert abstained.status == "ok"
    assert abstained.mode == "rg"
    assert abstained.items[0].path == "helpers.py"
    assert abstained.fallback_used is True
    assert abstained.fallback is not None
    assert abstained.fallback.trigger_status == "abstained"
    assert abstained.fallback.trigger_reason == "no_matches"


def test_locate_fallback_rg_reports_fallback_when_rg_abstains(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _make_repo(tmp_path)
    monkeypatch.setattr(
        locate_mod,
        "_run_agent",
        lambda *_args, **_kwargs: locate_mod.LocateResult(
            status="abstained",
            reason="no_matches",
            mode="agent",
            model_version="anna-grep:qwen3-1.7b-q4_k_m",
        ),
    )
    both_empty = locate(
        repo,
        "no identifiers here at all",
        mode="agent",
        llama_url="http://127.0.0.1:8080",
        model="qwen3-1.7b-q4_k_m",
        fallback="rg",
    )
    assert both_empty.status == "abstained"
    assert both_empty.reason == "no_matches"
    assert both_empty.mode == "rg"
    assert both_empty.fallback_used is True
    assert both_empty.fallback is not None
    assert both_empty.fallback.trigger_status == "abstained"


def test_locate_fallback_rg_reports_fallback_when_rg_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _make_repo(tmp_path)
    monkeypatch.setattr(
        locate_mod,
        "_run_agent",
        lambda *_args, **_kwargs: locate_mod.LocateResult(
            status="failed",
            reason="serwer padł",
            mode="agent",
            model_version="anna-grep:qwen3-1.7b-q4_k_m",
        ),
    )

    def _boom(_tools: RepoTools, _query: str, *, multilang: bool = False) -> object:
        raise ToolError("błąd rg")

    monkeypatch.setattr(locate_mod, "run_rg_baseline", _boom)
    result = locate(
        repo,
        "Bug in `compute_invoice_total`",
        mode="agent",
        llama_url="http://127.0.0.1:8080",
        model="qwen3-1.7b-q4_k_m",
        fallback="rg",
    )
    assert result.status == "failed"
    assert result.reason == "błąd rg"
    assert result.mode == "rg"
    assert result.fallback_used is True
    assert result.fallback is not None
    assert result.fallback.trigger_status == "failed"
    assert result.fallback.trigger_reason == "serwer padł"


def test_locate_fallback_rg_skipped_when_agent_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _make_repo(tmp_path)
    monkeypatch.setattr(
        locate_mod,
        "_run_agent",
        lambda *_args, **_kwargs: locate_mod.LocateResult(
            status="ok",
            reason=None,
            mode="agent",
            model_version="anna-grep:qwen3-1.7b-q4_k_m",
            items=[
                locate_mod.LocateItem(
                    kind="file_path",
                    source="anna-grep",
                    path="app.py",
                    start_line=1,
                    end_line=5,
                )
            ],
        ),
    )

    def _rg_should_not_run(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("rg fallback nie powinien się uruchomić po sukcesie agenta")

    monkeypatch.setattr(locate_mod, "run_rg_baseline", _rg_should_not_run)
    result = locate(
        repo,
        "Bug in `compute_invoice_total`",
        mode="agent",
        llama_url="http://127.0.0.1:8080",
        model="qwen3-1.7b-q4_k_m",
        fallback="rg",
    )
    assert result.status == "ok"
    assert result.mode == "agent"
    assert result.fallback_used is False
    assert result.fallback is None
    data = json.loads(result.to_json())
    assert data["fallback_used"] is False
    assert data["fallback"] is None


def test_locate_cli_fallback_rg(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = _make_repo(tmp_path)
    code = main(
        [
            "locate",
            "--workspace",
            str(repo),
            "--query",
            "Bug in `compute_invoice_total`",
            "--mode",
            "agent",
            "--llama-url",
            "http://127.0.0.1:9",
            "--model",
            "qwen3-1.7b-q4_k_m",
            "--timeout",
            "1",
            "--fallback",
            "rg",
        ]
    )
    assert code == 0
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "ok"
    assert out["mode"] == "rg"
    assert out["fallback_used"] is True
    assert out["fallback"]["from_mode"] == "agent"
    assert out["fallback"]["to_mode"] == "rg"
    assert out["fallback"]["trigger_status"] == "failed"
    assert out["items"][0]["path"] == "app.py"

    code_bad = main(
        [
            "locate",
            "--workspace",
            str(repo),
            "--query",
            "Bug",
            "--mode",
            "rg",
            "--fallback",
            "rg",
        ]
    )
    assert code_bad == 2
    assert "fallback" in capsys.readouterr().err


def test_unreadable_workspace_returns_failed_result(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    repo.chmod(0)
    try:
        agent = _run_agent(
            repo,
            "Bug in compute_invoice_total",
            _FakePolicy(_finish_turn([])),
            "test:model",
            LocateOptions(),
            0.0,
        )
        assert agent.status == "failed"
        assert "katalogu repozytorium" in (agent.reason or "")
        rg = locate(repo, "Bug in `compute_invoice_total`", mode="rg")
        assert rg.status == "failed"
    finally:
        repo.chmod(0o755)
