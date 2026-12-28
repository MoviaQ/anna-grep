from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import anna_grep
from anna_grep.cli import main
from anna_grep.locate import (
    FallbackInfo,
    LocateItem,
    LocateOptions,
    LocateResult,
    LocateStats,
)
from anna_grep.mcp import (
    INVALID_PARAMS,
    INVALID_REQUEST,
    LATEST_PROTOCOL_VERSION,
    MAX_MESSAGE_BYTES,
    METHOD_NOT_FOUND,
    PARSE_ERROR,
    SERVER_NOT_INITIALIZED,
    McpConfig,
    McpServer,
    run_stdio,
)
from anna_grep.tools import ToolError


def _make_repo(tmp_path: Path, name: str = "repo") -> Path:
    repo = tmp_path / name
    repo.mkdir()
    (repo / "app.py").write_text(
        "def compute_invoice_total(items):\n"
        "    total = 0\n"
        "    for item in items:\n"
        "        total += item\n"
        "    return total\n",
        encoding="utf-8",
    )
    return repo


def _init_msg(msg_id: int = 1, version: str = LATEST_PROTOCOL_VERSION) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": msg_id,
        "method": "initialize",
        "params": {
            "protocolVersion": version,
            "capabilities": {},
            "clientInfo": {"name": "test-client", "version": "0.1.0"},
        },
    }


def _ok_result(mode: str = "rg", *, status: str = "ok") -> LocateResult:
    return LocateResult(
        status=status,  # type: ignore[arg-type]
        reason="boom" if status == "failed" else None,
        mode=mode,  # type: ignore[arg-type]
        model_version="rg-baseline" if mode == "rg" else "anna-grep:minicpm5-2b-q4_k_s",
        items=[]
        if status == "failed"
        else [
            LocateItem(
                kind="file_path",
                source="anna-grep",
                path="app.py",
                start_line=1,
                end_line=5,
                content="",
            )
        ],
        latency_ms=12.5,
        stats=LocateStats(answer_lines_total=5),
    )


def _send(server: McpServer, message: dict[str, Any] | str) -> dict[str, Any] | None:
    raw = message if isinstance(message, str) else json.dumps(message)
    return server.handle_message(raw)


def test_config_rejects_invalid_combinations(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    missing = tmp_path / "does-not-exist"
    git_dir = repo / ".git"
    git_dir.mkdir()
    git_hooks = git_dir / "hooks"
    git_hooks.mkdir()

    with pytest.raises(ValueError, match="nie istnieje"):
        McpConfig(workspace=missing, mode="rg")
    with pytest.raises(ValueError, match=r"\.git"):
        McpConfig(workspace=git_dir, mode="rg")
    with pytest.raises(ValueError, match=r"\.git"):
        McpConfig(workspace=git_hooks, mode="rg")
    with pytest.raises(ValueError, match="nieznany tryb"):
        McpConfig(workspace=repo, mode="bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="nieznany fallback"):
        McpConfig(workspace=repo, mode="agent", fallback="other")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="tylko dla mode='agent'"):
        McpConfig(workspace=repo, mode="rg", fallback="rg")
    with pytest.raises(ValueError, match="tylko dla mode='agent'"):
        McpConfig(workspace=repo, mode="rg", llama_url="http://127.0.0.1:8080")
    with pytest.raises(ValueError, match="tylko dla mode='agent'"):
        McpConfig(workspace=repo, mode="rg", model="minicpm5-2b-q4_k_s")
    with pytest.raises(ValueError, match="tylko dla mode='agent'"):
        McpConfig(workspace=repo, mode="rg", answer_prefill="<tool>")
    with pytest.raises(ValueError, match="wymaga llama_url"):
        McpConfig(workspace=repo, mode="agent", model="minicpm5-2b-q4_k_s")
    with pytest.raises(ValueError, match=r"127\.0\.0\.1 lub localhost"):
        McpConfig(
            workspace=repo,
            mode="agent",
            llama_url="http://example.com:8080",
            model="minicpm5-2b-q4_k_s",
        )
    with pytest.raises(ValueError, match="podaj --model"):
        McpConfig(workspace=repo, mode="agent", llama_url="http://127.0.0.1:8080")
    with pytest.raises(ValueError, match="instancją LocateOptions"):
        McpConfig(workspace=repo, mode="rg", options="bad")  # type: ignore[arg-type]


def test_config_normalizes_loopback_and_workspace(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    cfg = McpConfig(
        workspace=repo,
        mode="agent",
        fallback="rg",
        llama_url="http://localhost:8081/",
        model="minicpm5-2b-q4_k_s",
    )
    assert cfg.workspace == repo.resolve()
    assert cfg.llama_url == "http://127.0.0.1:8081"


def test_initialize_negotiation_and_notifications(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    server = McpServer(McpConfig(workspace=repo, mode="rg"))

    ping = _send(server, {"jsonrpc": "2.0", "id": 0, "method": "ping"})
    assert ping == {"jsonrpc": "2.0", "id": 0, "result": {}}

    before_init = _send(server, {"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    assert before_init is not None
    assert before_init["error"]["code"] == SERVER_NOT_INITIALIZED

    bad_version = _send(
        server,
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "initialize",
            "params": {"protocolVersion": 123},
        },
    )
    assert bad_version is not None
    assert bad_version["error"]["code"] == INVALID_PARAMS

    init = _send(server, _init_msg(3, "2024-11-05"))
    assert init is not None
    assert init["result"]["protocolVersion"] == "2024-11-05"
    assert init["result"]["capabilities"] == {"tools": {"listChanged": False}}
    assert init["result"]["serverInfo"] == {"name": "anna-grep", "version": anna_grep.__version__}

    fallback_ver = _send(server, _init_msg(4, "2099-01-01"))
    assert fallback_ver is not None
    assert fallback_ver["result"]["protocolVersion"] == LATEST_PROTOCOL_VERSION

    assert _send(server, {"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    assert _send(server, {"jsonrpc": "2.0", "method": "notifications/cancelled"}) is None


def test_invalid_jsonrpc_messages(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    server = McpServer(McpConfig(workspace=repo, mode="rg"))

    assert _send(server, "{not json")["error"]["code"] == PARSE_ERROR  # type: ignore[index]
    assert _send(server, "1" * 5000)["error"]["code"] == PARSE_ERROR  # type: ignore[index]
    assert (
        _send(server, "[" * 15_000 + "]" * 15_000)["error"]["code"] == PARSE_ERROR  # type: ignore[index]
    )
    assert _send(server, "[]")["error"]["code"] == INVALID_REQUEST  # type: ignore[index]
    assert (
        _send(server, {"jsonrpc": "1.0", "id": 1, "method": "ping"})["error"]["code"]  # type: ignore[index]
        == INVALID_REQUEST
    )
    assert (
        _send(server, {"jsonrpc": "2.0", "id": True, "method": "ping"})["error"]["code"]  # type: ignore[index]
        == INVALID_REQUEST
    )
    assert (
        _send(server, {"jsonrpc": "2.0", "id": 1, "method": ""})["error"]["code"]  # type: ignore[index]
        == INVALID_REQUEST
    )
    assert (
        _send(server, {"jsonrpc": "2.0", "id": 2, "method": "ping", "params": []})["error"]["code"]  # type: ignore[index]
        == INVALID_PARAMS
    )
    assert (
        _send(server, {"jsonrpc": "2.0", "id": 3, "method": "unknown/method"})["error"]["code"]  # type: ignore[index]
        == METHOD_NOT_FOUND
    )


def test_tools_list_reflects_pinned_and_unpinned_workspace(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    pinned = McpServer(McpConfig(workspace=repo, mode="rg"))
    _send(pinned, _init_msg())
    pinned_tools = _send(pinned, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert pinned_tools is not None
    tool = pinned_tools["result"]["tools"][0]
    assert tool["name"] == "locate"
    assert tool["inputSchema"]["required"] == ["query"]
    assert tool["inputSchema"]["additionalProperties"] is False
    assert tool["inputSchema"]["properties"]["include_snippets"]["default"] is False
    assert tool["annotations"]["readOnlyHint"] is True
    assert tool["annotations"]["destructiveHint"] is False
    assert tool["annotations"]["openWorldHint"] is False

    unpinned = McpServer(McpConfig(workspace=None, mode="rg"))
    _send(unpinned, _init_msg())
    unpinned_tools = _send(unpinned, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert unpinned_tools is not None
    assert unpinned_tools["result"]["tools"][0]["inputSchema"]["required"] == ["query", "workspace"]


def test_tool_call_forwards_config_and_overrides(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    sub = repo / "pkg"
    sub.mkdir()
    captured: list[dict[str, Any]] = []

    def fake_locate(workspace: Path, query: str, **kwargs: Any) -> LocateResult:
        captured.append({"workspace": workspace, "query": query, **kwargs})
        return _ok_result(mode="agent")

    server = McpServer(
        McpConfig(
            workspace=repo,
            mode="agent",
            fallback="rg",
            llama_url="http://127.0.0.1:8080",
            model="minicpm5-2b-q4_k_s",
            options=LocateOptions(include_snippets=False, max_files=4, max_lines=100),
        ),
        locate_fn=fake_locate,
    )
    _send(server, _init_msg())

    reply = _send(
        server,
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "locate",
                "arguments": {
                    "query": "compute_invoice_total",
                    "workspace": "pkg",
                    "include_snippets": True,
                    "max_files": 2,
                    "max_lines": 50,
                    "max_snippet_chars": 2000,
                },
            },
        },
    )
    assert reply is not None
    result = reply["result"]
    assert result["isError"] is False
    payload = json.loads(result["content"][0]["text"])
    assert payload["status"] == "ok"
    assert payload["items"][0]["path"] == "app.py"

    assert len(captured) == 1
    call = captured[0]
    assert call["workspace"] == sub.resolve()
    assert call["query"] == "compute_invoice_total"
    assert call["mode"] == "agent"
    assert call["fallback"] == "rg"
    assert call["llama_url"] == "http://127.0.0.1:8080"
    assert call["model"] == "minicpm5-2b-q4_k_s"
    opts = call["options"]
    assert opts.include_snippets is True
    assert opts.max_files == 2
    assert opts.max_lines == 50
    assert opts.max_snippet_chars == 2000


def test_tool_call_enforces_workspace_pin_and_argument_validation(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    git_dir = repo / ".git"
    git_dir.mkdir()
    (git_dir / "leak.py").write_text("SECRET = 'x'\n", encoding="utf-8")
    git_link = repo / "git-link"
    git_link.symlink_to(git_dir)
    outside = _make_repo(tmp_path, "outside")
    link = repo / "escape"
    link.symlink_to(outside)

    server = McpServer(McpConfig(workspace=repo, mode="rg"))
    _send(server, _init_msg())

    unknown_tool = _send(
        server,
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "other", "arguments": {}},
        },
    )
    assert unknown_tool is not None
    assert unknown_tool["error"]["code"] == INVALID_PARAMS

    bad_args_type = _send(
        server,
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "locate", "arguments": "nope"},
        },
    )
    assert bad_args_type is not None
    assert bad_args_type["error"]["code"] == INVALID_PARAMS

    cases = [
        {"query": "   "},
        {"query": "ok", "extra": 1},
        {"query": "ok", "workspace": str(outside)},
        {"query": "ok", "workspace": "../outside"},
        {"query": "ok", "workspace": "escape"},
        {"query": "ok", "workspace": ".git"},
        {"query": "ok", "workspace": ".GIT"},
        {"query": "ok", "workspace": str(git_dir)},
        {"query": "ok", "workspace": "git-link"},
        {"query": "ok", "workspace": "missing"},
        {"query": "ok", "workspace": 123},
        {"query": "ok", "include_snippets": "yes"},
        {"query": "ok", "max_files": True},
        {"query": "ok", "max_files": 0},
        {"query": "ok", "max_lines": -1},
        {"query": "ok", "max_snippet_chars": 1.5},
    ]
    for idx, arguments in enumerate(cases, start=10):
        resp = _send(
            server,
            {
                "jsonrpc": "2.0",
                "id": idx,
                "method": "tools/call",
                "params": {"name": "locate", "arguments": arguments},
            },
        )
        assert resp is not None
        assert resp["result"]["isError"] is True, arguments


def test_tool_call_unpinned_workspace_rules(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    git_dir = repo / ".git"
    git_dir.mkdir()
    server = McpServer(
        McpConfig(workspace=None, mode="rg"),
        locate_fn=lambda workspace, query, **kw: _ok_result(),
    )
    _send(server, _init_msg())

    git_ws = _send(
        server,
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "locate", "arguments": {"query": "x", "workspace": str(git_dir)}},
        },
    )
    assert git_ws is not None and git_ws["result"]["isError"] is True

    missing_ws = _send(
        server,
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "locate", "arguments": {"query": "x"}},
        },
    )
    assert missing_ws is not None and missing_ws["result"]["isError"] is True

    rel_ws = _send(
        server,
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "locate", "arguments": {"query": "x", "workspace": "repo"}},
        },
    )
    assert rel_ws is not None and rel_ws["result"]["isError"] is True

    missing_dir = _send(
        server,
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "locate",
                "arguments": {"query": "x", "workspace": str(tmp_path / "nope")},
            },
        },
    )
    assert missing_dir is not None and missing_dir["result"]["isError"] is True

    ok = _send(
        server,
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {"name": "locate", "arguments": {"query": "x", "workspace": str(repo)}},
        },
    )
    assert ok is not None and ok["result"]["isError"] is False


def test_tool_call_maps_failed_abstained_and_errors(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)

    abstained_server = McpServer(
        McpConfig(workspace=repo, mode="rg"),
        locate_fn=lambda workspace, query, **kw: _ok_result(status="abstained"),
    )
    _send(abstained_server, _init_msg())
    abstained = _send(
        abstained_server,
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "locate", "arguments": {"query": "x"}},
        },
    )
    assert abstained is not None and abstained["result"]["isError"] is False

    failed_server = McpServer(
        McpConfig(workspace=repo, mode="rg"),
        locate_fn=lambda workspace, query, **kw: _ok_result(status="failed"),
    )
    _send(failed_server, _init_msg())
    failed = _send(
        failed_server,
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "locate", "arguments": {"query": "x"}},
        },
    )
    assert failed is not None and failed["result"]["isError"] is True
    assert json.loads(failed["result"]["content"][0]["text"])["status"] == "failed"

    def raise_tool_error(workspace: Path, query: str, **kw: Any) -> LocateResult:
        raise ToolError("rg missing")

    err_server = McpServer(McpConfig(workspace=repo, mode="rg"), locate_fn=raise_tool_error)
    _send(err_server, _init_msg())
    err_resp = _send(
        err_server,
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "locate", "arguments": {"query": "x"}},
        },
    )
    assert err_resp is not None
    assert err_resp["result"]["isError"] is True
    assert "rg missing" in err_resp["result"]["content"][0]["text"]

    stderr = io.StringIO()

    def raise_runtime(workspace: Path, query: str, **kw: Any) -> LocateResult:
        raise RuntimeError("unexpected crash")

    crash_server = McpServer(
        McpConfig(workspace=repo, mode="rg"), locate_fn=raise_runtime, stderr=stderr
    )
    _send(crash_server, _init_msg())
    crash_resp = _send(
        crash_server,
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "locate", "arguments": {"query": "x"}},
        },
    )
    assert crash_resp is not None
    assert crash_resp["error"]["code"] == -32603
    assert "RuntimeError" in stderr.getvalue()


def test_tool_call_preserves_fallback_metadata(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)

    def fake_locate(workspace: Path, query: str, **kw: Any) -> LocateResult:
        return LocateResult(
            status="ok",
            reason=None,
            mode="rg",
            model_version="rg-baseline",
            items=[
                LocateItem(
                    kind="file_path",
                    source="anna-grep",
                    path="app.py",
                    start_line=1,
                    end_line=5,
                    content="",
                )
            ],
            fallback=FallbackInfo(
                trigger_status="failed",
                trigger_reason="connection refused",
                trigger_model_version="anna-grep:minicpm5-2b-q4_k_s",
            ),
        )

    server = McpServer(McpConfig(workspace=repo, mode="rg"), locate_fn=fake_locate)
    _send(server, _init_msg())
    resp = _send(
        server,
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "locate", "arguments": {"query": "x"}},
        },
    )
    assert resp is not None
    payload = json.loads(resp["result"]["content"][0]["text"])
    assert payload["fallback_used"] is True
    assert payload["fallback"]["trigger_reason"] == "connection refused"


def test_run_stdio_handles_blank_lines_bad_utf8_and_byte_limit(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    utf8_oversized = (
        json.dumps(
            {"jsonrpc": "2.0", "id": 9, "method": "ping", "params": {"text": "ą" * 600_000}},
            ensure_ascii=False,
        )
        + "\n"
    ).encode("utf-8")
    assert len(utf8_oversized) > MAX_MESSAGE_BYTES
    lines = [
        b"\n",
        b"   \n",
        (json.dumps(_init_msg(1)) + "\n").encode("utf-8"),
        b"\xff\n",
        b"1" * 5000 + b"\n",
        utf8_oversized,
        b"x" * (MAX_MESSAGE_BYTES + 10) + b"\n",
        (json.dumps({"jsonrpc": "2.0", "id": 2, "method": "ping"}) + "\n").encode("utf-8"),
    ]
    out = io.BytesIO()
    err = io.StringIO()
    code = run_stdio(
        McpConfig(workspace=repo, mode="rg"),
        stdin=io.BytesIO(b"".join(lines)),
        stdout=out,
        stderr=err,
    )
    assert code == 0
    assert err.getvalue() == ""
    replies = [json.loads(line) for line in out.getvalue().decode("utf-8").splitlines()]
    assert len(replies) == 6
    assert replies[0]["id"] == 1
    assert replies[1]["error"]["code"] == PARSE_ERROR
    assert replies[2]["error"]["code"] == PARSE_ERROR
    assert replies[3]["error"]["code"] == INVALID_REQUEST
    assert replies[4]["error"]["code"] == INVALID_REQUEST
    assert replies[5] == {"jsonrpc": "2.0", "id": 2, "result": {}}


def test_cli_mcp_invalid_config_exits_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["mcp", "--mode", "agent"])
    assert code == 2
    assert "llama_url" in capsys.readouterr().err

    repo = _make_repo(tmp_path)
    code = main(["mcp", "--mode", "rg", "--fallback", "rg", "--workspace", str(repo)])
    assert code == 2
    assert "fallback" in capsys.readouterr().err


def test_cli_mcp_survives_bad_utf8_and_huge_integer(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    stdin_payload = (
        b"\xff\n"
        + (b"1" * 5000)
        + b"\n"
        + b'{"jsonrpc":"2.0","id":"\\ud800","method":"ping"}\n'
        + (json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"}) + "\n").encode("utf-8")
    )
    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    env = {**os.environ, "PYTHONPATH": src_dir}
    proc = subprocess.run(
        [sys.executable, "-m", "anna_grep.cli", "mcp", "--workspace", str(repo), "--mode", "rg"],
        input=stdin_payload,
        capture_output=True,
        env=env,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stderr == b""
    replies = [json.loads(line) for line in proc.stdout.decode("utf-8").splitlines()]
    assert [r["error"]["code"] for r in replies[:2]] == [PARSE_ERROR, PARSE_ERROR]
    assert replies[2] == {"jsonrpc": "2.0", "id": "\ud800", "result": {}}
    assert replies[3] == {"jsonrpc": "2.0", "id": 1, "result": {}}


def test_cli_mcp_stdio_roundtrip_rg(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    requests = [
        _init_msg(1),
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "locate",
                "arguments": {"query": "Bug in `compute_invoice_total`"},
            },
        },
    ]
    stdin_payload = "\n".join(json.dumps(req) for req in requests) + "\n"
    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    env = {**os.environ, "PYTHONPATH": src_dir}
    proc = subprocess.run(
        [sys.executable, "-m", "anna_grep.cli", "mcp", "--workspace", str(repo), "--mode", "rg"],
        input=stdin_payload,
        text=True,
        capture_output=True,
        env=env,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stderr == ""
    replies = [json.loads(line) for line in proc.stdout.splitlines()]
    assert [r["id"] for r in replies] == [1, 2, 3]
    assert replies[1]["result"]["tools"][0]["name"] == "locate"
    tool_result = replies[2]["result"]
    assert tool_result["isError"] is False
    payload = json.loads(tool_result["content"][0]["text"])
    assert payload["status"] == "ok"
    assert payload["items"][0]["path"] == "app.py"
    assert payload["items"][0]["kind"] == "file_path"
    assert payload["items"][0]["content"] == ""


def test_client_is_told_when_to_choose_locate_over_grep(tmp_path: Path) -> None:
    server = McpServer(McpConfig(mode="rg", workspace=tmp_path))
    started = _send(server, {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    listed = _send(server, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert started is not None and listed is not None
    texts = [started["result"]["instructions"], listed["result"]["tools"][0]["description"]]
    for text in texts:
        assert "do not know which files" in text
        assert "already know a symbol, string or path, use grep" in text
