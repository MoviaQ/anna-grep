import hashlib
import json
import shlex
import sys
import threading
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import ClassVar

import pytest

from anna_grep.agent import llama
from anna_grep.agent.llama import (
    DEFAULT_MODEL,
    HubFile,
    LlamaServerPolicy,
    ModelError,
    ModelPin,
    Quantization,
    ReleaseFile,
    ServerConfig,
    fetch_model,
    llama_server,
    parse_response,
)
from anna_grep.agent.loop import FINISH_CHOICE, MalformedReply, PolicyError

TOOLS = [{"type": "function", "function": {"name": "grep", "parameters": {}}}]


class _Handler(BaseHTTPRequestHandler):
    reply: tuple[int, dict]
    seen: ClassVar[list[dict]] = []

    def do_POST(self) -> None:
        length = int(self.headers["Content-Length"])
        type(self).seen.append(json.loads(self.rfile.read(length)))
        status, body = type(self).reply
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args: object) -> None:
        return


@pytest.fixture
def server():
    _Handler.seen = []
    httpd = HTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield httpd
    httpd.shutdown()


def _policy(httpd: HTTPServer) -> LlamaServerPolicy:
    host, port = httpd.server_address[:2]
    return LlamaServerPolicy(
        base_url=f"http://{host!s}:{port}",
        max_tokens=64,
        temperature=0.0,
        seed=0,
        enable_thinking=False,
        answer_prefill="<tool_call>\n",
        timeout=10,
    )


OK = {
    "choices": [
        {
            "finish_reason": "tool_calls",
            "message": {
                "content": "",
                "tool_calls": [
                    {"id": "c1", "function": {"name": "grep", "arguments": '{"pattern": "x"}'}}
                ],
            },
        }
    ],
    "usage": {"prompt_tokens": 120, "completion_tokens": 9},
    "timings": {"prompt_n": 20, "prompt_ms": 50.0, "predicted_ms": 12.0, "cache_n": 100},
}


def test_request_and_response(server) -> None:
    _Handler.reply = (200, OK)
    turn = _policy(server)([{"role": "user", "content": "hi"}], TOOLS, "required")
    assert [(c.id, c.name, c.arguments) for c in turn.tool_calls] == [
        ("c1", "grep", '{"pattern": "x"}')
    ]
    assert (turn.prompt_tokens, turn.completion_tokens) == (120, 9)
    assert turn.finish_reason == "tool_calls" and turn.timings == OK["timings"]
    body = _Handler.seen[0]
    assert body["cache_prompt"] is True
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert (body["temperature"], body["seed"], body["max_tokens"]) == (0.0, 0, 64)
    assert body["tools"] == TOOLS and body["tool_choice"] == "required"
    assert body["parallel_tool_calls"] is True


def test_http_error_is_policy_error(server) -> None:
    _Handler.reply = (400, {"error": "context size exceeded"})
    with pytest.raises(PolicyError, match=r"HTTP 400.*context size"):
        _policy(server)([], TOOLS, "auto")


def test_unparsable_tool_call_is_malformed_reply(server) -> None:
    _Handler.reply = (500, {"error": {"message": "Failed to parse tool call arguments as JSON"}})
    with pytest.raises(MalformedReply):
        _policy(server)([], TOOLS, "auto")
    _Handler.reply = (500, {"error": {"message": "out of memory"}})
    with pytest.raises(PolicyError) as info:
        _policy(server)([], TOOLS, "auto")
    assert not isinstance(info.value, MalformedReply)


def test_unreachable_server_is_policy_error() -> None:
    policy = LlamaServerPolicy("http://127.0.0.1:9", 8, 0.0, 0, False, "<tool_call>\n", timeout=2)
    with pytest.raises(PolicyError, match="nie odpowiada"):
        policy([], TOOLS, "auto")


@pytest.mark.parametrize("payload", [{}, {"choices": []}, {"choices": [{"x": 1}]}])
def test_malformed_payload_is_policy_error(payload: dict) -> None:
    with pytest.raises(PolicyError, match="nieoczekiwana"):
        parse_response(payload)


def test_plain_text_reply_has_no_calls() -> None:
    turn = parse_response({"choices": [{"message": {"content": "thinking"}}]})
    assert turn.tool_calls == [] and turn.content == "thinking"


def test_valid_usage_and_timings_parse() -> None:
    turn = parse_response(
        {
            "choices": [{"message": {"content": "ok"}}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2},
            "timings": {"prompt_n": 3, "prompt_ms": 1.5, "predicted_ms": 0.5},
        }
    )
    assert (turn.prompt_tokens, turn.completion_tokens) == (5, 2)
    assert turn.timings is not None and turn.timings["prompt_n"] == 3


def _hub(size: int, sha256: str = "0" * 64) -> HubFile:
    return HubFile("o/m", "r" * 40, "m.gguf", sha256, size)


def _pin(source: HubFile, quantization: Quantization | None = None) -> ModelPin:
    return ModelPin(source, quantization, "<tool_call>\n", "test")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _place(tmp_path: Path, hub: HubFile, data: bytes) -> Path:
    target = hub.path(tmp_path)
    target.parent.mkdir(parents=True)
    target.write_bytes(data)
    return target


def test_fetch_model_returns_verified_file(tmp_path: Path, monkeypatch) -> None:
    hub = _hub(4, _sha(b"gguf"))
    monkeypatch.setitem(llama.MODELS, "test", _pin(hub))
    target = _place(tmp_path, hub, b"gguf")
    assert fetch_model("test", tmp_path) == target


def test_fetch_model_refuses_wrong_checksum(tmp_path: Path, monkeypatch) -> None:
    hub = _hub(13)
    monkeypatch.setitem(llama.MODELS, "test", _pin(hub))
    _place(tmp_path, hub, b"not the model")
    with pytest.raises(ModelError, match="sha256"):
        fetch_model("test", tmp_path)


def test_fetch_model_refuses_wrong_size(tmp_path: Path, monkeypatch) -> None:
    hub = _hub(999)
    monkeypatch.setitem(llama.MODELS, "test", _pin(hub))
    _place(tmp_path, hub, b"not the model")
    with pytest.raises(ModelError, match="rozmiar"):
        fetch_model("test", tmp_path)


def test_fetch_model_refuses_pin_over_weight_limit(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setitem(llama.MODELS, "test", _pin(_hub(llama.MAX_WEIGHTS_BYTES + 1)))
    with pytest.raises(ModelError, match="D-019"):
        fetch_model("test", tmp_path)
    assert not (tmp_path / "o__m").exists()


def test_only_measured_references_are_exempt_from_weight_limit() -> None:
    assert sorted(k for k, pin in llama.MODELS.items() if pin.reference_only) == [
        "colgrep-agent-2b-q8_0",
        "qwen3.5-4b-q4_k_s",
    ]


def test_ag016_candidate_is_a_product_model() -> None:
    assert "lfm3-1.7b-q4_k_m" in llama.PRODUCT_MODELS
    assert "qwen3.5-4b-q4_k_s" not in llama.PRODUCT_MODELS


def test_default_model_is_pinned_release_and_fetches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert DEFAULT_MODEL == "anna-grep-minicpm5-2b-q4_k_s"
    assert DEFAULT_MODEL in llama.PRODUCT_MODELS
    pin = llama.MODELS[DEFAULT_MODEL]
    assert isinstance(pin.source, ReleaseFile)
    assert pin.quantization is None
    assert pin.default_tool_turn_tokens == 512
    assert pin.source.url == (
        "https://github.com/MoviaQ/anna-grep/releases/download/weights-v0.1/"
        "anna-grep-minicpm5-2b-step300-Q4_K_S.gguf"
    )
    assert pin.source.path(tmp_path) == (
        tmp_path
        / "MoviaQ__anna-grep"
        / "weights-v0.1"
        / "anna-grep-minicpm5-2b-step300-Q4_K_S.gguf"
    )

    payload = b"merged q4_k_s weights"
    release_pin = ModelPin(
        source=ReleaseFile(
            repo="owner/repo",
            tag="weights-v0.1",
            file="model.gguf",
            sha256=hashlib.sha256(payload).hexdigest(),
            size=len(payload),
        ),
        quantization=None,
        answer_prefill='<function name="finish">',
        note="test release",
        default_tool_turn_tokens=512,
    )
    monkeypatch.setitem(llama.MODELS, "test-release", release_pin)

    class _Resp:
        def __init__(self, data: bytes) -> None:
            self._chunks = [data, b""]

        def __enter__(self) -> "_Resp":
            return self

        def __exit__(self, *_: object) -> None:
            return None

        def read(self, _n: int) -> bytes:
            return self._chunks.pop(0)

    seen_urls: list[str] = []

    def fake_urlopen(url: str, timeout: int = 0) -> _Resp:
        seen_urls.append(url)
        return _Resp(payload)

    monkeypatch.setattr(llama.urllib.request, "urlopen", fake_urlopen)
    fetched = fetch_model("test-release", tmp_path)
    assert fetched.read_bytes() == payload
    assert seen_urls == ["https://github.com/owner/repo/releases/download/weights-v0.1/model.gguf"]


@pytest.mark.parametrize("key", sorted(k for k, p in llama.MODELS.items() if not p.reference_only))
def test_pinned_models_fit_weight_limit(key: str) -> None:
    assert llama.MODELS[key].weights_size <= llama.MAX_WEIGHTS_BYTES


@pytest.mark.parametrize("key", sorted(llama.MODELS))
def test_pinned_models_have_answer_prefill(key: str) -> None:
    assert llama.MODELS[key].answer_prefill


SOURCE = b"f16 weights, bigger than the limit"
QUANTIZED = b"q4"


def _python_script(path: Path, source: str) -> None:
    """Wrapper `/bin/sh` na Pythona, bo shebang nie niesie ścieżki ze spacją (D-045)."""
    script = path.with_name(f"{path.name}.py")
    script.write_text(source)
    command = shlex.quote(sys.executable)
    path.write_text(f'#!/bin/sh\nexec {command} {shlex.quote(str(script))} "$@"\n')
    path.chmod(0o755)


def _fake_quantize(tmp_path: Path, commit: str = "6e782a1", output: bytes = QUANTIZED) -> str:
    fake = tmp_path / "fake-quantize"
    _python_script(
        fake,
        "import sys\n"
        f"print('version: 1.1.1-dev (build 1, commit {commit})', file=sys.stderr)\n"
        "assert sys.argv[3] == 'Q4_K_S'\n"
        f"open(sys.argv[2], 'wb').write({output!r})\n",
    )
    return str(fake)


def _quant_pin(tmp_path: Path, monkeypatch) -> ModelPin:
    hub = _hub(len(SOURCE), _sha(SOURCE))
    quant = Quantization("Q4_K_S", "6e782a1", "m-q4.gguf", _sha(QUANTIZED), len(QUANTIZED))
    pin = _pin(hub, quant)
    monkeypatch.setitem(llama.MODELS, "test", pin)
    monkeypatch.setattr(llama, "MAX_WEIGHTS_BYTES", len(SOURCE) - 1)
    _place(tmp_path, hub, SOURCE)
    return pin


def test_fetch_model_quantizes_and_verifies(tmp_path: Path, monkeypatch) -> None:
    _quant_pin(tmp_path, monkeypatch)
    path = fetch_model("test", tmp_path, _fake_quantize(tmp_path))
    assert path.name == "m-q4.gguf" and path.read_bytes() == QUANTIZED
    assert fetch_model("test", tmp_path, None) == path


def test_fetch_model_needs_quantize_binary(tmp_path: Path, monkeypatch) -> None:
    _quant_pin(tmp_path, monkeypatch)
    with pytest.raises(ModelError, match="llama-quantize"):
        fetch_model("test", tmp_path, None)


def test_fetch_model_refuses_other_llama_cpp(tmp_path: Path, monkeypatch) -> None:
    pin = _quant_pin(tmp_path, monkeypatch)
    with pytest.raises(ModelError, match="6e782a1"):
        fetch_model("test", tmp_path, _fake_quantize(tmp_path, commit="abc1234"))
    assert not pin.source.path(tmp_path).with_name("m-q4.gguf").exists()


def test_fetch_model_accepts_longer_commit_abbreviation(tmp_path: Path, monkeypatch) -> None:
    _quant_pin(tmp_path, monkeypatch)
    path = fetch_model("test", tmp_path, _fake_quantize(tmp_path, commit="6e782a1e6"))
    assert path.read_bytes() == QUANTIZED


def test_fetch_model_refuses_commit_with_same_prefix(tmp_path: Path, monkeypatch) -> None:
    _quant_pin(tmp_path, monkeypatch)
    with pytest.raises(ModelError, match="6e782a1"):
        fetch_model("test", tmp_path, _fake_quantize(tmp_path, commit="6e782a2e6"))


def test_fetch_model_refuses_commit_shorter_than_pin(tmp_path: Path, monkeypatch) -> None:
    _quant_pin(tmp_path, monkeypatch)
    with pytest.raises(ModelError, match="6e782a1"):
        fetch_model("test", tmp_path, _fake_quantize(tmp_path, commit="6e782"))


def test_fetch_model_refuses_different_quantization(tmp_path: Path, monkeypatch) -> None:
    pin = _quant_pin(tmp_path, monkeypatch)
    with pytest.raises(ModelError, match="sha256"):
        fetch_model("test", tmp_path, _fake_quantize(tmp_path, output=b"q5"))
    target = pin.source.path(tmp_path).with_name("m-q4.gguf")
    assert not target.exists() and not target.with_name("m-q4.gguf.part").exists()


def test_answer_step_gets_prefill() -> None:
    policy = LlamaServerPolicy(
        "http://127.0.0.1:9", 8, 0.0, 0, False, answer_prefill="<tool_call>\n"
    )
    history = [{"role": "user", "content": "hi"}]
    body = policy.request_body(history, TOOLS, FINISH_CHOICE)
    assert body["messages"] == [*history, {"role": "assistant", "content": "<tool_call>\n"}]
    assert history == [{"role": "user", "content": "hi"}]
    assert policy.request_body(history, TOOLS, "auto")["messages"] == history


def test_empty_prefill_is_refused() -> None:
    with pytest.raises(ValueError, match="D-038"):
        LlamaServerPolicy("http://127.0.0.1:9", 8, 0.0, 0, False, answer_prefill="")


def test_policy_refuses_non_loopback_base_url() -> None:
    with pytest.raises(ValueError, match="localhost"):
        LlamaServerPolicy("http://example.com:8080", 8, 0.0, 0, False, answer_prefill="x")


def test_server_that_dies_is_reported(tmp_path: Path) -> None:
    fake = tmp_path / "fake-server"
    _python_script(fake, "import sys\nprint('boom')\nsys.exit(3)\n")
    with (
        pytest.raises(ModelError, match="kodem 3"),
        llama_server(str(fake), tmp_path / "m.gguf", ServerConfig(1024, 1), tmp_path / "l"),
    ):
        pass
    assert "boom" in (tmp_path / "l").read_text()


def test_server_config_args() -> None:
    args = ServerConfig(context=32768, threads=4).args()
    assert args[:4] == ["--ctx-size", "32768", "--threads", "4"]
    assert "--jinja" in args and args[args.index("--parallel") + 1] == "1"


@pytest.mark.parametrize(
    "payload",
    [
        None,
        [],
        {"choices": []},
        {"choices": [{"message": None}]},
        {"choices": [{"message": {"tool_calls": "bad"}}]},
        {"choices": [{"message": {"tool_calls": [None]}}]},
        {"choices": [{"message": {"tool_calls": [{"function": None}]}}]},
        {"choices": [{"message": {"tool_calls": [{"function": {"name": ""}}]}}]},
        {
            "choices": [
                {"message": {"tool_calls": [{"function": {"name": "grep", "arguments": 123}}]}}
            ]
        },
        {"choices": [{"message": {"content": 123}}]},
        {"choices": [{"message": {"content": "ok"}, "finish_reason": 9}]},
        {"choices": [{"message": {"content": "ok"}}], "usage": []},
        {
            "choices": [{"message": {"content": "ok"}}],
            "usage": {"prompt_tokens": "x", "completion_tokens": 1},
        },
        {
            "choices": [{"message": {"content": "ok"}}],
            "usage": {"prompt_tokens": None, "completion_tokens": True},
        },
        {"choices": [{"message": {"content": "ok"}}], "timings": []},
        {"choices": [{"message": {"content": "ok"}}], "timings": {"x": 1}},
        {
            "choices": [{"message": {"content": "ok"}}],
            "timings": {"prompt_n": "20", "prompt_ms": 50.0, "predicted_ms": 12.0},
        },
        {
            "choices": [{"message": {"content": "ok"}}],
            "timings": {"prompt_n": 20, "prompt_ms": float("nan"), "predicted_ms": 12.0},
        },
    ],
)
def test_parse_response_rejects_malformed_shapes(payload: object) -> None:
    with pytest.raises(PolicyError):
        parse_response(payload)


def test_policy_ignores_proxy_and_refuses_redirects(
    server, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    _Handler.reply = (200, OK)
    turn = _policy(server)([{"role": "user", "content": "hi"}], TOOLS, "auto")
    assert turn.tool_calls[0].name == "grep"

    class _RedirectHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.send_response(302)
            self.send_header("Location", "http://127.0.0.1:9/evil")
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            return

    redir = HTTPServer(("127.0.0.1", 0), _RedirectHandler)
    thread = threading.Thread(target=redir.serve_forever, daemon=True)
    thread.start()
    try:
        with pytest.raises(PolicyError, match="HTTP 302"):
            _policy(redir)([{"role": "user", "content": "hi"}], TOOLS, "auto")
    finally:
        redir.shutdown()
        redir.server_close()


def test_policy_turns_invalid_json_and_utf8_into_policy_error() -> None:
    class _RawHandler(BaseHTTPRequestHandler):
        raw: bytes = b""

        def do_POST(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(type(self).raw)))
            self.end_headers()
            self.wfile.write(type(self).raw)

        def log_message(self, format: str, *args: object) -> None:
            return

    httpd = HTTPServer(("127.0.0.1", 0), _RawHandler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        for bad in (b"", b"{broken", b"\xff\xfe"):
            _RawHandler.raw = bad
            with pytest.raises(PolicyError, match="niepoprawny JSON"):
                _policy(httpd)([{"role": "user", "content": "hi"}], TOOLS, "auto")
    finally:
        httpd.shutdown()
        httpd.server_close()


def _python_policy(httpd: HTTPServer) -> LlamaServerPolicy:
    host, port = httpd.server_address[:2]
    return LlamaServerPolicy(
        f"http://{host!s}:{port}",
        64,
        0.0,
        0,
        False,
        answer_prefill='<function name="finish">',
        timeout=10,
        answer_format="python",
    )


_TIMINGS = {"prompt_n": 1, "prompt_ms": 1.0, "predicted_ms": 1.0}


def test_python_answer_uses_template_then_grammar(server, monkeypatch) -> None:
    replies = [
        (200, {"prompt": "PROMPT"}),
        (
            200,
            {
                "content": "{'path': 'a.py', 'start_line': 1, 'end_line': 2}]",
                "tokens_evaluated": 7,
                "tokens_predicted": 5,
                "timings": _TIMINGS,
            },
        ),
    ]
    monkeypatch.setattr(_Handler, "reply", property(lambda self: replies.pop(0)), raising=False)
    monkeypatch.setattr(_Handler, "do_POST", _do_post_from_instance)
    history = [{"role": "user", "content": "hi"}]
    turn = _python_policy(server)(history, TOOLS, FINISH_CHOICE)
    template, completion = _Handler.seen
    assert template["messages"] == history
    assert template["tools"] == TOOLS
    assert completion["prompt"] == 'PROMPT<function name="finish"><param name="locations">['
    assert completion["grammar"] == llama.PYTHON_ANSWER_GRAMMAR
    assert completion["n_predict"] == 64
    (call,) = turn.tool_calls
    assert call.name == "finish"
    assert json.loads(call.arguments) == {
        "locations": [{"path": "a.py", "start_line": 1, "end_line": 2}]
    }
    assert (turn.prompt_tokens, turn.completion_tokens) == (7, 5)


def _do_post_from_instance(self: _Handler) -> None:
    type(self).seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
    status, body = self.reply
    data = json.dumps(body).encode()
    self.send_response(status)
    self.send_header("Content-Length", str(len(data)))
    self.end_headers()
    self.wfile.write(data)


def test_python_format_keeps_chat_for_tool_turns(server) -> None:
    _Handler.reply = (200, OK)
    _python_policy(server)([{"role": "user", "content": "hi"}], TOOLS, "auto")
    (body,) = _Handler.seen
    assert body["tool_choice"] == "auto"


def test_python_answer_cut_by_token_limit_is_malformed() -> None:
    payload = {"content": "{'path': 'a", "stop_type": "limit", "timings": _TIMINGS}
    with pytest.raises(MalformedReply, match="limit"):
        llama.parse_python_answer(payload)


def test_python_format_needs_minicpm5_template() -> None:
    with pytest.raises(ValueError, match="MiniCPM5"):
        LlamaServerPolicy(
            "http://127.0.0.1:9", 8, 0.0, 0, False, "<tool_call>\n", answer_format="python"
        )


def test_tool_turn_tokens_limit_only_turns_with_tools(server) -> None:
    policy = replace(_policy(server), tool_turn_tokens=16)
    messages = [{"role": "user", "content": "hi"}]
    assert policy.request_body(messages, TOOLS, "auto")["max_tokens"] == 16
    assert policy.request_body(messages, TOOLS, FINISH_CHOICE)["max_tokens"] == 64


def test_tool_turn_tokens_must_be_positive(server) -> None:
    with pytest.raises(ValueError, match="tool_turn_tokens"):
        replace(_policy(server), tool_turn_tokens=0)
