"""Polityka nauczyciela bez sieci: `open_url` i `sleep` są podstawione."""

import io
import json
import urllib.error
from email.message import Message
from pathlib import Path
from typing import Any

import pytest

from anna_grep.agent.loop import D020, run_episode
from anna_grep.harness.run_baseline import AGENT_LIMITS
from anna_grep.tools import RepoTools
from anna_grep.train import teacher
from anna_grep.train.teacher import (
    ATTEMPTS,
    Ledger,
    Price,
    TaskRejected,
    TeacherAbort,
    TeacherPolicy,
    fetch_price,
    main,
    price_from_listing,
)

PRICE = Price(0.1, 0.3)
LOCATIONS = {"locations": [{"path": "a.py", "start_line": 1, "end_line": 1}]}


def _reply(usage: dict[str, Any] | None = None) -> io.BytesIO:
    call = {"id": "c1", "function": {"name": "finish", "arguments": json.dumps(LOCATIONS)}}
    payload = {
        "choices": [{"message": {"content": None, "tool_calls": [call]}}],
        "usage": {"prompt_tokens": 1000, "completion_tokens": 100} if usage is None else usage,
    }
    return io.BytesIO(json.dumps(payload).encode())


def _http_error(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("https://x", code, "err", Message(), io.BytesIO(b"powod"))


class FakeApi:
    def __init__(self, *outcomes: Any) -> None:
        self.outcomes = list(outcomes)
        self.requests: list[Any] = []

    def __call__(self, request: Any, timeout: float) -> Any:
        self.requests.append(request)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _policy(tmp_path: Path, api: FakeApi, max_usd: float = 1.0) -> TeacherPolicy:
    ledger = Ledger(tmp_path / "usage.jsonl", max_usd)
    return TeacherPolicy(
        "m:deepinfra", "tajne", PRICE, ledger, 0, 0.0, open_url=api, sleep=lambda _: None
    )


def test_reply_is_parsed_and_charged(tmp_path: Path) -> None:
    api = FakeApi(_reply())
    policy = _policy(tmp_path, api)
    turn = policy([], [], "auto")
    assert turn.tool_calls[0].name == "finish"
    assert policy.ledger.spent == pytest.approx(0.00013)
    assert json.loads(api.requests[0].data)["model"] == "m:deepinfra"


def test_limit_refuses_before_sending(tmp_path: Path) -> None:
    api = FakeApi(_reply())
    with pytest.raises(TeacherAbort, match="limit"):
        _policy(tmp_path, api, max_usd=0.001)([], [], "auto")
    assert api.requests == []


def test_limit_counts_spending_from_previous_run(tmp_path: Path) -> None:
    Ledger(tmp_path / "usage.jsonl", 1.0).reserve(0.9999)
    api = FakeApi(_reply())
    with pytest.raises(TeacherAbort, match="limit"):
        _policy(tmp_path, api)([], [], "auto")
    assert api.requests == []


def test_retries_transient_error(tmp_path: Path) -> None:
    api = FakeApi(_http_error(429), _reply())
    assert _policy(tmp_path, api)([], [], "auto").tool_calls
    assert len(api.requests) == 2


@pytest.mark.parametrize("code", [302, 401, 402])
def test_permanent_error_aborts_without_retry(tmp_path: Path, code: int) -> None:
    api = FakeApi(_http_error(code))
    with pytest.raises(TeacherAbort, match=str(code)):
        _policy(tmp_path, api)([], [], "auto")
    assert len(api.requests) == 1


def test_timeouts_are_charged_at_worst_case_and_abort(tmp_path: Path) -> None:
    policy = _policy(tmp_path, FakeApi(*[TimeoutError("t")] * ATTEMPTS))
    with pytest.raises(TeacherAbort, match="nie odpowiada"):
        policy([], [], "auto")
    assert policy.ledger.spent > ATTEMPTS * PRICE.cost(0, 8192)


def test_missing_usage_aborts(tmp_path: Path) -> None:
    policy = _policy(tmp_path, FakeApi(_reply(usage={})))
    with pytest.raises(TeacherAbort, match="liczby tokenów"):
        policy([], [], "auto")
    assert policy.ledger.spent > 0


def test_api_failure_is_not_recorded_as_model_failure(tmp_path: Path) -> None:
    (tmp_path / "repo").mkdir()
    tools = RepoTools(tmp_path / "repo", AGENT_LIMITS)
    with pytest.raises(TeacherAbort):
        run_episode(_policy(tmp_path, FakeApi(_http_error(402))), tools, "x", D020)


def test_price_requires_exact_provider() -> None:
    listing = {
        "data": [
            {"id": "m", "providers": [{"provider": "a", "pricing": {"input": 1, "output": 2}}]}
        ]
    }
    assert price_from_listing(listing, "m", "a") == Price(1, 2)
    with pytest.raises(TeacherAbort):
        price_from_listing(listing, "m", "b")


def test_main_refuses_without_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    with pytest.raises(SystemExit):
        main(
            [
                "--teacher",
                "qwen4-35b",
                "--gold",
                str(tmp_path / "g"),
                "--out",
                str(tmp_path / "o"),
                "--max-usd",
                "1",
            ]
        )
    assert "HF_TOKEN" in capsys.readouterr().err


def _ok_payload() -> dict[str, Any]:
    return json.loads(_reply().getvalue())


@pytest.mark.parametrize(
    "payload",
    [
        {"error": "router"},
        {"choices": []},
        {"choices": [{"message": {"content": None}}], "usage": "zle"},
    ],
)
def test_malformed_200_is_charged_and_aborts(tmp_path: Path, payload: dict[str, Any]) -> None:
    api = FakeApi(io.BytesIO(json.dumps(payload).encode()))
    policy = _policy(tmp_path, api)
    with pytest.raises(TeacherAbort, match="odpowiedź"):
        policy([], [], "auto")
    assert policy.ledger.spent > 0


def test_malformed_200_is_not_recorded_as_model_failure(tmp_path: Path) -> None:
    (tmp_path / "repo").mkdir()
    tools = RepoTools(tmp_path / "repo", AGENT_LIMITS)
    api = FakeApi(io.BytesIO(b'{"error": "router"}'))
    with pytest.raises(TeacherAbort):
        run_episode(_policy(tmp_path, api), tools, "x", D020)


def test_token_is_not_in_repr(tmp_path: Path) -> None:
    assert "tajne" not in repr(_policy(tmp_path, FakeApi()))


@pytest.mark.parametrize(
    "listing",
    [
        [],
        {},
        {"data": "x"},
        {"data": [{"id": "m"}]},
        {"data": [{"id": "m", "providers": "x"}]},
        {"data": [{"id": "m", "providers": [{"provider": "a", "pricing": {"input": 1}}]}]},
        {
            "data": [
                {
                    "id": "m",
                    "providers": [{"provider": "a", "pricing": {"input": "1", "output": 2}}],
                }
            ]
        },
    ],
)
def test_bad_listing_shape_is_refused(listing: Any) -> None:
    with pytest.raises(TeacherAbort):
        price_from_listing(listing, "m", "a")


def test_fetch_price_turns_network_errors_into_abort() -> None:
    def broken(url: str, timeout: float) -> Any:
        raise TimeoutError("t")

    with pytest.raises(TeacherAbort, match="listy modeli"):
        fetch_price("m", "a", open_url=broken)
    with pytest.raises(TeacherAbort, match="listy modeli"):
        fetch_price("m", "a", open_url=lambda url, timeout: io.BytesIO(b"nie json"))


@pytest.mark.parametrize(
    "content",
    [
        '{"usd": 0.1}\n{"us',
        "nie json\n",
        '{"usd": "x"}\n',
        "{}\n",
        '{"usd": NaN}\n',
        '{"usd": -1}\n',
        '{"usd": 1, "id": 5}\n',
    ],
)
def test_damaged_ledger_is_a_controlled_error(tmp_path: Path, content: str) -> None:
    path = tmp_path / "usage.jsonl"
    path.write_text(content, "utf-8")
    with pytest.raises(TeacherAbort, match=r"usage\.jsonl:"):
        Ledger(path, 1.0)


def test_main_refuses_bad_samples_before_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HF_TOKEN", "t")
    args = ["--teacher", "qwen4-35b", "--gold", str(tmp_path / "g"), "--max-usd", "1"]
    args += ["--out", str(tmp_path / "o")]
    with pytest.raises(SystemExit):
        main([*args, "--samples", "2", "--temperature", "0"])
    assert not (tmp_path / "o.meta.json").exists()


def test_interrupt_after_send_leaves_spending_on_disk(tmp_path: Path) -> None:
    def interrupted(request: Any, timeout: float) -> Any:
        raise KeyboardInterrupt

    policy = _policy(tmp_path, FakeApi())
    policy.open_url = interrupted
    with pytest.raises(KeyboardInterrupt):
        policy([], [], "auto")
    assert Ledger(tmp_path / "usage.jsonl", 1.0).spent >= PRICE.cost(0, 8192)


@pytest.mark.parametrize(
    "outcomes", [[_reply()], [_http_error(429), _reply()], [TimeoutError("t"), _reply()]]
)
def test_reloaded_ledger_matches_memory(tmp_path: Path, outcomes: list[Any]) -> None:
    for outcome in outcomes:
        if hasattr(outcome, "seek"):
            outcome.seek(0)
    policy = _policy(tmp_path, FakeApi(*outcomes))
    policy([], [], "auto")
    assert Ledger(tmp_path / "usage.jsonl", 1.0).spent == pytest.approx(policy.ledger.spent)


def test_ledger_reads_entries_without_reservation_id(tmp_path: Path) -> None:
    path = tmp_path / "usage.jsonl"
    path.write_text('{"usd": 0.1}\n{"usd": 0.2, "note": "stary format"}\n', "utf-8")
    assert Ledger(path, 1.0).spent == pytest.approx(0.3)


@pytest.mark.parametrize("code", [408, 500, 503, 504])
def test_server_error_keeps_worst_case(tmp_path: Path, code: int) -> None:
    policy = _policy(tmp_path, FakeApi(*[_http_error(code) for _ in range(ATTEMPTS)]))
    with pytest.raises(TeacherAbort):
        policy([], [], "auto")
    assert policy.ledger.spent >= ATTEMPTS * PRICE.cost(0, 8192)


def test_rate_limit_is_not_charged(tmp_path: Path) -> None:
    policy = _policy(tmp_path, FakeApi(*[_http_error(429) for _ in range(ATTEMPTS)]))
    with pytest.raises(TeacherAbort):
        policy([], [], "auto")
    assert policy.ledger.spent == 0


def test_unreadable_error_body_is_still_handled(tmp_path: Path) -> None:
    class Broken(io.BytesIO):
        def read(self, *args: Any) -> bytes:
            raise ConnectionResetError

    errors = [
        urllib.error.HTTPError("https://x", 503, "err", Message(), Broken())
        for _ in range(ATTEMPTS)
    ]
    with pytest.raises(TeacherAbort, match="503"):
        _policy(tmp_path, FakeApi(*errors))([], [], "auto")


@pytest.mark.parametrize("token", ["tajne\r", "ta jne", "tajne\n", "tąjne"])
def test_token_with_bad_characters_is_refused_without_echo(tmp_path: Path, token: str) -> None:
    ledger = Ledger(tmp_path / "usage.jsonl", 1.0)
    with pytest.raises(ValueError, match="HF_TOKEN") as info:
        TeacherPolicy("m", token, PRICE, ledger, 0, 0.0)
    assert "jne" not in str(info.value)


@pytest.mark.parametrize("reason", ["error"])
def test_provider_failure_in_200_aborts(tmp_path: Path, reason: str) -> None:
    payload = {
        "choices": [{"message": {"content": None}, "finish_reason": reason}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 0},
    }
    policy = _policy(tmp_path, FakeApi(io.BytesIO(json.dumps(payload).encode())))
    with pytest.raises(TeacherAbort, match=reason):
        policy([], [], "auto")
    assert policy.ledger.spent > 0


@pytest.mark.parametrize("code", [400, 413, 422])
def test_rejected_request_concerns_only_the_task(tmp_path: Path, code: int) -> None:
    api = FakeApi(_http_error(code))
    with pytest.raises(TaskRejected, match=str(code)):
        _policy(tmp_path, api)([], [], "auto")
    assert len(api.requests) == 1


def test_two_ledgers_on_one_file_share_the_limit(tmp_path: Path) -> None:
    first = Ledger(tmp_path / "usage.jsonl", 1.0)
    second = Ledger(tmp_path / "usage.jsonl", 1.0)
    first.reserve(0.9)
    with pytest.raises(TeacherAbort, match="limit"):
        second.reserve(0.9)


@pytest.mark.parametrize(
    "outcome",
    [
        urllib.error.HTTPError("https://x", 401, "err", Message(), io.BytesIO(b"bad Bearer tajne")),
        io.BytesIO(b'{"error": "bad Bearer tajne"}'),
    ],
)
def test_echoed_token_is_redacted(tmp_path: Path, outcome: Any) -> None:
    policy = _policy(tmp_path, FakeApi(outcome))
    with pytest.raises(TeacherAbort) as info:
        policy([], [], "auto")
    assert "tajne" not in str(info.value)
    assert "tajne" not in (tmp_path / "usage.jsonl").read_text("utf-8")


def test_higher_reported_cost_is_counted(tmp_path: Path) -> None:
    usage = {"prompt_tokens": 1, "completion_tokens": 1, "cost": 0.5}
    policy = _policy(tmp_path, FakeApi(_reply(usage=usage)))
    policy([], [], "auto")
    assert policy.ledger.spent == pytest.approx(0.5)


@pytest.mark.parametrize("cost", [True, False, 10**400, -1, "0.5", None])
def test_every_settled_line_reloads(tmp_path: Path, cost: Any) -> None:
    usage = {"prompt_tokens": 1000, "completion_tokens": 100, "cost": cost}
    policy = _policy(tmp_path, FakeApi(_reply(usage=usage)))
    policy([], [], "auto")
    assert Ledger(tmp_path / "usage.jsonl", 1.0).spent == pytest.approx(0.00013)


def test_content_filter_rejects_only_the_task(tmp_path: Path) -> None:
    payload = {
        "choices": [{"message": {"content": None}, "finish_reason": "content_filter"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 0},
    }
    policy = _policy(tmp_path, FakeApi(io.BytesIO(json.dumps(payload).encode())))
    with pytest.raises(TaskRejected, match="content_filter"):
        policy([], [], "auto")
    assert policy.ledger.spent > 0


def test_token_cut_by_truncation_does_not_leak(tmp_path: Path) -> None:
    body = json.dumps({"error": "x" * 286 + "tajne"}).encode()
    with pytest.raises(TeacherAbort) as info:
        _policy(tmp_path, FakeApi(io.BytesIO(body)))([], [], "auto")
    assert "taj" not in str(info.value)


@pytest.mark.parametrize(
    "function", [{"name": "", "arguments": "{}"}, {"name": "grep", "arguments": {"a": 1}}]
)
def test_broken_tool_call_from_model_rejects_only_the_task(
    tmp_path: Path, function: dict[str, Any]
) -> None:
    payload = {
        "choices": [{"message": {"tool_calls": [{"id": "c", "function": function}]}}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1},
    }
    policy = _policy(tmp_path, FakeApi(io.BytesIO(json.dumps(payload).encode())))
    with pytest.raises(TaskRejected):
        policy([], [], "auto")
    assert policy.ledger.spent > 0


def test_unknown_finish_reason_aborts(tmp_path: Path) -> None:
    payload = {
        "choices": [{"message": {"content": ""}, "finish_reason": "insufficient_system_resource"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 0},
    }
    policy = _policy(tmp_path, FakeApi(io.BytesIO(json.dumps(payload).encode())))
    with pytest.raises(TeacherAbort, match="insufficient_system_resource"):
        policy([], [], "auto")


def test_overflowing_cost_is_recorded_as_worst_case(tmp_path: Path) -> None:
    usage = {"prompt_tokens": 10**308, "completion_tokens": 10**308}
    policy = _policy(tmp_path, FakeApi(_reply(usage=usage)))
    policy.price = Price(10, 10)  # dopiero przy wyższej cenie iloczyn daje nieskończoność
    policy.ledger.max_usd = 10.0
    policy([], [], "auto")
    assert Ledger(tmp_path / "usage.jsonl", 10.0).spent >= policy.price.cost(0, 8192)


def test_reply_with_bom_is_read(tmp_path: Path) -> None:
    body = b"\xef\xbb\xbf" + _reply().getvalue()
    assert _policy(tmp_path, FakeApi(io.BytesIO(body)))([], [], "auto").tool_calls


def test_cost_over_the_limit_aborts_after_recording_it(tmp_path: Path) -> None:
    usage = {"prompt_tokens": 1, "completion_tokens": 1, "cost": 2.0}
    policy = _policy(tmp_path, FakeApi(_reply(usage=usage)))
    with pytest.raises(TeacherAbort, match="przekroczony"):
        policy([], [], "auto")
    assert Ledger(tmp_path / "usage.jsonl", 1.0).spent == pytest.approx(2.0)


@pytest.mark.parametrize("max_usd", ["0", "-1", "nan", "inf"])
def test_main_refuses_bad_limit_before_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, max_usd: str
) -> None:
    def fail(*args: Any) -> None:
        raise AssertionError("sieć")

    monkeypatch.setenv("HF_TOKEN", "t")
    monkeypatch.setattr(teacher, "fetch_price", fail)
    monkeypatch.setattr(teacher, "load_training_tasks", fail)
    args = ["--teacher", "qwen4-35b", "--gold", "g", "--out", str(tmp_path / "o")]
    with pytest.raises(SystemExit):
        main([*args, "--max-usd", max_usd])


@pytest.mark.parametrize("tool_calls", ["to nie lista", {"a": 1}, [1]])
def test_wrong_tool_calls_shape_is_an_api_failure(tmp_path: Path, tool_calls: Any) -> None:
    payload = {"choices": [{"message": {"tool_calls": tool_calls}}]}
    api = FakeApi(io.BytesIO(json.dumps(payload).encode()))
    with pytest.raises(TeacherAbort):
        _policy(tmp_path, api)([], [], "auto")


def test_empty_token_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="HF_TOKEN"):
        TeacherPolicy("m", "", PRICE, Ledger(tmp_path / "u.jsonl", 1.0), 0, 0.0)


def test_deeply_nested_json_is_an_api_failure(tmp_path: Path) -> None:
    deep = b"[" * 200_000
    api = FakeApi(*[io.BytesIO(deep) for _ in range(ATTEMPTS)])
    with pytest.raises(TeacherAbort):
        _policy(tmp_path, api)([], [], "auto")
    with pytest.raises(TeacherAbort, match="listy modeli"):
        fetch_price("m", "a", open_url=lambda url, timeout: io.BytesIO(deep))


def test_llama_timings_in_reply_are_ignored(tmp_path: Path) -> None:
    payload = {**json.loads(_reply().getvalue()), "timings": {"inne": "pole"}}
    api = FakeApi(io.BytesIO(json.dumps(payload).encode()))
    assert _policy(tmp_path, api)([], [], "auto").tool_calls


def test_ledger_hold_settles_worst_case_on_unhandled_exception(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "usage.jsonl", 1.0)
    with pytest.raises(RuntimeError, match="boom"), ledger.hold(0.25):
        raise RuntimeError("boom")
    assert ledger.spent == pytest.approx(0.25)
    entry = json.loads((tmp_path / "usage.jsonl").read_text("utf-8").splitlines()[-1])
    assert entry["usd"] == pytest.approx(0.25)
    assert "nierozliczona" in entry["note"]


def test_price_change_on_resume_is_refused(tmp_path: Path) -> None:
    from anna_grep.train.collect import TrainingDataError, write_or_check_meta

    meta_path = tmp_path / "out.jsonl.meta.json"
    base = {
        "model": "m",
        "gold": "g",
        "problems_dataset": "swegym",
        "temperature": 0.8,
        "seed_base": 0,
        "server": {},
        "policy": {},
        "budget": {},
        "tool_limits": {},
        "price_usd_per_mtok": {"input": 0.1, "output": 0.3},
    }
    write_or_check_meta(meta_path, base)
    with pytest.raises(TrainingDataError, match="price_usd_per_mtok"):
        changed = {**base, "price_usd_per_mtok": {"input": 0.2, "output": 0.3}}
        write_or_check_meta(meta_path, changed)
