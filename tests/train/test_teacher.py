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
from anna_grep.train.teacher import (
    ATTEMPTS,
    Ledger,
    Price,
    TeacherAbort,
    TeacherPolicy,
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
    Ledger(tmp_path / "usage.jsonl", 1.0).charge(0.9999)
    api = FakeApi(_reply())
    with pytest.raises(TeacherAbort, match="limit"):
        _policy(tmp_path, api)([], [], "auto")
    assert api.requests == []


def test_retries_transient_error(tmp_path: Path) -> None:
    api = FakeApi(_http_error(429), _reply())
    assert _policy(tmp_path, api)([], [], "auto").tool_calls
    assert len(api.requests) == 2


@pytest.mark.parametrize("code", [302, 401, 402, 400])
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
