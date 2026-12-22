"""Protokół czatu OpenAI wspólny dla llama.cpp i nauczyciela: parser i blokada przekierowań."""

from __future__ import annotations

import math
import urllib.request
from typing import Any

from anna_grep.agent.loop import AssistantTurn, PolicyError, ToolCall


class NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Blokuje przekierowania HTTP: żądanie na loopback nie ucieknie na inny host, a token HF
    (`train.teacher`) nie trafi pod inny adres."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        return None


def parse_response(payload: Any) -> AssistantTurn:
    if not isinstance(payload, dict):
        raise PolicyError(f"nieoczekiwana odpowiedź serwera: {str(payload)[:300]}")
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise PolicyError(f"nieoczekiwana odpowiedź serwera: {str(payload)[:300]}")
    choice = choices[0]
    message = choice.get("message")
    if not isinstance(message, dict):
        raise PolicyError(f"nieoczekiwana odpowiedź serwera: {str(payload)[:300]}")
    raw_calls = message.get("tool_calls")
    if raw_calls is None:
        raw_calls = []
    if not isinstance(raw_calls, list):
        raise PolicyError("niepoprawne pole tool_calls w odpowiedzi serwera")
    calls: list[ToolCall] = []
    for i, c in enumerate(raw_calls):
        if not isinstance(c, dict):
            raise PolicyError("niepoprawny element tool_calls w odpowiedzi serwera")
        fn = c.get("function")
        if not isinstance(fn, dict):
            raise PolicyError("brak obiektu function w wywołaniu narzędzia")
        name = fn.get("name")
        if not isinstance(name, str) or not name:
            raise PolicyError("brak nazwy narzędzia w odpowiedzi serwera")
        raw_args = fn.get("arguments")
        if raw_args is None:
            arguments = ""
        elif isinstance(raw_args, str):
            arguments = raw_args
        else:
            raise PolicyError("pole arguments w wywołaniu narzędzia musi być napisem")
        calls.append(ToolCall(id=str(c.get("id") or f"call-{i}"), name=name, arguments=arguments))
    usage = payload.get("usage")
    if usage is None:
        usage = {}
    if not isinstance(usage, dict):
        raise PolicyError("niepoprawne pole usage w odpowiedzi serwera")
    for key in ("prompt_tokens", "completion_tokens"):
        value = usage.get(key)
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int) or value < 0
        ):
            raise PolicyError(f"niepoprawne pole {key} w odpowiedzi serwera")
    content = message.get("content")
    if content is not None and not isinstance(content, str):
        raise PolicyError("niepoprawne pole content w odpowiedzi serwera")
    finish_reason = choice.get("finish_reason")
    if finish_reason is not None and not isinstance(finish_reason, str):
        raise PolicyError("niepoprawne pole finish_reason w odpowiedzi serwera")
    timings = payload.get("timings")
    if timings is not None:
        if not isinstance(timings, dict):
            raise PolicyError("niepoprawne pole timings w odpowiedzi serwera")
        for key in ("prompt_n", "predicted_n", "cache_n"):
            if key in timings:
                value = timings[key]
                if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    raise PolicyError(f"niepoprawne pole timings.{key} w odpowiedzi serwera")
        for key in ("prompt_ms", "predicted_ms"):
            if key in timings:
                value = timings[key]
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise PolicyError(f"niepoprawne pole timings.{key} w odpowiedzi serwera")
                if isinstance(value, float) and (not math.isfinite(value) or value < 0):
                    raise PolicyError(f"niepoprawne pole timings.{key} w odpowiedzi serwera")
                if isinstance(value, int) and value < 0:
                    raise PolicyError(f"niepoprawne pole timings.{key} w odpowiedzi serwera")
        for key in ("prompt_n", "prompt_ms", "predicted_ms"):
            if key not in timings:
                raise PolicyError(f"brak pola timings.{key} w odpowiedzi serwera")
    return AssistantTurn(
        content=content,
        tool_calls=calls,
        prompt_tokens=usage.get("prompt_tokens"),
        completion_tokens=usage.get("completion_tokens"),
        finish_reason=finish_reason,
        timings=timings,
    )
