"""Przebiegi na tokenach: tekst jak z szablonu, maska, odczyt wywołań i równoległość.

Token to jeden znak, a szablon jest uproszczony, więc testy nie potrzebują `transformers`.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from anna_grep.agent.llama import MODELS
from anna_grep.agent.loop import D020, Episode, MalformedReply, run_episode
from anna_grep.agent.prompts import TOOL_SPECS
from anna_grep.answer import Location
from anna_grep.harness.scoring import gold_task_from_record
from anna_grep.limits import AGENT_LIMITS, DEFAULT_MAX_LINES, MAX_FILES
from anna_grep.tools import RepoTools
from anna_grep.train.rollout import (
    ANSWER_PREFILL,
    MAX_ANSWER_ATTEMPTS,
    RewardWeights,
    RolloutError,
    Sampled,
    TokenPolicy,
    parse_reply,
    reward_from_scores,
    run_parallel,
    score_answer,
)
from anna_grep.train.trl_step import make_synthetic_task

PREFILL = '<function name="finish">'
GREP = '<function name="grep"><param name="pattern">def main</param></function>'
FINISH_ARGS = (
    '<param name="locations">[{"path": "src/app.py", "start_line": 3, "end_line": 6}]</param>'
    "</function>"
)
END = "<|im_end|>"


def render(messages: list[dict[str, Any]], add_generation_prompt: bool) -> str:
    out = ""
    for m in messages:
        out += f"<|im_start|>{m['role']}\n{m['content']}"
        for call in m.get("tool_calls", []):
            params = "".join(
                f'<param name="{k}">{v}</param>' for k, v in call["function"]["arguments"].items()
            )
            out += f'<function name="{call["function"]["name"]}">{params}</function>'
        out += f"{END}\n"
    return out + ("<|im_start|>assistant\n" if add_generation_prompt else "")


def encode(text: str) -> list[int]:
    return [ord(c) for c in text]


def decode(ids: list[int]) -> str:
    return "".join(map(chr, ids))


def _play(
    tmp_path: Path, replies: list[str], *, max_context: int = 100_000
) -> tuple[Episode, TokenPolicy]:
    make_synthetic_task(tmp_path / "repo")
    queue = iter(replies)
    policy = TokenPolicy(
        render=render,
        encode=encode,
        decode=decode,
        submit=lambda _: (lambda ids: Sampled(ids, [-0.5] * len(ids)))(encode(next(queue))),
        max_tokens=100,
        max_context=max_context,
    )
    tools = RepoTools(tmp_path / "repo", AGENT_LIMITS)
    return run_episode(policy, tools, "main prints nothing", D020), policy


def _sampled_text(policy: TokenPolicy) -> str:
    t = policy.trajectory
    return decode([i for i, m in zip(t.completion_ids, t.mask, strict=True) if m])


def test_sekwencja_to_tekst_szablonu_a_maska_obejmuje_tylko_tokeny_modelu(tmp_path: Path) -> None:
    replies = [GREP + END, PREFILL + FINISH_ARGS + END]
    episode, policy = _play(tmp_path, replies)
    assert episode.status == "ok"
    assert _sampled_text(policy) == "".join(replies)
    assert policy.trajectory.drift_turns == 0
    history = decode(policy.trajectory.context).removesuffix(replies[-1])
    assert "src/app.py:3:def main():" in history
    assert "Turns with tools left: 3." in history
    assert history.endswith("<|im_start|>assistant\n")
    assert len(policy.trajectory.logprobs) == len(policy.trajectory.completion_ids)


def test_krok_tylko_odpowiedz_ma_prefill_poza_maska(tmp_path: Path) -> None:
    grep = '<function name="grep"><param name="pattern">x{}</param></function>'
    rest = 'src/app.py", "start_line": 3, "end_line": 6}]</param></function>' + END
    replies = [grep.format(i) + END for i in range(4)] + [rest]
    episode, policy = _play(tmp_path, replies)
    assert episode.status == "ok"
    assert _sampled_text(policy).endswith(f"</function>{END}{rest}")
    assert decode(policy.trajectory.context).endswith(ANSWER_PREFILL + rest)


def test_tura_zapisana_inaczej_niz_szablon_jest_liczona(tmp_path: Path) -> None:
    _, policy = _play(tmp_path, [GREP + "\n" + END, PREFILL + FINISH_ARGS + END])
    assert policy.trajectory.drift_turns == 1


def test_uciete_wywolanie_kosztuje_ture_i_zostaje_w_sekwencji(tmp_path: Path) -> None:
    cut = '<function name="grep"><param name="pattern">def'
    episode, policy = _play(tmp_path, [cut, PREFILL + FINISH_ARGS + END])
    assert episode.status == "ok"
    assert episode.turns[0].calls[0].status == "malformed"
    assert episode.tool_turns == 1
    text = decode(policy.trajectory.context)
    assert f"{cut}{END}\n<|im_start|>user\nYour previous reply contained a malformed" in text
    assert policy.trajectory.drift_turns == 0


def test_drugi_token_konca_zamyka_ture_jak_w_llama_server(tmp_path: Path) -> None:
    episode, _ = _play(tmp_path, [PREFILL + FINISH_ARGS + "</s>"])
    assert episode.status == "ok"
    assert (episode.turns[0].content, episode.turns[0].finish_reason) == ("", "stop")


def test_za_dlugi_kontekst_konczy_przebieg_porazka(tmp_path: Path) -> None:
    episode, policy = _play(tmp_path, [GREP + END], max_context=1)
    assert episode.status == "failed"
    assert policy.trajectory.completion_ids == []


def test_pusta_tura_silnika_to_blad_infrastruktury(tmp_path: Path) -> None:
    with pytest.raises(RolloutError, match="pustą turę"):
        _play(tmp_path, [""])


def test_typ_wartosci_wynika_ze_schematu() -> None:
    text = (
        'Look. <function name="grep"><param name="pattern">123</param>'
        '<param name="ignore_case">true</param></function>\n'
        '<function name="read"><param name="path">a.py</param>'
        '<param name="start_line">7</param></function>'
    )
    content, calls = parse_reply(text, TOOL_SPECS)
    assert content == "Look."
    assert [json.loads(c.arguments) for c in calls] == [
        {"pattern": "123", "ignore_case": True},
        {"path": "a.py", "start_line": 7},
    ]


def test_cdata_zostaje_dosłowne() -> None:
    text = (
        '<function name="grep"><param name="pattern"><![CDATA[a<b & </param>]]></param></function>'
    )
    _, calls = parse_reply(text, TOOL_SPECS)
    assert json.loads(calls[0].arguments) == {"pattern": "a<b & </param>"}


@pytest.mark.parametrize(
    "text",
    [
        '<function name="grep"><param name="pattern">x',
        '<function name="grep"><param name="pattern">x</param>',
        '<function name="grep"><param name="pattern"><![CDATA[x</param></function>',
        '<function name="read"><param name="start_line">x</param></function>',
        '<function name="read"><param name="start_line">{1}</param></function>',
    ],
)
def test_zle_zapisane_wywolanie(text: str) -> None:
    with pytest.raises(MalformedReply):
        parse_reply(text, TOOL_SPECS)


def test_literal_pythona_z_szablonu_jest_przyjmowany() -> None:
    text = (
        '<function name="grep"><param name="pattern">x</param>'
        '<param name="ignore_case">False</param></function>'
        """<function name="finish"><param name="locations">[{'path': 'a.py', 'start_line': 1, """
        """'end_line': 2}]</param></function>"""
    )
    _, calls = parse_reply(text, TOOL_SPECS)
    assert json.loads(calls[0].arguments) == {"pattern": "x", "ignore_case": False}
    assert json.loads(calls[1].arguments) == {
        "locations": [{"path": "a.py", "start_line": 1, "end_line": 2}]
    }


def test_liczba_zapisana_jako_napis_jest_liczba() -> None:
    """Zmierzone na L4: `"start_line": "55"`; gramatyka llama-server dopuszcza tylko 55."""
    text = (
        '<function name="read"><param name="path">12</param><param name="start_line">"3"</param>'
        '</function><function name="finish"><param name="locations">'
        '[{"path": "7", "start_line": "55", "end_line": "162"}]</param></function>'
    )
    _, calls = parse_reply(text, TOOL_SPECS)
    assert json.loads(calls[0].arguments) == {"path": "12", "start_line": 3}
    assert json.loads(calls[1].arguments) == {
        "locations": [{"path": "7", "start_line": 55, "end_line": 162}]
    }


@pytest.mark.parametrize("value", ['"55-60"', '" 55"', '"-5"', '"٥"', '""', "5.0", "true"])
def test_napis_inny_niz_liczba_nie_jest_zgadywany(value: str) -> None:
    text = (
        '<function name="finish"><param name="locations">'
        f'[{{"path": "a.py", "start_line": {value}, "end_line": 9}}]</param></function>'
    )
    _, calls = parse_reply(text, TOOL_SPECS)
    assert json.loads(calls[0].arguments)["locations"][0]["start_line"] == json.loads(value)


def test_prefill_zaczyna_sie_jak_w_llama_server() -> None:
    assert ANSWER_PREFILL.startswith(MODELS["minicpm5-2b-q4_k_s"].answer_prefill)


GOOD_ITEM = '{"path": "src/app.py", "start_line": 3, "end_line": 6}'


def _finish(items: str) -> str:
    return f'{PREFILL}<param name="locations">[{items}]</param></function>' + END


@pytest.mark.parametrize(
    "bad",
    [
        _finish('{"path": "src/app.py", "start_line": 3}'),
        _finish('{"path": "src/app.py", "start_line": 1, "end_line": -1}'),
        _finish('{"path": "src/app.py", "start_line": "3", "end_line": "6}'),
        _finish('{"path": "src/app.py", "start_line": 3, "end_line": 6, "why": "x"}'),
        _finish(", ".join([GOOD_ITEM] * 11)),
        f'{PREFILL}<param name="locations">[{GOOD_ITEM}]</param>' + END,
        f'{PREFILL}<param name="note">"x"</param></function>' + END,
    ],
)
def test_odpowiedz_blokowana_przez_gramatyke_jest_losowana_ponownie(
    tmp_path: Path, bad: str
) -> None:
    good = _finish(GOOD_ITEM)
    episode, policy = _play(tmp_path, [bad, good])
    assert episode.status == "ok"
    assert episode.locations == [Location("src/app.py", 3, 6)]
    assert _sampled_text(policy) == good
    assert len(policy.trajectory.logprobs) == len(policy.trajectory.completion_ids)
    assert (policy.trajectory.rejected_answers, policy.trajectory.blocked_answer) == (1, False)


def test_ponowne_losowanie_w_kroku_tylko_odpowiedz_zachowuje_prefill(tmp_path: Path) -> None:
    grep = '<function name="grep"><param name="pattern">x{}</param></function>' + END
    bad = 'src/app.py", "start_line": 3}]</param></function>' + END
    good = 'src/app.py", "start_line": 3, "end_line": 6}]</param></function>' + END
    episode, policy = _play(tmp_path, [*(grep.format(i) for i in range(4)), bad, good])
    assert episode.status == "ok"
    assert decode(policy.trajectory.context).endswith(ANSWER_PREFILL + good)
    assert bad not in decode(policy.trajectory.context)
    assert policy.trajectory.rejected_answers == 1


def test_po_limicie_prob_zla_odpowiedz_zostaje_i_jest_oznaczona(tmp_path: Path) -> None:
    bad = _finish('{"path": "src/app.py", "start_line": 3}')
    episode, policy = _play(tmp_path, [bad] * MAX_ANSWER_ATTEMPTS)
    assert episode.status == "failed"
    assert _sampled_text(policy) == bad
    assert policy.trajectory.rejected_answers == MAX_ANSWER_ATTEMPTS - 1
    assert policy.trajectory.blocked_answer


@pytest.mark.parametrize(
    "answer",
    [
        _finish('{"path": "src/app.py", "start_line": 6, "end_line": 3}'),
        _finish('{"path": "nie/ma.py", "start_line": 1, "end_line": 2}'),
        _finish('{"path": "src/app.py", "start_line": "3", "end_line": "6"}'),
        _finish("{'path': 'src/app.py', 'start_line': 3, 'end_line': 6}"),
    ],
)
def test_co_gramatyka_przepuszcza_albo_parser_czyta_tak_samo_nie_jest_losowane(
    tmp_path: Path, answer: str
) -> None:
    _, policy = _play(tmp_path, [answer])
    assert _sampled_text(policy) == answer
    assert (policy.trajectory.rejected_answers, policy.trajectory.blocked_answer) == (0, False)


def test_tekst_bez_wywolan() -> None:
    assert parse_reply(" nic ", TOOL_SPECS) == ("nic", [])


def test_nagroda_laczy_pliki_i_linie(tmp_path: Path) -> None:
    record, _ = make_synthetic_task(tmp_path / "gold")
    gold = gold_task_from_record(record)
    good, _ = _play(tmp_path, [PREFILL + FINISH_ARGS + END])
    assert score_answer(good.locations, gold, RewardWeights()) == (1.0, 1.0, 1.0)
    failed, _ = _play(tmp_path, [GREP + END], max_context=1)
    assert score_answer(failed.locations, gold, RewardWeights())[0] == 0.0


def test_nagroda_liczy_tylko_to_co_dostaje_uzytkownik(tmp_path: Path) -> None:
    record, _ = make_synthetic_task(tmp_path / "gold")
    gold = gold_task_from_record(record)
    good = Location("src/app.py", 3, 6)
    others = [Location(f"x{i}.py", 1, 1) for i in range(MAX_FILES)]
    assert score_answer([*others, good], gold, RewardWeights())[0] == 0.0
    long = Location("x.py", 1, DEFAULT_MAX_LINES)
    assert score_answer([long, good], gold, RewardWeights())[0] == 0.0


def test_nagroda_bez_metryki_linii_to_f1_plikow() -> None:
    assert reward_from_scores(0.8, None, RewardWeights()) == 0.8
    assert reward_from_scores(1.0, 0.5, RewardWeights(file=0.5, line=0.5)) == 0.75


@pytest.mark.parametrize(("file", "line"), [(0.5, 0.6), (-0.5, 1.5)])
def test_zle_wagi(file: float, line: float) -> None:
    with pytest.raises(ValueError, match="wagi nagrody"):
        RewardWeights(file=file, line=line)


def _asks(times: int) -> Callable[[Any], int]:
    def episode(submit: Any) -> int:
        return sum(submit([times]).ids[0] for _ in range(times))

    return episode


def test_zapytania_ida_w_paczkach_a_wyniki_wracaja_w_kolejnosci() -> None:
    sizes: list[int] = []

    def generate(prompts: list[list[int]]) -> list[Sampled]:
        sizes.append(len(prompts))
        return [Sampled([p[0] * 10]) for p in prompts]

    assert run_parallel([_asks(1), _asks(3), _asks(2)], generate) == [10, 90, 40]
    assert sizes == [3, 2, 1]


def test_blad_silnika_przerywa_i_nie_wiesza_watkow() -> None:
    def generate(_: list[list[int]]) -> list[Sampled]:
        raise ValueError("brak pamięci")

    with pytest.raises(ValueError, match="brak pamięci"):
        run_parallel([_asks(1), _asks(1)], generate)


def test_zla_liczba_odpowiedzi_to_blad() -> None:
    with pytest.raises(RolloutError, match="0 odpowiedzi na 1"):
        run_parallel([_asks(1)], lambda _: [])


def test_blad_przebiegu_nie_staje_sie_wynikiem() -> None:
    def broken(_: Any) -> int:
        raise RolloutError("dysk")

    with pytest.raises(RolloutError, match="dysk"):
        run_parallel([broken, _asks(2)], lambda ps: [Sampled([1]) for _ in ps])


def test_pusta_lista_przebiegow() -> None:
    assert run_parallel([], lambda _: []) == []
