"""Wybór przebiegów do SFT: każdy powód odrzucenia, deduplikacja i limit na zadanie."""

import json
from pathlib import Path
from typing import Any

import pytest

from anna_grep.agent.prompts import tool_specs
from anna_grep.train.select import (
    SelectError,
    SFTFormatError,
    load_samples,
    main,
    select,
    sft_messages,
)

FINISH_ARGS = '{"locations": [{"path": "a.py", "start_line": 1, "end_line": 2}]}'
# Wynik `grep` pokazuje wszystkie linie, które podają przykłady w tym pliku.
GREP_RESULT = "\n".join([*(f"a.py:{n}:bar" for n in range(1, 10)), "b.py:1:bar"])
MESSAGES: list[dict[str, Any]] = [
    {"role": "system", "content": "Jesteś agentem."},
    {"role": "user", "content": "Budget: at most 4 turns"},
    {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "grep-0",
                "type": "function",
                "function": {"name": "grep", "arguments": '{"pattern": "def bar"}'},
            }
        ],
    },
    {"role": "tool", "tool_call_id": "grep-0", "content": GREP_RESULT},
    {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "finish-0",
                "type": "function",
                "function": {"name": "finish", "arguments": FINISH_ARGS},
            }
        ],
    },
]


def _record(**overrides: Any) -> dict[str, Any]:
    record: dict[str, Any] = {
        "instance_id": "train__a-1",
        "sample": 0,
        "seed": 7,
        "temperature": 0.8,
        "status": "ok",
        "reason": None,
        "tool_turns": 1,
        "budget_violations": 0,
        "file_f1": 1.0,
        "line_f1": 1.0,
        "locations": [["a.py", 1, 2]],
        "rejected": [],
        "messages": json.loads(json.dumps(MESSAGES)),
    }
    record.update(overrides)
    return record


def test_rekord_sft_ma_argumenty_jako_slowniki() -> None:
    selection = select([_record()])
    assert len(selection.kept) == 1
    kept = selection.kept[0]
    assert kept["instance_id"] == "train__a-1"
    assert kept["tools"] == tool_specs(None)
    calls = kept["messages"][2]["tool_calls"]
    assert calls[0]["function"]["arguments"] == {"pattern": "def bar"}
    finish = kept["messages"][4]["tool_calls"][0]["function"]["arguments"]
    assert finish["locations"][0]["path"] == "a.py"


def test_konwersja_nie_modyfikuje_wejscia() -> None:
    original = json.loads(json.dumps(MESSAGES))
    converted = sft_messages(MESSAGES)
    assert converted[2]["tool_calls"][0]["function"]["arguments"] == {"pattern": "def bar"}
    assert original == MESSAGES  # napis JSON zostaje w przebiegu wejściowym
    assert isinstance(MESSAGES[2]["tool_calls"][0]["function"]["arguments"], str)


def test_argumenty_juz_slownikiem_przechodza() -> None:
    messages = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "c",
                    "type": "function",
                    "function": {"name": "glob", "arguments": {"pattern": "*.py"}},
                }
            ],
        }
    ]
    assert sft_messages(messages)[0]["tool_calls"][0]["function"]["arguments"] == {
        "pattern": "*.py"
    }


@pytest.mark.parametrize("raw", ["{nie json", '["a.py"]', "123"])
def test_zle_argumenty_koncza_sie_bledem(raw: str) -> None:
    with pytest.raises(SFTFormatError):
        sft_messages(
            [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "c",
                            "type": "function",
                            "function": {"name": "grep", "arguments": raw},
                        }
                    ],
                }
            ]
        )


def test_puste_argumenty_to_pusty_slownik() -> None:
    messages = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "c", "type": "function", "function": {"name": "glob", "arguments": ""}}
            ],
        }
    ]
    assert sft_messages(messages)[0]["tool_calls"][0]["function"]["arguments"] == {}


def test_argumenty_o_zlym_typie_koncza_sie_bledem() -> None:
    with pytest.raises(SFTFormatError, match="typ"):
        sft_messages(
            [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "c",
                            "type": "function",
                            "function": {"name": "grep", "arguments": 3},
                        }
                    ],
                }
            ]
        )


# --- powody odrzucenia -------------------------------------------------------------------


def _reasons(records: list[dict[str, Any]], **kwargs: Any) -> dict[str, int]:
    selection = select(records, **kwargs)
    assert not selection.kept
    return dict(selection.counts)


def test_status_nie_ok_jest_odrzucany() -> None:
    counts = _reasons([_record(status="failed")])
    assert counts == {"status": 1}


def test_naruszenie_budzetu_jest_odrzucane() -> None:
    counts = _reasons([_record(budget_violations=2)])
    assert counts == {"budget": 1}


def test_odrzucona_lokalizacja_jest_odrzucana() -> None:
    counts = _reasons([_record(rejected=[{"index": 1, "reason": "poza plikiem"}])])
    assert counts == {"rejected_locations": 1}


def test_file_f1_mniejszy_od_jedynki_jest_odrzucany() -> None:
    counts = _reasons([_record(file_f1=0.5)])
    assert counts == {"file_f1": 1}


@pytest.mark.parametrize("line_f1", [0.79, 0.0, None, "0.9"])
def test_line_f1_ponizej_progu_jest_odrzucany(line_f1: Any) -> None:
    counts = _reasons([_record(line_f1=line_f1)])
    assert counts == {"line_f1": 1}


def test_line_f1_na_progu_przechodzi() -> None:
    assert len(select([_record(line_f1=0.8)]).kept) == 1


def test_za_duzo_tur_jest_odrzucane() -> None:
    counts = _reasons([_record(tool_turns=5)])
    assert counts == {"tool_turns": 1}
    assert len(select([_record(tool_turns=4)]).kept) == 1


def test_brak_pola_konczy_sie_wyjatkiem() -> None:
    record = _record()
    del record["messages"]
    with pytest.raises(SelectError, match="messages"):
        select([record])


# --- deduplikacja i limit ----------------------------------------------------------------


def test_duplikat_tej_samej_odpowiedzi_jest_odrzucany() -> None:
    first = _record(sample=0, messages=_messages_with("pierwsza"))
    second = _record(sample=1, tool_turns=2, messages=_messages_with("druga"))
    selection = select([first, second])
    assert len(selection.kept) == 1
    assert selection.counts == {"duplicate": 1}
    # zostaje próba z mniejszą liczbą tur (tu: pierwsza)
    assert selection.kept[0]["messages"][1]["content"] == "pierwsza"


def test_duplikat_zostawia_najlepsza_probe() -> None:
    worse = _record(sample=0, tool_turns=3, messages=_messages_with("wolna"))
    better = _record(sample=1, tool_turns=1, messages=_messages_with("szybka"))
    selection = select([worse, better])
    assert len(selection.kept) == 1
    assert selection.counts == {"duplicate": 1}
    assert selection.kept[0]["messages"][1]["content"] == "szybka"


def _messages_with(marker: str) -> list[dict[str, Any]]:
    messages = json.loads(json.dumps(MESSAGES))
    messages[1]["content"] = marker
    return messages


def test_limit_na_zadanie_zostawia_najwyzsze_line_f1() -> None:
    records = [
        _record(
            sample=0, line_f1=0.85, locations=[["a.py", 1, 1]], messages=_messages_with("0,85")
        ),
        _record(
            sample=1, line_f1=0.95, locations=[["a.py", 2, 2]], messages=_messages_with("0,95")
        ),
        _record(
            sample=2, line_f1=0.90, locations=[["a.py", 3, 3]], messages=_messages_with("0,90")
        ),
    ]
    selection = select(records, max_per_task=2)
    assert len(selection.kept) == 2
    assert selection.counts == {"limit": 1}
    kept = {r["messages"][1]["content"] for r in selection.kept}
    assert kept == {"0,95", "0,90"}  # wypada 0,85


def test_remis_line_f1_rozstrzyga_mniej_tur() -> None:
    slow = _record(
        sample=0,
        line_f1=0.9,
        tool_turns=3,
        locations=[["a.py", 1, 1]],
        messages=_messages_with("wolna"),
    )
    fast = _record(
        sample=1,
        line_f1=0.9,
        tool_turns=1,
        locations=[["a.py", 9, 9]],
        messages=_messages_with("szybka"),
    )
    selection = select([slow, fast], max_per_task=1)
    assert len(selection.kept) == 1
    assert selection.kept[0]["messages"][1]["content"] == "szybka"


def test_rozne_zadania_nie_konkuruja() -> None:
    records = [_record(instance_id="a"), _record(instance_id="b", locations=[["b.py", 1, 1]])]
    selection = select(records)
    assert len(selection.kept) == 2 and selection.tasks_with_examples == 2


def test_raport_pokazuje_wszystkie_powody() -> None:
    selection = select(
        [_record(status="failed"), _record(sample=1, budget_violations=1), _record(sample=2)]
    )
    report = selection.report()
    assert "przebiegi wejściowe: 3" in report
    assert "status 1" in report and "budget 1" in report
    assert "przykłady SFT: 1" in report
    assert "zadania z co najmniej jednym przykładem: 1" in report


# --- CLI ---------------------------------------------------------------------------------


def test_cli_zapisuje_dane_sft(tmp_path: Path) -> None:
    inp = tmp_path / "samples.jsonl"
    inp.write_text(json.dumps(_record()) + "\n", encoding="utf-8")
    out = tmp_path / "sft.jsonl"
    assert main(["--in", str(inp), "--out", str(out)]) == 0
    lines = [json.loads(line) for line in out.read_text("utf-8").splitlines()]
    assert len(lines) == 1
    assert lines[0]["tools"] == tool_specs(None)
    assert lines[0]["messages"][2]["tool_calls"][0]["function"]["arguments"] == {
        "pattern": "def bar"
    }


def test_cli_zly_json_konczy_sie_wyjatkiem(tmp_path: Path) -> None:
    inp = tmp_path / "samples.jsonl"
    inp.write_text("{nie json\n", encoding="utf-8")
    with pytest.raises(SelectError, match="zły JSON"):
        load_samples(inp)


def test_wywolanie_bez_wymaganych_argumentow_jest_odrzucane() -> None:
    """Pętla zamienia ucięty JSON na `{}` (D-035); takie wywołanie nie jest wzorem do nauki."""
    messages = json.loads(json.dumps(MESSAGES))
    messages[2]["tool_calls"][0]["function"]["arguments"] = "{}"
    selection = select([_record(messages=messages)])
    assert selection.kept == []
    assert selection.counts["tool_arguments"] == 1


def test_limit_tur_bierze_budzet_d020(monkeypatch: pytest.MonkeyPatch) -> None:
    from anna_grep.agent.loop import D020
    from anna_grep.train import select as select_module

    assert D020.max_tool_turns == select_module.MAX_TOOL_TURNS


def test_powod_line_f1_wygrywa_z_tool_arguments() -> None:
    """Kolejność z REASONS: niski F1 linii liczy się jako `line_f1`, nawet przy `{}`."""
    messages = json.loads(json.dumps(MESSAGES))
    messages[2]["tool_calls"][0]["function"]["arguments"] = "{}"
    selection = select([_record(messages=messages, line_f1=0.5)])
    assert dict(selection.counts) == {"line_f1": 1}


# --- droga do odpowiedzi: puste tury i powtórzone wywołania --------------------------------


def _call(name: str, arguments: str, call_id: str) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": arguments},
            }
        ],
    }


def _finish() -> dict[str, Any]:
    return _call("finish", FINISH_ARGS, "finish-0")


def _tool(content: str, call_id: str) -> dict[str, Any]:
    return {"role": "tool", "tool_call_id": call_id, "content": content}


def _run(*turns: dict[str, Any]) -> list[dict[str, Any]]:
    return [MESSAGES[0], MESSAGES[1], *turns]


def test_tura_bez_wywolania_narzedzia_odrzuca_caly_przebieg() -> None:
    messages = _run(
        _call("grep", '{"pattern": "bar"}', "g0"),
        _tool(GREP_RESULT, "g0"),
        {"role": "assistant", "content": "Myślę, że to jest w a.py i"},
        {"role": "user", "content": "Nie wywołano żadnego narzędzia; tura się liczy."},
        _finish(),
    )
    assert _reasons([_record(messages=messages)]) == {"empty_turn": 1}


def test_powtorzone_wywolanie_po_sukcesie_odrzuca_przebieg() -> None:
    messages = _run(
        _call("grep", '{"pattern": "bar"}', "g0"),
        _tool(GREP_RESULT, "g0"),
        _call("grep", '{"pattern": "bar"}', "g1"),
        _tool(GREP_RESULT, "g1"),
        _finish(),
    )
    assert _reasons([_record(messages=messages)]) == {"repeated_call": 1}


def test_powtorzone_wywolanie_po_bledzie_odrzuca_przebieg() -> None:
    messages = _run(
        _call("read", '{"path": "nie_ma.py"}', "r0"),
        _tool("Błąd: brak pliku nie_ma.py", "r0"),
        _call("read", '{"path": "nie_ma.py"}', "r1"),
        _tool("Błąd: brak pliku nie_ma.py", "r1"),
        _finish(),
    )
    assert _reasons([_record(messages=messages)]) == {"repeated_call": 1}


def test_kolejnosc_kluczy_argumentow_nie_ma_znaczenia() -> None:
    messages = _run(
        _call("grep", '{"pattern": "bar", "path": "src"}', "g0"),
        _tool(GREP_RESULT, "g0"),
        _call("grep", '{"path": "src", "pattern": "bar"}', "g1"),
        _tool(GREP_RESULT, "g1"),
        _finish(),
    )
    assert _reasons([_record(messages=messages)]) == {"repeated_call": 1}


def test_komunikat_petli_same_call_odrzuca_przebieg() -> None:
    # Pętla sama wykryła powtórkę; nawet gdy argumenty w historii wyglądają inaczej.
    messages = _run(
        _call("grep", '{"pattern": "bar"}', "g0"),
        _tool(GREP_RESULT, "g0"),
        _call("grep", '{"pattern": "bar", "path": "."}', "g1"),
        _tool("Same call as in turn 1; the result is unchanged (see above).", "g1"),
        _finish(),
    )
    assert _reasons([_record(messages=messages)]) == {"repeated_call": 1}


def test_to_samo_wywolanie_dwa_razy_w_jednej_turze_to_powtorzenie() -> None:
    twice = _call("grep", '{"pattern": "bar"}', "g0")
    twice["tool_calls"].append(
        {
            "id": "g1",
            "type": "function",
            "function": {"name": "grep", "arguments": '{"pattern": "bar"}'},
        }
    )
    messages = _run(twice, _tool("x", "g0"), _tool("x", "g1"), _finish())
    assert _reasons([_record(messages=messages)]) == {"repeated_call": 1}


def test_to_samo_narzedzie_z_innymi_argumentami_przechodzi() -> None:
    messages = _run(
        _call("grep", '{"pattern": "bar"}', "g0"),
        _tool(GREP_RESULT, "g0"),
        _call("grep", '{"pattern": "foo"}', "g1"),
        _tool("a.py:5:def foo():", "g1"),
        _finish(),
    )
    selection = select([_record(messages=messages)])
    assert len(selection.kept) == 1
    assert not selection.counts


def test_dobry_przebieg_przechodzi_bez_odrzucen() -> None:
    selection = select([_record()])
    assert len(selection.kept) == 1
    assert not selection.counts


def test_zly_przebieg_nie_zajmuje_miejsca_w_limicie() -> None:
    bad = _run(
        _call("grep", '{"pattern": "bar"}', "g0"),
        _tool("x", "g0"),
        _call("grep", '{"pattern": "bar"}', "g1"),
        _tool("x", "g1"),
        _finish(),
    )
    records = [
        _record(sample=0, line_f1=1.0, locations=[["a.py", 1, 1]], messages=bad),
        _record(sample=1, line_f1=0.9, locations=[["a.py", 2, 2]], messages=_messages_with("ok")),
    ]
    selection = select(records, max_per_task=1)
    assert [r["messages"][1]["content"] for r in selection.kept] == ["ok"]
    assert selection.counts == {"repeated_call": 1}


def test_raport_zawiera_nowe_powody() -> None:
    report = select([_record()]).report()
    assert "empty_turn 0" in report and "repeated_call 0" in report


def _read(content: str, start: int, end: int, path: str = "a.py") -> list[dict[str, Any]]:
    args = json.dumps({"path": path, "start_line": start, "end_line": end})
    return _run(_call("read", args, "r0"), _tool(content, "r0"), _finish())


def _numbered(start: int, end: int) -> str:
    return "\n".join(f"{n}: x" for n in range(start, end + 1))


def test_zgadniete_linie_odrzucaja_przebieg() -> None:
    record = _record(locations=[["a.py", 1, 10]], messages=_read(_numbered(1, 7), 1, 7))
    assert _reasons([record]) == {"unseen_lines": 1}


def test_osiemdziesiat_procent_widzianych_linii_wystarcza() -> None:
    record = _record(locations=[["a.py", 1, 10]], messages=_read(_numbered(1, 8), 1, 8))
    assert len(select([record]).kept) == 1


def test_linie_z_innego_pliku_sie_nie_licza() -> None:
    messages = _read(_numbered(1, 10), 1, 10, path="inny.py")
    record = _record(locations=[["a.py", 1, 10]], messages=messages)
    assert _reasons([record]) == {"unseen_lines": 1}


def test_linie_z_grep_i_read_sie_sumuja() -> None:
    messages = _run(
        _call("grep", '{"pattern": "bar"}', "g0"),
        _tool("a.py:1:bar\na.py:2:bar", "g0"),
        _call("read", '{"path": "./a.py", "start_line": 3, "end_line": 4}', "r0"),
        _tool(_numbered(3, 4), "r0"),
        _finish(),
    )
    assert len(select([_record(locations=[["a.py", 1, 4]], messages=messages)]).kept) == 1


def test_wyniki_dwoch_wywolan_w_turze_naleza_do_swoich_plikow() -> None:
    both = _call("read", '{"path": "b.py"}', "x")
    both["tool_calls"] += _call("read", '{"path": "a.py"}', "x")["tool_calls"]
    messages = _run(both, _tool("1: x", "x"), _tool(_numbered(1, 5), "x"), _finish())
    good = _record(locations=[["a.py", 1, 5]], messages=messages)
    bad = _record(locations=[["b.py", 1, 5]], messages=messages)
    assert len(select([good]).kept) == 1
    assert _reasons([bad]) == {"unseen_lines": 1}


def test_zgadujacy_przebieg_nie_zajmuje_miejsca_dobremu() -> None:
    guessed = _record(sample=0, locations=[["a.py", 100, 110]])
    good = _record(sample=1, line_f1=0.9)
    selection = select([guessed, good], max_per_task=1)
    assert len(selection.kept) == 1
    assert [(r.sample, r.reason) for r in selection.rejections] == [(0, "unseen_lines")]
