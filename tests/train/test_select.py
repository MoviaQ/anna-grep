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
    {"role": "tool", "tool_call_id": "grep-0", "content": "a.py:1:def bar():"},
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
    assert MESSAGES == original  # napis JSON zostaje w przebiegu wejściowym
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
    assert selection.kept[0]["messages"][3]["content"] == "pierwsza"


def test_duplikat_zostawia_najlepsza_probe() -> None:
    worse = _record(sample=0, tool_turns=3, messages=_messages_with("wolna"))
    better = _record(sample=1, tool_turns=1, messages=_messages_with("szybka"))
    selection = select([worse, better])
    assert len(selection.kept) == 1
    assert selection.counts == {"duplicate": 1}
    assert selection.kept[0]["messages"][3]["content"] == "szybka"


def _messages_with(marker: str) -> list[dict[str, Any]]:
    messages = json.loads(json.dumps(MESSAGES))
    messages[3]["content"] = marker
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
    kept = {r["messages"][3]["content"] for r in selection.kept}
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
    assert selection.kept[0]["messages"][3]["content"] == "szybka"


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

    assert select_module.MAX_TOOL_TURNS == D020.max_tool_turns


def test_powod_line_f1_wygrywa_z_tool_arguments() -> None:
    """Kolejność z REASONS: niski F1 linii liczy się jako `line_f1`, nawet przy `{}`."""
    messages = json.loads(json.dumps(MESSAGES))
    messages[2]["tool_calls"][0]["function"]["arguments"] = "{}"
    selection = select([_record(messages=messages, line_f1=0.5)])
    assert dict(selection.counts) == {"line_f1": 1}
