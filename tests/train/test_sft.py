"""Testy części `sft` bez modelu: podział na segmenty, maska strat, filtr długości."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from anna_grep.train.sft import (
    IM_END,
    SFTDataError,
    build_example,
    load_records,
    segments,
    split_by_length,
)


def _render(messages: list[dict[str, Any]], add_generation_prompt: bool) -> str:
    """Szablon w stylu MiniCPM5: `<|im_start|>rola\\ntreść<|im_end|>\\n`."""
    out = "<s>"
    for m in messages:
        body = m.get("content") or ""
        for call in m.get("tool_calls") or []:
            body += f"<call {call['function']['name']}>"
        out += f"<|im_start|>{m['role']}\n{body}{IM_END}\n"
    if add_generation_prompt:
        out += "<|im_start|>assistant\n"
    return out


def _messages() -> list[dict[str, Any]]:
    call = {"function": {"name": "grep", "arguments": {"pattern": "x"}}}
    fin = {"function": {"name": "finish", "arguments": {"locations": []}}}
    return [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "U"},
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "content": "T"},
        {"role": "assistant", "content": "", "tool_calls": [fin]},
    ]


def test_segmenty_skladaja_sie_w_pelny_tekst_a_cel_to_tylko_odpowiedzi() -> None:
    parts = segments(_messages(), _render)
    assert "".join(text for text, _ in parts) == _render(_messages(), False)
    targets = [text for text, target in parts if target]
    assert targets == [f"<call grep>{IM_END}", f"<call finish>{IM_END}"]


def test_znak_nowej_linii_po_im_end_nie_jest_celem() -> None:
    # Model kończy generację na `<|im_end|>`; `\n` dokłada szablon, nie model.
    parts = segments(_messages(), _render)
    assert all(text.endswith(IM_END) for text, target in parts if target)


def test_rozmowa_bez_odpowiedzi_na_koncu_to_blad() -> None:
    with pytest.raises(SFTDataError, match="assistant"):
        segments(_messages()[:-1], _render)


def test_szablon_ktory_zmienia_historie_to_blad() -> None:
    # Gdyby wcześniejsza tura renderowała się inaczej w dalszym kontekście,
    # tekst treningowy nie byłby tym, co widzi model przy inferencji.
    def unstable(messages: list[dict[str, Any]], add_generation_prompt: bool) -> str:
        return _render(messages, add_generation_prompt) + ("" if add_generation_prompt else "!")

    with pytest.raises(SFTDataError, match="prefiks"):
        segments(_messages(), unstable)


def test_przyklad_maskuje_wszystko_poza_odpowiedziami() -> None:
    parts = [("ab", False), ("cd", True), ("e", False), ("f", True)]
    example = build_example(parts, lambda text: [ord(c) for c in text])
    assert example["input_ids"] == [ord(c) for c in "abcdef"]
    assert example["labels"] == [-100, -100, ord("c"), ord("d"), -100, ord("f")]


def test_filtr_dlugosci_odrzuca_za_dlugie_zamiast_ucinac() -> None:
    short = {"input_ids": [1, 2], "labels": [-100, 2]}
    long = {"input_ids": [1, 2, 3], "labels": [-100, 2, 3]}
    kept, dropped = split_by_length([short, long], max_tokens=2)
    assert kept == [short]
    assert dropped == 1


def _write(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), "utf-8")
    return path


def test_wczytanie_laczy_pliki_i_odrzuca_duplikaty_przebiegow(tmp_path: Path) -> None:
    row = {"instance_id": "a-1", "messages": _messages(), "tools": []}
    other = {**row, "instance_id": "b-2"}
    a = _write(tmp_path / "a.jsonl", [row])
    b = _write(tmp_path / "b.jsonl", [other, row])
    records = load_records([a, b])
    assert [r["instance_id"] for r in records] == ["a-1", "b-2"]


def test_rekord_bez_pola_to_blad_z_miejscem(tmp_path: Path) -> None:
    path = _write(tmp_path / "a.jsonl", [{"instance_id": "a-1", "messages": _messages()}])
    with pytest.raises(SFTDataError, match=r"a\.jsonl:1: brak pola 'tools'"):
        load_records([path])


def test_zly_json_w_danych_to_blad_z_miejscem(tmp_path: Path) -> None:
    path = tmp_path / "a.jsonl"
    path.write_text('{"instance_id": "a-1",\n', "utf-8")
    with pytest.raises(SFTDataError, match=r"a\.jsonl:1: zły JSON"):
        load_records([path])


def test_rekord_nie_obiekt_to_blad_z_miejscem(tmp_path: Path) -> None:
    path = tmp_path / "a.jsonl"
    path.write_text("null\n", "utf-8")
    with pytest.raises(SFTDataError, match=r"a\.jsonl:1: rekord nie jest obiektem"):
        load_records([path])


def test_puste_linie_w_danych_sa_pomijane(tmp_path: Path) -> None:
    row = {"instance_id": "a-1", "messages": _messages(), "tools": []}
    path = tmp_path / "a.jsonl"
    path.write_text("\n" + json.dumps(row) + "\n\n", "utf-8")
    assert [r["instance_id"] for r in load_records([path])] == ["a-1"]
