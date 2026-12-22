"""Testy części `sft` bez modelu: podział na segmenty, maska strat, filtr długości."""

from __future__ import annotations

import gzip
import hashlib
import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from anna_grep.train import sft
from anna_grep.train.sft import (
    IM_END,
    SFTDataError,
    _target_split,
    _train,
    build_example,
    build_masked_example,
    chat_renderer,
    load_data,
    load_records,
    main,
    masked_turns,
    segments,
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


# --- maska tur z błędem narzędzia ----------------------------------------------------------


def _turn(name: str, call_id: str, *more: str) -> dict[str, Any]:
    names = (name, *more)
    calls = [
        {"id": f"{call_id}{i}", "function": {"name": n, "arguments": {}}}
        for i, n in enumerate(names)
    ]
    return {"role": "assistant", "content": "", "tool_calls": calls}


def _tool(content: str, call_id: str) -> dict[str, Any]:
    return {"role": "tool", "tool_call_id": call_id, "content": content}


def _conversation(*results: str) -> list[dict[str, Any]]:
    """Tury `read`, `grep`, ... z wynikami; każdy wynik ma to samo id, żeby id nie rozstrzygało."""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "U"},
    ]
    for index, result in enumerate(results):
        messages += [_turn(f"t{index}", "same-id"), _tool(result, "same-id")]
    messages.append(_turn("finish", "fin"))
    return messages


def _example(messages: list[dict[str, Any]]) -> dict[str, list[int]]:
    parts = segments(messages, _render, masked_turns(messages))
    return build_example(parts, lambda text: [ord(c) for c in text])


def _target_text(example: dict[str, list[int]]) -> str:
    return "".join(
        chr(i)
        for i, label in zip(example["input_ids"], example["labels"], strict=True)
        if label != -100
    )


def test_tura_z_bledem_narzedzia_jest_zamaskowana_a_nastepna_uczona() -> None:
    messages = _conversation("Błąd: brak pliku", "ok")
    assert masked_turns(messages) == {2}
    target = _target_text(_example(messages))
    assert "<call t0>" not in target
    assert "<call t1>" in target
    assert "<call finish>" in target


def test_tura_z_dwoma_wywolaniami_i_jednym_bledem_jest_zamaskowana_w_calosci() -> None:
    messages = [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "U"},
        _turn("grep", "a", "read"),
        _tool("wynik grep", "a0"),
        _tool("Błąd: brak pliku", "a1"),
        _turn("finish", "fin"),
    ]
    assert masked_turns(messages) == {2}
    target = _target_text(_example(messages))
    assert "<call grep>" not in target and "<call read>" not in target


def test_slowo_blad_w_tresci_pliku_nie_maskuje() -> None:
    messages = _conversation("a.py:3:    raise ValueError('Błąd: zły argument')", "Błąd w środku")
    assert masked_turns(messages) == set()


def test_wynik_dopasowany_po_pozycji_a_nie_po_id() -> None:
    # Wszystkie tury mają to samo id; błąd dotyczy tylko środkowej.
    messages = _conversation("ok", "Błąd: x", "ok")
    assert masked_turns(messages) == {4}


def test_maska_zmienia_tylko_etykiety_nie_input_ids() -> None:
    messages = _conversation("Błąd: brak pliku", "ok")
    plain = build_example(segments(messages, _render), lambda text: [ord(c) for c in text])
    masked = _example(messages)
    assert masked["input_ids"] == plain["input_ids"]
    assert masked["labels"] != plain["labels"]
    assert sum(1 for x in masked["labels"] if x == -100) > sum(
        1 for x in plain["labels"] if x == -100
    )


def test_liczby_zamaskowanych_tur_i_tokenow() -> None:
    messages = _conversation("Błąd: brak pliku", "ok")
    example, turns, tokens = build_masked_example(
        messages, _render, lambda text: [ord(c) for c in text]
    )
    assert turns == 1
    assert tokens == len(f"<call t0>{IM_END}")
    assert example == _example(messages)


def test_gzip_daje_te_same_rekordy_i_sume_rozpakowanej_tresci(tmp_path: Path) -> None:
    row = {"instance_id": "a-1", "messages": _messages(), "tools": []}
    plain = _write(tmp_path / "a.jsonl", [row])
    packed = tmp_path / "a.jsonl.gz"
    packed.write_bytes(gzip.compress(plain.read_bytes()))
    digest = hashlib.sha256(plain.read_bytes()).hexdigest()
    records, hashes = load_data([packed], [digest])
    assert records == load_records([plain])
    assert hashes == {str(packed): digest}


def test_inna_suma_danych_to_odmowa_przed_treningiem(tmp_path: Path) -> None:
    path = _write(tmp_path / "a.jsonl", [])
    out = tmp_path / "out"
    with pytest.raises(SFTDataError, match="SHA-256"):
        main(["--data", str(path), "--data-sha256", "0" * 64, "--out", str(out)])
    assert not out.exists()


def test_liczba_sum_musi_zgadzac_sie_z_liczba_plikow(tmp_path: Path) -> None:
    path = _write(tmp_path / "a.jsonl", [])
    with pytest.raises(SFTDataError, match="sum"):
        load_data([path, path], ["0" * 64])


# --- pozostałe ścieżki błędów, chat_renderer i CLI -----------------------------------------


def test_target_split_bez_im_end_to_blad() -> None:
    with pytest.raises(SFTDataError, match=IM_END):
        _target_split("odpowiedź bez znacznika końca")


def test_build_masked_example_odrzuca_zmiane_input_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = iter([([1, 2], [1, 2]), ([1, 3], [-100, -100])])
    monkeypatch.setattr(
        sft,
        "build_example",
        lambda _parts, _encode: (lambda pair: {"input_ids": pair[0], "labels": pair[1]})(
            next(calls)
        ),
    )
    with pytest.raises(SFTDataError, match="tokeny"):
        build_masked_example(_messages(), _render, lambda text: [ord(c) for c in text])


def test_chat_renderer_przekazuje_ustawienia_llama_server() -> None:
    captured: list[dict[str, Any]] = []

    class FakeTokenizer:
        def apply_chat_template(self, messages: Any, **kwargs: Any) -> str:
            captured.append({"messages": messages, **kwargs})
            return "rendered"

    render = chat_renderer(FakeTokenizer(), [{"type": "function"}])
    assert render(_messages(), True) == "rendered"
    assert captured[0]["enable_thinking"] is False
    assert captured[0]["tokenize"] is False
    assert captured[0]["add_generation_prompt"] is True


def _install_sft_tokenizer(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeTokenizer:
        def apply_chat_template(
            self, messages: Any, add_generation_prompt: bool = False, **_: Any
        ) -> str:
            return _render(messages, add_generation_prompt)

        def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
            return {"input_ids": [ord(c) for c in text]}

    class FakeAutoTokenizer:
        @classmethod
        def from_pretrained(cls, repo: str, revision: str = "") -> FakeTokenizer:
            return FakeTokenizer()

    transformers_mod = types.ModuleType("transformers")
    transformers_mod.AutoTokenizer = FakeAutoTokenizer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", transformers_mod)


def test_main_dry_run_zapisuje_meta_i_odrzuca_puste(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_sft_tokenizer(monkeypatch)
    monkeypatch.setattr(sft, "git_commit", lambda: "abc123")
    row = {"instance_id": "a-1", "messages": _messages(), "tools": []}
    data_path = _write(tmp_path / "data.jsonl", [row])
    out = tmp_path / "out"

    assert main(["--data", str(data_path), "--out", str(out), "--dry-run"]) == 0
    meta = json.loads((out / "sft.meta.json").read_text(encoding="utf-8"))
    assert meta["dry_run"] is True
    assert meta["stats"]["kept"] == 1
    assert meta["anna_grep_commit"] == "abc123"

    with pytest.raises(SFTDataError, match="brak przykładów"):
        main(["--data", str(data_path), "--out", str(out), "--max-tokens", "1", "--dry-run"])


def test_main_bez_dry_run_wola_train_i_versions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_sft_tokenizer(monkeypatch)
    monkeypatch.setattr(sft, "git_commit", lambda: "abc123")
    monkeypatch.setattr(sft, "_versions", lambda: {"torch": "0.0"})
    called: list[int] = []
    monkeypatch.setattr(sft, "_train", lambda _args, _tok, examples: called.append(len(examples)))

    row = {"instance_id": "a-1", "messages": _messages(), "tools": []}
    data_path = _write(tmp_path / "data.jsonl", [row])
    out = tmp_path / "out"

    assert main(["--data", str(data_path), "--out", str(out)]) == 0
    assert called == [1]
    meta = json.loads((out / "sft.meta.json").read_text(encoding="utf-8"))
    assert meta["versions"] == {"torch": "0.0"}


def test_train_bez_cuda_odmawia(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)  # type: ignore[attr-defined]
    fake_datasets = types.ModuleType("datasets")
    fake_datasets.Dataset = object  # type: ignore[attr-defined]
    fake_peft = types.ModuleType("peft")
    fake_peft.LoraConfig = object  # type: ignore[attr-defined]
    fake_peft.get_peft_model = object  # type: ignore[attr-defined]
    fake_transformers = types.ModuleType("transformers")
    for name in ("AutoModelForCausalLM", "DataCollatorForSeq2Seq", "Trainer", "TrainingArguments"):
        setattr(fake_transformers, name, object)

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets)
    monkeypatch.setitem(sys.modules, "peft", fake_peft)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    import argparse

    with pytest.raises(SystemExit, match="CUDA"):
        _train(argparse.Namespace(out=tmp_path), object(), [])
