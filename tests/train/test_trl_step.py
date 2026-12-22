"""Środowisko treningowe: narzędzia i nagroda bez PyTorcha (testy biegną w CI)."""

from pathlib import Path

import pytest

from anna_grep.train.trl_step import MiniRepoEnv, build_dataset, make_synthetic_task


def _env(tmp_path: Path) -> tuple[MiniRepoEnv, dict]:
    record, _statement = make_synthetic_task(tmp_path / "repo")
    env = MiniRepoEnv()
    env.reset(repo_path=str(tmp_path / "repo"), gold=record, prompt=[])
    return env, record


def test_grep_zwraca_trafienie_z_numerem_linii(tmp_path: Path) -> None:
    env, _ = _env(tmp_path)
    out = env.grep("def main")
    assert "src/app.py:3:def main():" in out


def test_read_poza_koncem_pliku_zwraca_linie_do_konca_z_informacja(tmp_path: Path) -> None:
    env, _ = _env(tmp_path)
    out = env.read("src/app.py", 1, 999)
    assert not out.startswith("Błąd:")
    assert "3: def main():" in out
    assert out.endswith("[plik ma 8 linii]")


def test_read_start_line_poza_plikiem_to_komunikat_o_bledzie(tmp_path: Path) -> None:
    env, _ = _env(tmp_path)
    out = env.read("src/app.py", 999)
    assert out.startswith("Błąd:")


def test_finish_i_nagroda_za_dokladny_region(tmp_path: Path) -> None:
    env, _ = _env(tmp_path)
    env.finish([{"path": "src/app.py", "start_line": 3, "end_line": 3}])
    assert env.get_reward() == pytest.approx(1.0)


def test_nagroda_za_zla_sciezke_to_zero(tmp_path: Path) -> None:
    env, _ = _env(tmp_path)
    env.finish([{"path": "README.md", "start_line": 1, "end_line": 1}])
    assert env.get_reward() == 0.0


def test_brak_odpowiedzi_to_zero(tmp_path: Path) -> None:
    env, _ = _env(tmp_path)
    assert env.get_reward() == 0.0


def test_reset_czysci_odpowiedz_z_poprzedniego_przebiegu(tmp_path: Path) -> None:
    env, record = _env(tmp_path)
    env.finish([{"path": "src/app.py", "start_line": 3, "end_line": 3}])
    env.reset(repo_path=str(tmp_path / "repo"), gold=record, prompt=[])
    assert env.get_reward() == 0.0


def test_prompt_zbioru_jest_promptem_z_ewaluacji(tmp_path: Path) -> None:
    pytest.importorskip("datasets")  # grupa `train`; CI jej nie instaluje
    record, statement = make_synthetic_task(tmp_path / "repo")
    dataset = build_dataset(tmp_path / "repo", record, statement)
    prompt = dataset[0]["prompt"]
    assert prompt[0]["role"] == "system"
    assert "Budget: at most 4 turns" in prompt[1]["content"]
    assert "src/app.py" in dataset[0]["gold"]["files"][0]["path"]


def test_parser_odpowiedzi_czyta_wywolanie_minicpm5() -> None:
    """Format `<function name=…><param name=…>` z szablonu modelu, nie z Qwena."""
    pytest.importorskip("transformers")
    from transformers import AutoTokenizer  # pyright: ignore[reportMissingImports]

    from anna_grep.train.trl_step import MINICPM5_RESPONSE_TEMPLATE

    tok = AutoTokenizer.from_pretrained("openbmb/MiniCPM5-2B")
    tok.response_template = MINICPM5_RESPONSE_TEMPLATE
    messages = [{"role": "user", "content": "Find the fix."}]
    prefix = tok.apply_chat_template(messages, add_generation_prompt=True, return_dict=True)[
        "input_ids"
    ]
    text = (
        '<|im_start|>assistant\n<function name="finish"><param name="locations">'
        '[{"path": "src/app.py", "start_line": 3, "end_line": 3}]'
        "</param></function><|im_end|>\n"
    )
    parsed = tok.parse_response(tok(text)["input_ids"], prefix=prefix)
    calls = parsed["tool_calls"]
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "finish"
    assert calls[0]["function"]["arguments"]["locations"][0]["path"] == "src/app.py"


def test_wszystkie_narzedzia_maja_schemat_dla_trl() -> None:
    """TRL buduje schemat z typów; `dict` musi się dać, dataclass już nie (5.27)."""
    transformers = pytest.importorskip("transformers")
    from transformers.utils.chat_template_utils import get_json_schema  # pyright: ignore[reportMissingImports]

    for name in ("grep", "glob", "read", "finish"):
        schema = get_json_schema(getattr(MiniRepoEnv, name))
        assert schema["function"]["name"] == name
        assert transformers.__version__
    finish = get_json_schema(MiniRepoEnv.finish)["function"]["parameters"]
    assert finish["required"] == ["locations"]
    # Nazwy pól żyją w opisie, bo typ wielopoziomowego obiektu ich nie uniesie.
    assert "start_line" in finish["properties"]["locations"]["description"]


def test_nagroda_przycina_odpowiedz_po_plikach_jak_ewaluacja(tmp_path: Path) -> None:
    """D-029: limit dotyczy plików, nie pozycji; kilka zakresów w jednym pliku to jeden plik."""
    env, _ = _env(tmp_path)
    readme = [{"path": "README.md", "start_line": n, "end_line": n} for n in (1, 2, 3, 1, 2)]
    env.finish([*readme, {"path": "src/app.py", "start_line": 3, "end_line": 3}])
    # README i src/app.py to 2 pliki (limit 5), więc trafienie zostaje: P=1/2, R=1, F1=2/3.
    assert env.get_reward() == pytest.approx(2 / 3)


def test_reset_bez_repozytorium_albo_wzorca_to_blad(tmp_path: Path) -> None:
    record, _ = make_synthetic_task(tmp_path / "repo")
    env = MiniRepoEnv()
    # Wiersz zbioru bez kolumny: TRL woła `reset(**wiersz)`, więc słownik jak w treningu.
    without_repo: dict = {"gold": record, "prompt": []}
    without_gold: dict = {"repo_path": str(tmp_path / "repo"), "prompt": []}
    with pytest.raises(TypeError):
        env.reset(**without_repo)
    with pytest.raises(TypeError):
        env.reset(**without_gold)


def test_nagroda_bez_resetu_to_blad_a_nie_zero() -> None:
    with pytest.raises(RuntimeError, match="reset"):
        MiniRepoEnv().get_reward()
