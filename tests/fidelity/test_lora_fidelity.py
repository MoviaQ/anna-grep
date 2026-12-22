"""Mapowanie rozkładów w eval/fidelity/lora_fidelity.py (bez torch, gguf i serwera)."""

import importlib.util
import math
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "lora_fidelity", Path(__file__).parents[2] / "eval" / "fidelity" / "lora_fidelity.py"
)
assert _SPEC and _SPEC.loader
lf = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(lf)


class CharTokenizer:
    """`<function` i ` name="` to po jednym tokenie, reszta po znaku."""

    PIECES = ("<function", ' name="')

    def __init__(self) -> None:
        self.vocab: list[str] = []

    def _id(self, piece: str) -> int:
        if piece not in self.vocab:
            self.vocab.append(piece)
        return self.vocab.index(piece)

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids = []
        while text:
            piece = next((p for p in self.PIECES if text.startswith(p)), text[0])
            ids.append(self._id(piece))
            text = text[len(piece) :]
        return ids

    def convert_ids_to_tokens(self, token_id: int) -> str:
        return self.vocab[token_id]


def test_server_probs_are_keyed_by_id_not_by_decoded_text() -> None:
    entries = [
        {"id": 7, "token": "", "logprob": math.log(0.75)},
        {"id": 9, "token": "", "logprob": math.log(0.25)},
    ]
    assert lf.server_probs(entries) == pytest.approx({7: 0.75, 9: 0.25})


def test_tool_probs_multiplies_along_a_multi_token_name() -> None:
    prefix = (1, 2)
    dists = {prefix: {10: 0.5, 20: 0.4}, (1, 2, 10): {11: 0.8}}
    out = lf.tool_probs(dists.__getitem__, prefix, {"grep": [10, 11], "read": [20]})
    assert out == pytest.approx({"grep": 0.4, "read": 0.4})


def test_tool_probs_refuses_a_missing_token() -> None:
    with pytest.raises(KeyError):
        lf.tool_probs({(1,): {10: 1.0}}.__getitem__, (1,), {"glob": [30]})


def test_suffix_ids_refuses_unstable_tokenisation() -> None:
    assert lf.suffix_ids([1, 2], [1, 2, 3], "x") == [3]
    with pytest.raises(SystemExit):
        lf.suffix_ids([1, 2], [1, 5, 3], "x")


def test_measure_reads_p_function_by_token_id() -> None:
    tok = CharTokenizer()
    prompt = "> "
    start = tok.encode(prompt)
    name = tok.encode(prompt + lf.NAME_PREFIX)
    function_id = name[len(start)]

    def dist(ids):
        probs = dict.fromkeys(range(len(tok.vocab)), 0.001)
        if list(ids) == start:
            probs[function_id] = 0.9
        return probs

    row = lf.measure(dist, tok, {"prompt": prompt, "start": start, "name": name})

    assert row["p_function"] == 0.9
    assert row["start_top"] == "<function"
    assert set(row["tools"]) == set(lf.TOOLS)


def test_server_adapter_must_be_the_one_recorded_in_meta(tmp_path: Path) -> None:
    mine, other = tmp_path / "a.gguf", tmp_path / "b.gguf"
    mine.write_bytes(b"a")
    other.write_bytes(b"b")

    lf.check_server_adapter([{"id": 0, "path": str(mine)}], mine)
    with pytest.raises(SystemExit):
        lf.check_server_adapter([{"id": 0, "path": str(other)}], mine)
    with pytest.raises(SystemExit):
        lf.check_server_adapter([], mine)
