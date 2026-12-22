"""Bramki sondy TRL: logika czysta, plus ścieżki CLI i błędów na atrapach bibliotek."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from anna_grep.train import trl_check
from anna_grep.train.trl_check import (
    Gate,
    evaluate_architecture,
    evaluate_chat_template,
    evaluate_template_schema,
    evaluate_trl_api,
    load_trl,
    main,
    probe_architecture,
    probe_history,
    probe_template,
    probe_trl,
    probe_weight_size,
)


def test_trl_api_ok_gdy_wszystkie_pola_sa() -> None:
    gate = evaluate_trl_api(
        "0.29.0",
        ("model", "reward_funcs", "environment_factory"),
        ("num_generations", "max_completion_length", "max_tool_calling_iterations"),
    )
    assert gate.ok
    assert "environment_factory" in gate.detail


def test_trl_api_wymienia_brakujace_pola() -> None:
    gate = evaluate_trl_api("0.25.0", ("model",), ("num_generations",))
    assert not gate.ok
    assert "environment_factory" in gate.detail
    assert "GRPOConfig.max_tool_calling_iterations" in gate.detail
    assert "GRPOConfig.max_completion_length" in gate.detail


def test_template_bez_szablonu_to_porazka() -> None:
    gate = evaluate_chat_template(
        template=None, rendered_with_tools="", rendered_plain="", tool_names=("grep",)
    )
    assert not gate.ok
    assert "szablon" in gate.detail


def test_template_ignorujacy_narzedzia_to_porazka() -> None:
    gate = evaluate_chat_template(
        template="...",
        rendered_with_tools="to samo",
        rendered_plain="to samo",
        tool_names=("grep", "finish"),
    )
    assert not gate.ok
    assert "ignoruje" in gate.detail


def test_template_bez_jednego_narzedzia_to_porazka() -> None:
    gate = evaluate_chat_template(
        template="...",
        rendered_with_tools="grep finish glob",
        rendered_plain="bez narzędzi",
        tool_names=("grep", "glob", "read", "finish"),
    )
    assert not gate.ok
    assert "read" in gate.detail


def test_template_z_wszystkimi_narzedziami_to_sukces() -> None:
    gate = evaluate_chat_template(
        template="...",
        rendered_with_tools="grep glob read finish",
        rendered_plain="bez narzędzi",
        tool_names=("grep", "glob", "read", "finish"),
    )
    assert gate.ok


def test_schema_argumentow_w_promptcie() -> None:
    assert evaluate_template_schema(
        rendered_with_tools="system\nstart_line: integer", rendered_plain="system"
    ).ok
    gate = evaluate_template_schema(
        rendered_with_tools="grep glob read finish", rendered_plain="bez narzędzi"
    )
    assert not gate.ok
    assert "start_line" in gate.detail


def test_arch_znana_konfiguracja_i_klasa() -> None:
    gate = evaluate_architecture(
        model_type="minicpm5",
        architectures=("MiniCPM5ForCausalLM",),
        config_known=True,
        model_known=True,
    )
    assert gate.ok


def test_arch_nieznana_klasa_wskazuje_na_trust_remote_code() -> None:
    gate = evaluate_architecture(
        model_type="minicpm5",
        architectures=("MiniCPM5ForCausalLM",),
        config_known=True,
        model_known=False,
    )
    assert not gate.ok
    assert "trust_remote_code" in gate.detail


def test_arch_bez_architektur_w_configu() -> None:
    gate = evaluate_architecture(
        model_type="minicpm5", architectures=(), config_known=True, model_known=False
    )
    assert not gate.ok
    assert "brak w configu" in gate.detail


def test_gate_jest_niemutowalny() -> None:
    gate = Gate("x", True, "y")
    assert gate == Gate("x", True, "y")


def test_schemat_nie_liczy_nazw_pol_z_promptu_systemowego() -> None:
    """`start_line` jest w SYSTEM_PROMPT; liczą się tylko wystąpienia dodane przez narzędzia."""
    plain = "system: zakresy start_line..end_line"
    gate = evaluate_template_schema(
        rendered_with_tools=plain + "\n<tools>grep glob read finish</tools>", rendered_plain=plain
    )
    assert not gate.ok


# --- ścieżki zależne od bibliotek zewnętrznych i CLI (atrapy) ----------------------------


def test_arch_nieznana_konfiguracja() -> None:
    gate = evaluate_architecture(
        model_type="unknown_type",
        architectures=("UnknownForCausalLM",),
        config_known=False,
        model_known=False,
    )
    assert not gate.ok
    assert "konfiguracja `unknown_type`" in gate.detail
    assert "klasa `UnknownForCausalLM`" in gate.detail


def _fake_trl_modules(
    monkeypatch: pytest.MonkeyPatch,
    *,
    trainer: Any = None,
    config: Any = None,
    version: str = "0.29.0",
) -> tuple[types.ModuleType, types.ModuleType]:
    transformers_mod = types.ModuleType("transformers")
    trl_mod = types.ModuleType("trl")
    trl_mod.__version__ = version  # type: ignore[attr-defined]
    if trainer is not None:
        trl_mod.GRPOTrainer = trainer  # type: ignore[attr-defined]
    if config is not None:
        trl_mod.GRPOConfig = config  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", transformers_mod)
    monkeypatch.setitem(sys.modules, "trl", trl_mod)
    return transformers_mod, trl_mod


def test_load_trl_brak_zaleznosci(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "trl", None)
    with pytest.raises(SystemExit, match="brak zależności treningu"):
        load_trl()


def test_load_trl_brak_klas(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_trl_modules(monkeypatch, trainer=None, config=None, version="0.1.0")
    with pytest.raises(SystemExit, match=r"TRL 0\.1\.0 nie ma GRPOTrainer albo GRPOConfig"):
        load_trl()


def test_probe_trl_sprawdza_sygnatury(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeTrainer:
        def __init__(self, model: Any, environment_factory: Any = None) -> None:
            pass

    class FakeConfig:
        def __init__(
            self,
            max_tool_calling_iterations: int = 1,
            num_generations: int = 2,
            max_completion_length: int = 64,
        ) -> None:
            pass

    _fake_trl_modules(monkeypatch, trainer=FakeTrainer, config=FakeConfig)
    gate, details = probe_trl()
    assert gate.ok
    assert "environment_factory" in details["trainer_params"]
    assert "num_generations" in details["config_params"]


def _install_fake_tokenizer(
    monkeypatch: pytest.MonkeyPatch, apply_fn: Any, chat_template: str | None = "tpl"
) -> None:
    class FakeTokenizer:
        def __init__(self) -> None:
            self.chat_template = chat_template

        def apply_chat_template(self, messages: Any, **kwargs: Any) -> str:
            return apply_fn(messages, **kwargs)

    class FakeAutoTokenizer:
        @classmethod
        def from_pretrained(cls, repo: str, trust_remote_code: bool = False) -> FakeTokenizer:
            return FakeTokenizer()

    transformers_mod = types.ModuleType("transformers")
    transformers_mod.AutoTokenizer = FakeAutoTokenizer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", transformers_mod)


def test_probe_template_ok(monkeypatch: pytest.MonkeyPatch) -> None:
    def apply_fn(messages: Any, tools: Any = None, **kwargs: Any) -> str:
        if tools:
            return "sys grep glob read finish start_line start_line"
        return "sys start_line"

    _install_fake_tokenizer(monkeypatch, apply_fn)
    gates, details = probe_template("org/model", trust_remote_code=False)
    assert all(g.ok for g in gates)
    assert "grep" in details["prompt_with_tools"]


def test_probe_history_pokrywa_sukces_i_bledy(monkeypatch: pytest.MonkeyPatch) -> None:
    jinja_mod = types.ModuleType("jinja2")
    jinja_mod.TemplateError = type("TemplateError", (Exception,), {})  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "jinja2", jinja_mod)

    def ok_apply(messages: Any, **kwargs: Any) -> str:
        return "assistant grep def main"

    _install_fake_tokenizer(monkeypatch, ok_apply)
    gates = probe_history("org/model", trust_remote_code=False)
    assert [g.ok for g in gates] == [True, True]
    assert [g.info for g in gates] == [False, True]

    def missing_result(messages: Any, **kwargs: Any) -> str:
        return "assistant grep"

    _install_fake_tokenizer(monkeypatch, missing_result)
    assert all("wyniku" in g.detail for g in probe_history("org/model", False))

    def missing_name(messages: Any, **kwargs: Any) -> str:
        return "assistant def main"

    _install_fake_tokenizer(monkeypatch, missing_name)
    assert all("nazwa" in g.detail for g in probe_history("org/model", False))

    def raises(messages: Any, **kwargs: Any) -> str:
        raise ValueError("zły format")

    _install_fake_tokenizer(monkeypatch, raises)
    gates_err = probe_history("org/model", False)
    assert not any(g.ok for g in gates_err)
    assert all("ValueError: zły format" in g.detail for g in gates_err)


def test_probe_architecture_znana_i_nieznana(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakePreTrainedModel:
        pass

    class FakeModel(FakePreTrainedModel):
        pass

    class FakeConfig:
        model_type = "demo"
        architectures: tuple[str, ...] = ("FakeModel",)

    class FakeAutoConfig:
        @classmethod
        def from_pretrained(cls, repo: str, trust_remote_code: bool = False) -> FakeConfig:
            return FakeConfig()

        @classmethod
        def for_model(cls, model_type: str) -> None:
            if model_type != "demo":
                raise ValueError("unknown")

    transformers_mod = types.ModuleType("transformers")
    transformers_mod.__version__ = "5.0.0"  # type: ignore[attr-defined]
    transformers_mod.PreTrainedModel = FakePreTrainedModel  # type: ignore[attr-defined]
    transformers_mod.FakeModel = FakeModel  # type: ignore[attr-defined]
    transformers_mod.AutoConfig = FakeAutoConfig  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", transformers_mod)

    gate, details = probe_architecture("org/model", False)
    assert gate.ok
    assert details["model_type"] == "demo"

    FakeConfig.model_type = "missing"
    FakeConfig.architectures = ("NoSuchModel",)
    gate_bad, _ = probe_architecture("org/model", False)
    assert not gate_bad.ok


def test_probe_weight_size_z_wagami_i_bez(monkeypatch: pytest.MonkeyPatch) -> None:
    class Sibling:
        def __init__(self, rfilename: str, size: int | None) -> None:
            self.rfilename = rfilename
            self.size = size

    class FakeInfo:
        def __init__(self, siblings: list[Sibling]) -> None:
            self.siblings = siblings

    state: dict[str, list[Sibling]] = {"siblings": [Sibling("model.safetensors", 1234)]}

    class FakeHfApi:
        def model_info(self, repo: str, files_metadata: bool = True) -> FakeInfo:
            return FakeInfo(state["siblings"])

    hub_mod = types.ModuleType("huggingface_hub")
    hub_mod.HfApi = FakeHfApi  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub_mod)

    assert probe_weight_size("org/model") == {"files": 1, "bytes": 1234}

    state["siblings"] = [Sibling("README.md", 10)]
    assert "error" in probe_weight_size("org/model")


def test_main_zapisuje_raport_i_zwraca_kod_wyjscia(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(trl_check, "probe_trl", lambda: (Gate("trl-api", True, "ok"), {}))
    monkeypatch.setattr(
        trl_check, "probe_template", lambda r, t: ([Gate("template", True, "ok")], {})
    )
    monkeypatch.setattr(
        trl_check, "probe_history", lambda r, t: [Gate("template-history-str", False, "x", True)]
    )
    monkeypatch.setattr(
        trl_check, "probe_architecture", lambda r, t: (Gate("arch", True, "ok"), {})
    )
    monkeypatch.setattr(trl_check, "probe_weight_size", lambda r: {"files": 2, "bytes": 2_000_000})

    out = tmp_path / "sub" / "report.json"
    assert main(["--repo", "org/model", "--out", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["repo"] == "org/model"
    stdout = capsys.readouterr().out
    assert "INFO  template-history-str" in stdout
    assert "Wagi modelu: 2 plik(ów)" in stdout

    # Zablokowana bramka -> kod 1; błąd pobierania rozmiaru wag nie przerywa raportu.
    monkeypatch.setattr(trl_check, "probe_trl", lambda: (Gate("trl-api", False, "brak"), {}))

    def fail_weights(_repo: str) -> dict[str, Any]:
        raise OSError("offline")

    monkeypatch.setattr(trl_check, "probe_weight_size", fail_weights)
    assert main(["--repo", "org/model"]) == 1
    assert "OSError: offline" in capsys.readouterr().out
