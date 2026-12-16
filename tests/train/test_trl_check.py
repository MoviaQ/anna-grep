"""Bramki sondy TRL: logika czysta, bez ładowania modelu i bez PyTorcha w CI."""

from anna_grep.train.trl_check import (
    Gate,
    evaluate_architecture,
    evaluate_chat_template,
    evaluate_template_schema,
    evaluate_trl_api,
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
