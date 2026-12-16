"""Bramka z D-043: czy model bazowy da się trenować w TRL.

Trzy bramki, od najtańszej (wagi modelu to dopiero ostatni krok):

1. `trl-api` — zainstalowana wersja TRL ma `environment_factory` w `GRPOTrainer`
   i pola środowiskowe w `GRPOConfig`. Bez tego przepis z raportu 2026-12-10
   (środowisko = nasze `RepoTools`, nagroda = nasze `score_task`) nie wchodzi.
2. `template` — tokenizer modelu renderuje nasze cztery narzędzia i historię
   z wywołaniem narzędzia. To jest realne ryzyko z raportu: TRL ma listę
   przetestowanych modeli, a MiniCPM5 na niej nie ma.
3. `arch` — `transformers` zna architekturę `minicpm5` i potrafi zbudować
   `AutoModelForCausalLM`. Inaczej trzeba `trust_remote_code` (wykonanie kodu
   obcego repozytorium) albo innego modelu bazowego.

Sonda nic nie naprawia po cichu: brak pola w zainstalowanej wersji to `FAIL`
z nazwą pola, a nie `getattr(..., None)`. Kod z repozytorium modelu jest
wyłączony domyślnie; włącza go jawna flaga `--trust-remote-code`.

Uruchomienie (pobiera tokenizer i konfigurację, nie wagi):

    uv run --group train python -m anna_grep.train.trl_check
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from anna_grep.agent.prompts import SYSTEM_PROMPT, TOOL_SPECS

REQUIRED_TRAINER_PARAMS = ("environment_factory",)
REQUIRED_CONFIG_PARAMS = ("max_tool_calling_iterations", "num_generations", "max_completion_length")
TOOL_NAMES = tuple(spec["function"]["name"] for spec in TOOL_SPECS)
# Nazwy pól argumentów, których model musi się dowiedzieć z promptu. Szablon, który podaje
# tylko nazwy narzędzi bez schematu, zostawia model zgadujący `path` i `start_line`.
SCHEMA_FIELD = "start_line"


@dataclass(frozen=True)
class Gate:
    name: str
    ok: bool
    detail: str
    # `info`: obserwacja, która nie blokuje treningu (np. format argumentów w historii),
    # ale musi być widoczna w raporcie, bo różnica między treningiem a inferencją to ryzyko.
    info: bool = False


def evaluate_trl_api(
    trl_version: str, trainer_params: tuple[str, ...], config_params: tuple[str, ...]
) -> Gate:
    """Czysta ocena API: brak wymaganego pola w zainstalowanej wersji to porażka, nie `None`."""
    missing = [p for p in REQUIRED_TRAINER_PARAMS if p not in trainer_params]
    missing += [f"GRPOConfig.{p}" for p in REQUIRED_CONFIG_PARAMS if p not in config_params]
    if missing:
        return Gate(
            name="trl-api",
            ok=False,
            detail=f"TRL {trl_version}: brak {', '.join(missing)}",
        )
    return Gate(
        name="trl-api",
        ok=True,
        detail=(
            f"TRL {trl_version}: {', '.join(REQUIRED_TRAINER_PARAMS)} w GRPOTrainer, "
            f"{', '.join(REQUIRED_CONFIG_PARAMS)} w GRPOConfig"
        ),
    )


def evaluate_chat_template(
    *,
    template: str | None,
    rendered_with_tools: str,
    rendered_plain: str,
    tool_names: tuple[str, ...] = TOOL_NAMES,
) -> Gate:
    """Szablon czatu musi wstawić narzędzia; inaczej model ich w ogóle nie zobaczy."""
    if not template:
        return Gate("template", False, "tokenizer nie ma szablonu czatu")
    if rendered_with_tools == rendered_plain:
        return Gate("template", False, "szablon ignoruje `tools`: prompt z narzędziami == bez")
    missing = [name for name in tool_names if name not in rendered_with_tools]
    if missing:
        return Gate("template", False, f"w prompcie brakuje narzędzi: {', '.join(missing)}")
    return Gate(
        "template",
        True,
        f"prompt z narzędziami ma {len(rendered_with_tools)} znaków "
        f"(bez narzędzi {len(rendered_plain)}), wszystkie {len(tool_names)} narzędzia w środku",
    )


def evaluate_template_schema(
    *, rendered_with_tools: str, rendered_plain: str, field: str = SCHEMA_FIELD
) -> Gate:
    """Szablon musi pokazać choć nazwy pól argumentów, inaczej model ich nie zna.

    Liczą się tylko wystąpienia dodane przez narzędzia: `SYSTEM_PROMPT` sam wymienia
    `start_line`, więc samo „jest w prompcie” przechodziłoby zawsze.
    """
    if rendered_with_tools.count(field) > rendered_plain.count(field):
        return Gate("template-schema", True, f"nazwy pól argumentów w prompcie (np. `{field}`)")
    return Gate(
        "template-schema",
        False,
        f"szablon nie zawiera nazw pól argumentów (np. `{field}`): model zna tylko nazwy narzędzi",
    )


def evaluate_architecture(
    *, model_type: str, architectures: tuple[str, ...], config_known: bool, model_known: bool
) -> Gate:
    """`transformers` musi znać i konfigurację, i klasę modelu, inaczej `from_pretrained` padnie."""
    if config_known and model_known:
        return Gate(
            "arch",
            True,
            f"model_type=`{model_type}`, klasa `{', '.join(architectures) or 'brak w configu'}`",
        )
    unknown = []
    if not config_known:
        unknown.append(f"konfiguracja `{model_type}`")
    if not model_known:
        unknown.append(f"klasa `{', '.join(architectures) or 'brak w configu'}`")
    return Gate(
        "arch",
        False,
        f"transformers nie zna: {', '.join(unknown)} — potrzebny `trust_remote_code` "
        "albo inny model bazowy",
    )


# --- część zależna od zainstalowanych bibliotek -----------------------------------------


def load_trl() -> tuple[Any, Any, Any]:
    """Importuje `transformers` i TRL; zwraca też `GRPOTrainer` i `GRPOConfig`."""
    try:
        import transformers  # pyright: ignore[reportMissingImports]
        import trl  # pyright: ignore[reportMissingImports]
    except ImportError as exc:
        raise SystemExit(
            f"brak zależności treningu ({exc.name}); uruchom `uv sync --group train`"
        ) from exc
    # Przez `getattr`, a nie `from trl import ...`: TRL 1.20 nie ma `__all__`, więc nazwy
    # są „prywatne” dla statycznej analizy. Brak którejkolwiek to jawny błąd, nie `None`.
    trainer = getattr(trl, "GRPOTrainer", None)
    config = getattr(trl, "GRPOConfig", None)
    if trainer is None or config is None:
        raise SystemExit(
            f"TRL {getattr(trl, '__version__', '?')} nie ma GRPOTrainer albo GRPOConfig"
        )
    return transformers, trl, (trainer, config)


def probe_trl() -> tuple[Gate, dict[str, Any]]:
    _, trl, (trainer, config) = load_trl()
    import inspect

    trainer_params = tuple(inspect.signature(trainer.__init__).parameters)
    config_params = tuple(inspect.signature(config.__init__).parameters)
    gate = evaluate_trl_api(getattr(trl, "__version__", "?"), trainer_params, config_params)
    return gate, {"trainer_params": list(trainer_params), "config_params": list(config_params)}


def probe_template(repo: str, trust_remote_code: bool) -> tuple[list[Gate], dict[str, Any]]:
    from transformers import AutoTokenizer  # pyright: ignore[reportMissingImports]

    tokenizer = AutoTokenizer.from_pretrained(repo, trust_remote_code=trust_remote_code)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "Budget: 1 turn.\n\n<issue>\nexample\n</issue>"},
    ]
    rendered_with_tools = tokenizer.apply_chat_template(
        messages, tools=TOOL_SPECS, add_generation_prompt=True, tokenize=False
    )
    rendered_plain = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False
    )
    gates = [
        evaluate_chat_template(
            template=tokenizer.chat_template,
            rendered_with_tools=rendered_with_tools,
            rendered_plain=rendered_plain,
        ),
        evaluate_template_schema(
            rendered_with_tools=rendered_with_tools, rendered_plain=rendered_plain
        ),
    ]
    return gates, {"prompt_with_tools": rendered_with_tools}


def probe_history(repo: str, trust_remote_code: bool) -> list[Gate]:
    """Historia z wywołaniem narzędzia: to, co model dostaje w turze 2.

    Dwa formaty argumentów, bo trening i inferencja ich nie dzielą: TRL podaje tekst
    szablonowi z biblioteki `transformers` (słownik argumentów), a nasza pętla w llama.cpp
    trzyma surowy JSON. Jeśli szablon przyjmuje tylko jeden z nich, historia treningowa
    i produkcyjna nie są tym samym promptem (ryzyko z raportu 2026-12-10, §1.1).
    """
    from jinja2 import TemplateError  # pyright: ignore[reportMissingImports]
    from transformers import AutoTokenizer  # pyright: ignore[reportMissingImports]

    tokenizer = AutoTokenizer.from_pretrained(repo, trust_remote_code=trust_remote_code)
    gates: list[Gate] = []
    for label, arguments, info in (
        ("template-history", {"pattern": "def main"}, False),
        ("template-history-str", json.dumps({"pattern": "def main"}), True),
    ):
        history = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "<issue>\nexample\n</issue>"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {"name": "grep", "arguments": arguments},
                        "id": "call_1",
                    }
                ],
            },
            {"role": "tool", "content": "src/app.py:3: def main():", "tool_call_id": "call_1"},
        ]
        try:
            rendered = tokenizer.apply_chat_template(history, tools=TOOL_SPECS, tokenize=False)
        except (TypeError, ValueError, AttributeError, TemplateError) as exc:
            gates.append(Gate(label, False, f"{type(exc).__name__}: {exc}", info=info))
            continue
        if "def main" not in rendered:
            gates.append(
                Gate(label, False, "treść wyniku narzędzia nie trafiła do promptu", info=info)
            )
        elif "grep" not in rendered:
            gates.append(
                Gate(label, False, "nazwa wywołanego narzędzia nie trafiła do promptu", info=info)
            )
        else:
            gates.append(
                Gate(
                    label,
                    True,
                    f"historia renderuje się ({len(rendered)} znaków: wynik i nazwa narzędzia)",
                    info=info,
                )
            )
    return gates


def probe_architecture(repo: str, trust_remote_code: bool) -> tuple[Gate, dict[str, Any]]:
    import transformers  # pyright: ignore[reportMissingImports]
    from transformers import PreTrainedModel  # pyright: ignore[reportMissingImports]

    config = transformers.AutoConfig.from_pretrained(repo, trust_remote_code=trust_remote_code)
    model_type = str(getattr(config, "model_type", ""))
    architectures = tuple(str(a) for a in (getattr(config, "architectures", None) or ()))
    # Publiczne sprawdzenie bez budowania 2,6 mld parametrów: konfiguracja musi być
    # rejestrowana w `AutoConfig`, a klasa z `architectures` musi istnieć w `transformers`
    # i być `PreTrainedModel`. Ostatecznym dowodem jest dopiero `from_pretrained` z wagami.
    try:
        transformers.AutoConfig.for_model(model_type)
        config_known = True
    except ValueError:
        config_known = False
    model_known = bool(architectures) and all(
        isinstance(cls := getattr(transformers, name, None), type)
        and issubclass(cls, PreTrainedModel)
        for name in architectures
    )
    gate = evaluate_architecture(
        model_type=model_type,
        architectures=architectures,
        config_known=config_known,
        model_known=model_known,
    )
    details = {
        "model_type": model_type,
        "architectures": list(architectures),
        "transformers_version": transformers.__version__,
    }
    return gate, details


def probe_weight_size(repo: str) -> dict[str, Any]:
    """Rozmiar wag z metadanych Hub, żeby policzyć budżet D-019 bez pobierania plików."""
    from huggingface_hub import HfApi  # pyright: ignore[reportMissingImports]

    info = HfApi().model_info(repo, files_metadata=True)
    siblings = info.siblings or []
    weights = [f for f in siblings if (f.rfilename or "").endswith((".safetensors", ".bin"))]
    if not weights:
        return {"error": "repo nie ma plików .safetensors/.bin na górnym poziomie"}
    total = sum(f.size or 0 for f in weights)
    return {"files": len(weights), "bytes": total}


def _print_gate(gate: Gate) -> None:
    mark = "INFO" if gate.info else ("OK  " if gate.ok else "FAIL")
    print(f"{mark}  {gate.name:19} {gate.detail}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--repo", default="openbmb/MiniCPM5-2B", help="repozytorium modelu na Hub")
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="wykonuj kod z repozytorium modelu (domyślnie wyłączone)",
    )
    parser.add_argument("--out", type=Path, help="zapisz pełny raport JSON pod tą ścieżką")
    args = parser.parse_args(argv)

    gates: list[Gate] = []
    report: dict[str, Any] = {"repo": args.repo}

    trl_gate, trl_details = probe_trl()
    gates.append(trl_gate)
    report["trl"] = trl_details

    template_gates, template_details = probe_template(args.repo, args.trust_remote_code)
    gates.extend(template_gates)
    gates.extend(probe_history(args.repo, args.trust_remote_code))
    report["template"] = template_details

    arch_gate, arch_details = probe_architecture(args.repo, args.trust_remote_code)
    gates.append(arch_gate)
    report["architecture"] = arch_details
    try:
        report["weights"] = probe_weight_size(args.repo)
    except (OSError, ValueError) as exc:  # sieć albo zmiana API Hub; to tylko informacja
        report["weights"] = {"error": f"{type(exc).__name__}: {exc}"}

    for gate in gates:
        _print_gate(gate)
    blocked = [g for g in gates if not g.ok and not g.info]
    n_gates = sum(1 for g in gates if not g.info)
    weights = report["weights"]
    total_bytes = weights.get("bytes")
    if isinstance(total_bytes, int):
        gib = total_bytes / 1_000_000_000
        print(
            f"\nWagi modelu: {weights['files']} plik(ów), {total_bytes} B "
            f"({gib:.2f} GB dziesiętnie)"
        )
    else:
        print(f"\nWagi modelu: {weights.get('error')}")
    print(f"\nBramki: {n_gates - len(blocked)}/{n_gates} OK")

    report["gates"] = [asdict(g) for g in gates]
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(f"Raport: {args.out}")

    return 1 if blocked else 0


if __name__ == "__main__":
    sys.exit(main())
