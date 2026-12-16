"""Jeden krok GRPO na MiniCPM5-2B: dowód, że środowisko, narzędzia i nagroda działają.

Sonda `trl_check` sprawdza API TRL i szablon czatu, ale nie dotyka wag. Ten moduł robi
jedyne, czego bez nich sprawdzić nie można: ładuje model, podaje mu nasze cztery
narzędzia przez `environment_factory`, liczy nagrodę naszym `score_task` i wykonuje
jedną aktualizację GRPO na syntetycznym repozytorium.

Czego to **nie** dowodzi: jakości, tempa treningu ani tego, że model nauczy się
lokalizacji. Chodzi o twarde przeszkody po drodze — format narzędzi, szablon czatu,
pamięć, MPS, LoRA — które trzeba znać przed planowaniem SFT.

Różnica względem ewaluacji, którą trzeba pamiętać: TRL buduje schemat narzędzia
z typu i docstringa funkcji (Google style), a nie z `prompts.TOOL_SPECS`.
`transformers` 5.27 nie zna dataclass ani TypedDict w typach narzędzi, więc
schemat `finish` w treningu nie ma nazw pól ani `maxItems: 10` z D-041 —
nazwy pól są tam tylko w opisie argumentu. To realna różnica promptu treningowego
i produkcyjnego; do rozstrzygnięcia przed SFT, nie po nim.

Uruchomienie (pobiera 5 GB wag, liczy kilka minut na M2 Pro):

    uv run --group train python -m anna_grep.train.trl_step --device mps
"""

# pyright: reportMissingImports=false
# Zależności grupy `train` (torch, trl, transformers, peft, datasets) nie są instalowane
# w CI (kilka GB); lokalnie `uv sync --group train && uv run pyright` sprawdza je w pełni.

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from anna_grep.agent.loop import D020
from anna_grep.agent.prompts import SYSTEM_PROMPT, user_prompt
from anna_grep.answer import truncate, validate_answer
from anna_grep.harness.scoring import MAX_FILES, GoldTask, gold_task_from_record, score_task
from anna_grep.tools import Limits, RepoTools, ToolError

STEP_LIMITS = Limits(
    max_read_lines=200,
    max_grep_matches=50,
    max_glob_results=100,
    max_line_chars=300,
    grep_timeout_s=10.0,
)

# Opis odpowiedzi dla parsera TRL/transformers. Potrzebny, bo TRL 1.20 zna szablony
# Qwena, Llama, Gemmy i innych, a MiniCPM5 nie: `add_response_schema` rzuca
# „Unrecognized chat template”. Format wzięty z szablonu w repozytorium modelu:
# `<|im_start|>assistant` + `<function name="grep">` + `<param name="pattern">…` + `</param>`
# + `</function>` + `<|im_end|>`.
# To ta sama rodzina co Qwen3.5 (`<function=…>`), więc opis jest jego odpowiednikiem.
MINICPM5_RESPONSE_TEMPLATE: dict[str, Any] = {
    "defaults": {"role": "assistant"},
    "start_anchor": "<|im_start|>assistant\n",
    "fields": {
        "reasoning_content": {
            "open": "<think>",
            "close_pattern": r"</think>\s*",
            "content": "text",
        },
        "tool_calls": {
            "open_pattern": r'<function name="(?P<name>[^"]*)">',
            "close_pattern": r"</function>\s*",
            "repeats": True,
            "content": "xml-inline",
            "content_args": {
                "tag_pattern": r'<param name="(?P<key>[^"]*)">(?P<value>.*?)</param>',
                "value_parser": {"name": "json", "args": {"allow_non_json": True}},
            },
            "transform": {
                "type": "function",
                "function": {"name": "{name}", "arguments": "{content}"},
            },
        },
        "content": {"close_pattern": r"<\|im_end\|>\s*", "content": "text"},
    },
}


class MiniRepoEnv:
    """Środowisko TRL na `RepoTools` (D-016); jedna instancja na przebieg.

    TRL bierze każdą publiczną metodę (poza `reset` i `get_reward`) jako narzędzie
    i buduje jej schemat z typów oraz docstringa. `reset` dostaje kolumny wiersza
    zbioru, więc repozytorium i wzorzec wchodzą z danych, nie z konstruktora.
    """

    def __init__(self) -> None:
        self._tools: RepoTools | None = None
        self._gold: GoldTask | None = None
        self._answer: list[dict[str, Any]] | None = None
        self.calls = 0

    def reset(self, *, repo_path: str, gold: dict[str, Any], **_: Any) -> None:
        """Ustawia repozytorium i wzorzec dla przebiegu; prompt idzie z kolumny `prompt`.

        Obie kolumny są wymagane: bez repozytorium narzędzia działałyby w bieżącym
        katalogu, a bez wzorca nagroda byłaby zerem nie do odróżnienia od braku `finish`.
        """
        self._tools = RepoTools(Path(repo_path), STEP_LIMITS)
        self._gold = gold_task_from_record(gold)
        self._answer = None
        self.calls = 0

    # --- narzędzia (te same nazwy, co w pętli llama.cpp) -----------------------------

    def grep(
        self,
        pattern: str,
        path: str = ".",
        ignore_case: bool = False,
        glob: str | None = None,
    ) -> str:
        """Search file contents with a regular expression (ripgrep syntax).

        Args:
            pattern: Regular expression.
            path: File or directory, relative to the repository root; `.` is the root.
            ignore_case: Case-insensitive search.
            glob: File name filter, e.g. *.py

        Returns:
            Matching `path:line:text` rows, or an error message.
        """
        return self._guard(lambda tools: tools.grep(pattern, path, ignore_case, glob))

    def glob(self, pattern: str) -> str:
        """List files matching a glob pattern, e.g. `src/**/*.py`.

        Args:
            pattern: Glob pattern, relative to the repository root.

        Returns:
            One path per line, or an error message.
        """
        return self._guard(lambda tools: tools.glob(pattern))

    def read(self, path: str, start_line: int = 1, end_line: int | None = None) -> str:
        """Read lines of a file, prefixed with line numbers.

        Args:
            path: File, relative to the repository root.
            start_line: First line to read (1-based).
            end_line: Last line to read (inclusive); omit for the end of the file.

        Returns:
            Lines with their numbers, or an error message.
        """
        return self._guard(lambda tools: tools.read(path, start_line, end_line))

    def finish(self, locations: list[dict[str, Any]]) -> str:
        """Submit the final answer and end the search.

        Args:
            locations: Answer, most important first: objects with `path` (string, relative
                to the repository root), `start_line` and `end_line` (integers, 1-based,
                inclusive). At most 10 objects. Prefer precise ranges over whole files and
                do not report tests or documentation.

        Returns:
            Confirmation that the answer was recorded.
        """
        # Nazwy pól nie zmieszczą się w schemacie z typu: `transformers` 5.27 nie zna
        # dataclass ani TypedDict w typach narzędzi (sprawdzone: `get_json_schema` rzuca
        # TypeHintParsingException). Dlatego są w opisie argumentu powyżej. To różnica
        # względem ewaluacji, gdzie trzyma je `prompts.TOOL_SPECS` razem z `maxItems`.
        self._answer = [dict(loc) for loc in locations]
        return f"Answer recorded: {len(locations)} location(s)."

    def _guard(self, call: Any) -> str:
        if self._tools is None:
            return "Błąd: środowisko nie zostało zainicjowane."
        self.calls += 1
        try:
            result = call(self._tools)
        except ToolError as exc:
            return f"Błąd: {exc}"
        return result.text

    # --- nagroda --------------------------------------------------------------------

    def get_reward(self) -> float:
        """F1 plików z `score_task` (D-006); brak `finish` to 0,0, brak `reset` to błąd.

        Odpowiedź jest ucinana jak w ewaluacji (D-029, `truncate`): limit liczy pliki,
        nie pozycje, więc nagroda i metryka są tą samą liczbą.
        """
        if self._tools is None or self._gold is None:
            raise RuntimeError("get_reward przed reset: środowisko nie ma repozytorium ani wzorca")
        if self._answer is None:
            return 0.0
        validated = validate_answer(self._answer, self._tools)
        kept = truncate(validated.locations, max_files=MAX_FILES, max_lines=None).locations
        return score_task(kept, self._gold).files.f1


# --- syntetyczne zadanie ----------------------------------------------------------------


def make_synthetic_task(root: Path) -> tuple[dict[str, Any], str]:
    """Tworzy mini-repozytorium i rekord gold zgodny z `gold.jsonl` (D-021).

    Wzorzec to funkcja `main` w `src/app.py`; `README.md` istnieje, żeby `grep` miał
    co pokazać poza trafieniem i żeby nagroda za złą ścieżkę była karą, nie przypadkiem.
    """
    (root / "src").mkdir(parents=True, exist_ok=True)
    (root / "src" / "app.py").write_text(
        '"""Example module."""\n\ndef main():\n    run()\n\n\ndef run():\n    print(\'hi\')\n',
        encoding="utf-8",
    )
    (root / "README.md").write_text("# Example\n\nRun `main` to start.\n", encoding="utf-8")
    record: dict[str, Any] = {
        "instance_id": "synthetic__step-1",
        "repo": "synthetic/repo",
        "split": "dev-tune",
        "eligible": True,
        "files": [
            {
                "path": "src/app.py",
                "status": "modified",
                "line_scored": True,
                "n_lines": 8,
                "changed_lines": [3],
                "insertions": [],
                "unit_kinds": {"function": 1},
                "regions": [{"start": 3, "end": 6, "kind": "function", "name": "main"}],
            }
        ],
    }
    statement = (
        "Calling main() prints nothing because run() is never reached; "
        "the example script should start from main."
    )
    return record, statement


def build_dataset(repo_path: Path, record: dict[str, Any], statement: str) -> Any:
    """Jednowierszowy zbiór TRL: prompt jak w ewaluacji (system + budżet + wpisy + zgłoszenie)."""
    from datasets import Dataset

    tools = RepoTools(repo_path, STEP_LIMITS)
    prompt = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt(statement, D020, tools.top_level())},
    ]
    return Dataset.from_dict(
        {
            "prompt": [prompt],
            "instance_id": [record["instance_id"]],
            "repo_path": [str(repo_path)],
            "gold": [record],
        }
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--repo", default="openbmb/MiniCPM5-2B", help="model na Hub")
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--out", type=Path, default=Path("eval/work/trl-step"))
    parser.add_argument("--num-generations", type=int, default=2)
    parser.add_argument("--max-completion-length", type=int, default=96)
    args = parser.parse_args(argv)

    import torch
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from anna_grep.train.trl_check import load_trl

    _, _, (GRPOTrainer, GRPOConfig) = load_trl()

    work = args.out.resolve()
    work.mkdir(parents=True, exist_ok=True)
    repo_path = work / "synthetic"
    record, statement = make_synthetic_task(repo_path)
    dataset = build_dataset(repo_path, record, statement)

    device = args.device
    dtype = torch.float16 if device == "mps" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.repo)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # Ustawiamy przed `GRPOTrainer`: gdy `response_template` jest już na tokenizerze,
    # TRL nie woła `add_response_schema`, które MiniCPM5 odrzuca.
    tokenizer.response_template = MINICPM5_RESPONSE_TEMPLATE
    model = AutoModelForCausalLM.from_pretrained(args.repo, dtype=dtype)

    config = GRPOConfig(
        output_dir=str(work),
        max_steps=1,
        per_device_train_batch_size=args.num_generations,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        max_tool_calling_iterations=D020.max_tool_turns,
        temperature=0.8,
        learning_rate=1e-5,
        logging_steps=1,
        save_strategy="no",
        report_to=[],
        use_cpu=device == "cpu",
        bf16=False,
        fp16=False,
        log_completions=True,
        num_completions_to_print=2,
    )
    trainer = GRPOTrainer(
        model=model,
        args=config,
        train_dataset=dataset,
        processing_class=tokenizer,
        environment_factory=MiniRepoEnv,
        peft_config=LoraConfig(
            r=8,
            lora_alpha=16,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            task_type="CAUSAL_LM",
        ),
    )
    trainer.train()
    for entry in trainer.state.log_history:
        print(entry)
    return 0


if __name__ == "__main__":
    sys.exit(main())
