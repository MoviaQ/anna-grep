"""Trening SFT (LoRA) MiniCPM5-2B na przebiegach wybranych przez `select`.

Wejście: pliki z `anna_grep.train.select` (`{"instance_id", "messages", "tools"}`).
Cała rozmowa to jedna sekwencja; strata liczy się tylko na odpowiedziach modelu
(tury `assistant`), nie na prompcie, zgłoszeniu ani wynikach narzędzi.

Zgodność z inferencją: tekst każdej tury to dokładnie `prompt + odpowiedź`, gdzie
`prompt` renderuje szablon czatu tak jak llama-server (`enable_thinking=False`).
Sprawdzone 2026-12-18 przez `/apply-template` serwera na danych z `select`: szablon
z rewizji `HF_REVISION` i szablon zaszyty w przypiętym GGUF dają ten sam tekst.
`segments` odmawia, gdy szablon zmienia wcześniejszą historię, bo wtedy tekst
treningowy nie byłby tym, co model widzi przy inferencji.

Za długie przykłady są odrzucane w całości (liczba w meta), nigdy ucinane od końca:
końcowe wywołanie `finish` to główne, czego model ma się nauczyć.

Wynik: adapter LoRA (PEFT) w `--out/adapter` i `--out/sft.meta.json`. Konwersja do
GGUF (`convert_lora_to_gguf.py` z llama.cpp) i pomiar są poza tym modułem.

Uruchomienie (GPU, np. Colab):

    uv run --group train python -m anna_grep.train.sft \\
        --data eval/cache/sft-a.jsonl eval/cache/sft-b.jsonl --out eval/work/sft-run
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import statistics
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from anna_grep.harness.run_baseline import git_commit

log = logging.getLogger(__name__)

HF_REPO = "openbmb/MiniCPM5-2B"
# Rewizja wag i szablonu. Szablon tej rewizji daje dla naszych danych ten sam tekst
# co szablon w przypiętym GGUF (`openbmb/MiniCPM5-2B-GGUF@8ad02b7`).
HF_REVISION = "42433e90dad95123ab87729fd7011e7110629556"
IM_END = "<|im_end|>"
IGNORE = -100
REQUIRED = ("instance_id", "messages", "tools")

Render = Callable[[list[dict[str, Any]], bool], str]
Encode = Callable[[str], list[int]]


class SFTDataError(Exception):
    """Dane SFT nie dają się zamienić na przykład zgodny z inferencją; odmawiamy."""


def load_records(paths: Sequence[Path]) -> list[dict[str, Any]]:
    """Rekordy ze wszystkich plików, w kolejności; identyczny rekord liczy się raz."""
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for path in paths:
        with path.open(encoding="utf-8") as fh:
            for number, line in enumerate(fh, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise SFTDataError(f"{path}:{number}: zły JSON: {exc.msg}") from None
                if not isinstance(record, dict):
                    raise SFTDataError(f"{path}:{number}: rekord nie jest obiektem")
                for key in REQUIRED:
                    if key not in record:
                        raise SFTDataError(f"{path}:{number}: brak pola {key!r}")
                identity = json.dumps(record, sort_keys=True)
                if identity in seen:
                    continue
                seen.add(identity)
                records.append(record)
    return records


def _target_split(text: str) -> tuple[str, str]:
    """Odpowiedź do `<|im_end|>` włącznie jest celem; resztę (`\\n`) dokłada szablon."""
    end = text.rfind(IM_END)
    if end < 0:
        raise SFTDataError(f"odpowiedź bez {IM_END}: {text[-80:]!r}")
    cut = end + len(IM_END)
    return text[:cut], text[cut:]


def segments(messages: list[dict[str, Any]], render: Render) -> list[tuple[str, bool]]:
    """Tekst rozmowy w kawałkach `(tekst, czy_cel)`; sklejone dają pełny render."""
    if not messages or messages[-1].get("role") != "assistant":
        raise SFTDataError("rozmowa musi kończyć się turą assistant (wywołaniem `finish`)")
    parts: list[tuple[str, bool]] = []
    done = ""
    for index, message in enumerate(messages):
        if message.get("role") != "assistant":
            continue
        prompt = render(messages[:index], True)
        full = render(messages[: index + 1], False)
        if not prompt.startswith(done) or not full.startswith(prompt):
            raise SFTDataError(
                f"tura {index}: szablon zmienia wcześniejszy tekst (prefiks się nie zgadza)"
            )
        target, rest = _target_split(full[len(prompt) :])
        parts += [(prompt[len(done) :], False), (target, True)]
        if rest:
            parts.append((rest, False))
        done = full
    return [(text, target) for text, target in parts if text]


def build_example(parts: Sequence[tuple[str, bool]], encode: Encode) -> dict[str, list[int]]:
    """Tokeny kawałek po kawałku; etykieta `-100` poza odpowiedziami modelu."""
    input_ids: list[int] = []
    labels: list[int] = []
    for text, target in parts:
        ids = encode(text)
        input_ids += ids
        labels += ids if target else [IGNORE] * len(ids)
    return {"input_ids": input_ids, "labels": labels}


def split_by_length(
    examples: Sequence[dict[str, list[int]]], max_tokens: int
) -> tuple[list[dict[str, list[int]]], int]:
    """Przykłady do `max_tokens` zostają; dłuższe odpadają w całości (liczba wraca)."""
    kept = [e for e in examples if len(e["input_ids"]) <= max_tokens]
    return kept, len(examples) - len(kept)


def _renderer(tokenizer: Any, tools: list[dict[str, Any]]) -> Render:
    """Szablon czatu jak w llama-server (D033: `enable_thinking=False`)."""

    def render(messages: list[dict[str, Any]], add_generation_prompt: bool) -> str:
        return tokenizer.apply_chat_template(
            messages,
            tools=tools,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=False,
        )

    return render


def _sha256(paths: Sequence[Path]) -> dict[str, str]:
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def _versions() -> dict[str, str]:
    from importlib.metadata import version

    return {name: version(name) for name in ("torch", "transformers", "peft", "accelerate")}


def _write_meta(path: Path, meta: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", "utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--data", required=True, nargs="+", type=Path, help="pliki z `select`")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--dry-run", action="store_true", help="tylko tokenizacja i statystyki, bez treningu"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    from transformers import AutoTokenizer  # pyright: ignore[reportMissingImports]

    tokenizer = AutoTokenizer.from_pretrained(HF_REPO, revision=HF_REVISION)

    records = load_records(args.data)

    def encode(text: str) -> list[int]:
        return tokenizer(text, add_special_tokens=False)["input_ids"]

    examples = [
        build_example(segments(r["messages"], _renderer(tokenizer, r["tools"])), encode)
        for r in records
    ]
    kept, dropped = split_by_length(examples, args.max_tokens)
    lengths = sorted(len(e["input_ids"]) for e in examples)
    target_tokens = sum(sum(1 for t in e["labels"] if t != IGNORE) for e in kept)
    stats = {
        "records": len(records),
        "tasks": len({r["instance_id"] for r in records}),
        "kept": len(kept),
        "dropped_too_long": dropped,
        "max_tokens": args.max_tokens,
        "length_median": statistics.median(lengths) if lengths else 0,
        "length_max": lengths[-1] if lengths else 0,
        "target_tokens": target_tokens,
    }
    log.info("dane: %s", json.dumps(stats))
    if not kept:
        raise SFTDataError("brak przykładów po filtrze długości")
    args.out.mkdir(parents=True, exist_ok=True)
    meta: dict[str, Any] = {
        "base": {"repo": HF_REPO, "revision": HF_REVISION},
        "data": _sha256(args.data),
        "stats": stats,
        "hyperparameters": {
            k: getattr(args, k)
            for k in ("epochs", "lr", "lora_r", "lora_alpha", "grad_accum", "seed", "max_tokens")
        },
        "anna_grep_commit": git_commit(),
    }
    if args.dry_run:
        _write_meta(args.out / "sft.meta.json", {**meta, "dry_run": True})
        return 0

    _train(args, tokenizer, kept)
    meta["versions"] = _versions()
    _write_meta(args.out / "sft.meta.json", meta)
    return 0


def _train(args: argparse.Namespace, tokenizer: Any, examples: list[dict[str, list[int]]]) -> None:
    import torch  # pyright: ignore[reportMissingImports]
    from datasets import Dataset  # pyright: ignore[reportMissingImports]
    from peft import LoraConfig, get_peft_model  # pyright: ignore[reportMissingImports]
    from transformers import (  # pyright: ignore[reportMissingImports]
        AutoModelForCausalLM,
        DataCollatorForSeq2Seq,
        Trainer,
        TrainingArguments,
    )

    if not torch.cuda.is_available():
        raise SystemExit("trening SFT wymaga GPU CUDA (np. Colab); --dry-run działa bez")
    bf16 = torch.cuda.is_bf16_supported()
    model = AutoModelForCausalLM.from_pretrained(
        HF_REPO, revision=HF_REVISION, dtype=torch.bfloat16 if bf16 else torch.float16
    )
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(
        model,
        LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.05,
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
            task_type="CAUSAL_LM",
        ),
    )
    model.print_trainable_parameters()
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(args.out / "checkpoints"),
            num_train_epochs=args.epochs,
            learning_rate=args.lr,
            lr_scheduler_type="cosine",
            warmup_steps=0.05,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=args.grad_accum,
            bf16=bf16,
            fp16=not bf16,
            logging_steps=5,
            save_strategy="no",
            report_to=[],
            seed=args.seed,
        ),
        train_dataset=Dataset.from_list(examples),
        data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=IGNORE),
    )
    trainer.train()
    for entry in trainer.state.log_history:
        log.info("%s", entry)
    model.save_pretrained(args.out / "adapter")


if __name__ == "__main__":
    sys.exit(main())
