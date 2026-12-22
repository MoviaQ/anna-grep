"""Trening SFT (LoRA) MiniCPM5-2B na przebiegach wybranych przez `select`.

Wejście: pliki z `anna_grep.train.select` (`{"instance_id", "messages", "tools"}`), także
spakowane gzipem (`.gz`). `--data-sha256` (jedna suma na plik, liczona po rozpakowaniu)
odmawia treningu na innych danych; ta sama suma trafia do meta.
Cała rozmowa to jedna sekwencja; strata liczy się tylko na odpowiedziach modelu
(tury `assistant`), nie na prompcie, zgłoszeniu ani wynikach narzędzi.

Zgodność z inferencją: tekst każdej tury to dokładnie `prompt + odpowiedź`, gdzie
`prompt` renderuje szablon czatu tak jak llama-server (`enable_thinking=False`).
Sprawdzone 2026-12-18 przez `/apply-template` serwera na danych z `select`: szablon
z rewizji `HF_REVISION` i szablon zaszyty w przypiętym GGUF dają ten sam tekst.
`segments` odmawia, gdy szablon zmienia wcześniejszą historię, bo wtedy tekst
treningowy nie byłby tym, co model widzi przy inferencji.

Tura asystenta, po której choć jedno wywołanie skończyło się błędem narzędzia (wynik zaczyna
się od `Błąd: `, zob. `agent/loop.py`), zostaje w tekście jako kontekst, ale jej etykiety to
`-100`: nie uczymy modelu wywołań, które się nie powiodły. Następne tury nadal są celem,
bo uczą wychodzenia z błędu. Tekst i tokeny rozmowy się nie zmieniają, tylko etykiety.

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
import gzip
import hashlib
import io
import json
import logging
import statistics
import sys
from collections.abc import Callable, Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

from anna_grep.agent.loop import TOOL_ERROR_PREFIX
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


def load_data(
    paths: Sequence[Path], expected: Sequence[str] | None = None
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Rekordy ze wszystkich plików i suma SHA-256 treści każdego (po rozpakowaniu `.gz`).

    Identyczny rekord liczy się raz. `expected` to sumy w kolejności `paths`; inna suma to odmowa.
    """
    if expected is not None and len(expected) != len(paths):
        raise SFTDataError(f"{len(expected)} sum SHA-256 na {len(paths)} plików danych")
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    hashes: dict[str, str] = {}
    for index, path in enumerate(paths):
        content = path.read_bytes()
        if path.suffix == ".gz":
            content = gzip.decompress(content)
        digest = hashlib.sha256(content).hexdigest()
        if expected is not None and digest != expected[index]:
            raise SFTDataError(f"{path}: suma SHA-256 {digest}, oczekiwana {expected[index]}")
        hashes[str(path)] = digest
        for number, line in enumerate(io.StringIO(content.decode("utf-8"), newline=None), 1):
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
    return records, hashes


def load_records(paths: Sequence[Path]) -> list[dict[str, Any]]:
    """Same rekordy z `load_data`."""
    return load_data(paths)[0]


def _target_split(text: str) -> tuple[str, str]:
    """Odpowiedź do `<|im_end|>` włącznie jest celem; resztę (`\\n`) dokłada szablon."""
    end = text.rfind(IM_END)
    if end < 0:
        raise SFTDataError(f"odpowiedź bez {IM_END}: {text[-80:]!r}")
    cut = end + len(IM_END)
    return text[:cut], text[cut:]


def masked_turns(messages: Sequence[Mapping[str, Any]]) -> set[int]:
    """Indeksy tur asystenta, po których któryś wynik narzędzia zaczyna się od `Błąd: `.

    Wyniki należą do tury według pozycji: to wiadomości `tool` między nią a następną turą
    asystenta. Id wywołań nie rozstrzyga, bo nie są unikalne w całej rozmowie.
    """
    masked: set[int] = set()
    turn: int | None = None
    for index, message in enumerate(messages):
        role = message.get("role")
        if role == "assistant":
            turn = index
        elif role == "tool" and turn is not None:
            content = message.get("content")
            if isinstance(content, str) and content.startswith(TOOL_ERROR_PREFIX):
                masked.add(turn)
    return masked


def segments(
    messages: list[dict[str, Any]], render: Render, masked: Collection[int] = ()
) -> list[tuple[str, bool]]:
    """Tekst rozmowy w kawałkach `(tekst, czy_cel)`; sklejone dają pełny render.

    Tury o indeksach z `masked` zostają w tekście, ale nie są celem.
    """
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
        parts += [(prompt[len(done) :], False), (target, index not in masked)]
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


def build_masked_example(
    messages: list[dict[str, Any]], render: Render, encode: Encode
) -> tuple[dict[str, list[int]], int, int]:
    """Przykład z maską tur z błędem oraz liczba zamaskowanych tur i tokenów.

    `input_ids` są takie same jak bez maski (sprawdzane), różnią się tylko etykiety.
    """
    turns = masked_turns(messages)
    plain = build_example(segments(messages, render), encode)
    example = build_example(segments(messages, render, turns), encode)
    if example["input_ids"] != plain["input_ids"]:
        raise SFTDataError("maska zmieniła tokeny rozmowy; zmieniać wolno tylko etykiety")
    n_tokens = sum(1 for a, b in zip(plain["labels"], example["labels"], strict=True) if a != b)
    return example, len(turns), n_tokens


def chat_renderer(tokenizer: Any, tools: list[dict[str, Any]]) -> Render:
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


# `notebooks/sft_colab.ipynb` importuje starą nazwę i jest przypięty do commita sprzed zmiany;
# alias sprawia, że podniesienie `COMMIT` go nie zepsuje.
_renderer = chat_renderer


def _versions() -> dict[str, str]:
    from importlib.metadata import version

    return {name: version(name) for name in ("torch", "transformers", "peft", "accelerate")}


def _write_meta(path: Path, meta: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", "utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--data", required=True, nargs="+", type=Path, help="pliki z `select`")
    parser.add_argument(
        "--data-sha256", nargs="+", help="oczekiwane sumy plików z --data, po rozpakowaniu"
    )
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

    records, data_hashes = load_data(args.data, args.data_sha256)

    from transformers import AutoTokenizer  # pyright: ignore[reportMissingImports]

    tokenizer = AutoTokenizer.from_pretrained(HF_REPO, revision=HF_REVISION)

    def encode(text: str) -> list[int]:
        return tokenizer(text, add_special_tokens=False)["input_ids"]

    built = [
        build_masked_example(r["messages"], chat_renderer(tokenizer, r["tools"]), encode)
        for r in records
    ]
    kept_built = [item for item in built if len(item[0]["input_ids"]) <= args.max_tokens]
    dropped = len(built) - len(kept_built)
    kept = [example for example, _, _ in kept_built]
    masked_turn_count = sum(turns for _, turns, _ in kept_built)
    masked_token_count = sum(tokens for _, _, tokens in kept_built)
    lengths = sorted(len(e["input_ids"]) for e, _, _ in built)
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
        "masked_turns": masked_turn_count,
        "masked_tokens": masked_token_count,
    }
    log.info("dane: %s", json.dumps(stats))
    if not kept:
        raise SFTDataError("brak przykładów po filtrze długości")
    args.out.mkdir(parents=True, exist_ok=True)
    meta: dict[str, Any] = {
        "base": {"repo": HF_REPO, "revision": HF_REVISION},
        "data": data_hashes,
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
