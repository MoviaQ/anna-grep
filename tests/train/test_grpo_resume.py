"""Prawdziwy `GRPOTrainer` na losowym mini-modelu: przerwanie, wznowienie i walidacja."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from anna_grep.harness.scoring import gold_task_from_record
from anna_grep.train.common import TrainingTask
from anna_grep.train.grpo import (
    ReadyTask,
    Rollouts,
    Validation,
    _parser,
    build_trainer,
    run_training,
)
from anna_grep.train.rollout import RewardWeights, Sampled
from anna_grep.train.run_state import last_checkpoint, read_rows
from anna_grep.train.sft import HF_REPO, HF_REVISION
from anna_grep.train.trl_step import make_synthetic_task

pytest.importorskip("trl")
pytest.importorskip("peft")

ANSWERS = ("src/app.py", "README.md")


def _trainer(tmp_path: Path, out: Path, max_steps: int) -> tuple[Any, Validation]:
    import torch  # pyright: ignore[reportMissingImports]
    from transformers import (  # pyright: ignore[reportMissingImports]
        AutoConfig,
        AutoModelForCausalLM,
        AutoTokenizer,
    )

    tokenizer = AutoTokenizer.from_pretrained(HF_REPO, revision=HF_REVISION)
    config = AutoConfig.from_pretrained(HF_REPO, revision=HF_REVISION)
    config.update(
        {
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 16,
        }
    )
    if getattr(config, "layer_types", None):
        config.layer_types = config.layer_types[:2]
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(config)
    record, _ = make_synthetic_task(tmp_path / "tree")
    out.mkdir(parents=True, exist_ok=True)

    def generate(_trainer: Any) -> Any:
        def replies(prompts: list[list[int]]) -> list[Sampled]:
            texts = [
                '<function name="finish"><param name="locations">[{"path": "'
                f'{ANSWERS[i % 2]}", "start_line": 3, "end_line": 6}}]'
                "</param></function><|im_end|>"
                for i in range(len(prompts))
            ]
            return [Sampled(tokenizer(t, add_special_tokens=False)["input_ids"]) for t in texts]

        return replies

    def rollouts(prefix: str, n: int, journal: str) -> Rollouts:
        ready = [
            ReadyTask(
                TrainingTask(
                    gold_task_from_record({**record, "instance_id": f"{prefix}{i}"}), "a" * 40
                ),
                f"opis {i}",
                tmp_path / "tree",
            )
            for i in range(n)
        ]
        return Rollouts(
            ready,
            tokenizer,
            out / journal,
            weights=RewardWeights(),
            grep_rank=False,
            grep_scope=False,
            generate=generate,
        )

    args = _parser().parse_args(
        f"--tasks x --tasks-sha256 x --out {out} --max-steps {max_steps} --prompts-per-step 2 "
        "--num-generations 2 --save-steps 2 --lr 0.01".split()
    )
    trainer = build_trainer(
        model, tokenizer, rollouts("t", 8, "rollouts.jsonl"), args, use_vllm=False
    )
    return trainer, Validation(rollouts("v", 2, "validation.jsonl"), samples=2)


def _weights(out: Path) -> dict[str, Any]:
    from safetensors.torch import load_file  # pyright: ignore[reportMissingImports]

    return load_file(out / "adapter" / "adapter_model.safetensors")


def test_wznowiony_trening_konczy_z_tymi_samymi_wagami(tmp_path: Path) -> None:
    import torch  # pyright: ignore[reportMissingImports]

    whole, parts = tmp_path / "whole", tmp_path / "parts"
    trainer, validation = _trainer(tmp_path, whole, 4)
    result = run_training(trainer, whole, validation, None)
    assert result["to_step"] == 4

    trainer, validation = _trainer(tmp_path, parts, 2)
    run_training(trainer, parts, validation, None)
    halfway = _weights(parts)
    trainer, validation = _trainer(tmp_path, parts, 4)
    checkpoint = last_checkpoint(parts / "checkpoints")
    assert checkpoint is not None
    assert checkpoint.name == "checkpoint-2"
    run_training(trainer, parts, validation, checkpoint)

    def tasks(out: Path) -> list[tuple[int, str]]:
        return [(r["step"], r["instance_id"]) for r in read_rows(out / "rollouts.jsonl", 99)]

    assert tasks(parts) == tasks(whole)
    assert {i for s, i in tasks(whole) if s == 3} == {"t6", "t7"}
    steps = [json.loads(x)["step"] for x in (parts / "validation.jsonl").read_text().splitlines()]
    assert steps == [0] * 4 + [2] * 4 + [4] * 4
    full, resumed = _weights(whole), _weights(parts)
    assert all(torch.allclose(full[k], resumed[k], atol=1e-5) for k in full)
    assert any(not torch.allclose(full[k], halfway[k], atol=1e-5) for k in full)


def test_korekta_probkowania_jest_na_poziomie_tokenu(tmp_path: Path) -> None:
    trainer, _ = _trainer(tmp_path, tmp_path / "out", 2)
    assert trainer.args.vllm_importance_sampling_correction
    assert trainer.args.vllm_importance_sampling_mode == "token_truncate"
