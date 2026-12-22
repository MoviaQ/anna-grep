"""Krok 2: czy llama-server nakłada adapter LoRA tak, jak PyTorch.

Dla punktów decyzyjnych z danych SFT liczymy rozkład następnego tokenu:
  * start tury asystenta (`<function` czy tekst),
  * nazwa narzędzia (`<function name="` -> grep/glob/read/finish).
w konfiguracjach: PyTorch bf16 bez/z adapterem (wagi adaptera odczytane z adapter.gguf,
z odwróconą permutacją q/k, doliczane w fp32 bez scalania z wagami) oraz llama-server
(F16 i Q4_K_S) bez/z adapterem (skala 0/1 w żądaniu). Te same identyfikatory tokenów idą
do obu silników, a rozkłady są indeksowane identyfikatorami tokenów (nie ich tekstem).
`torch-merged-bf16` dolicza adapter wprost do wag bf16. Wyniki i wnioski: D-050.

Serwer uruchamia się osobno:
`llama-server -m <model> --lora <adapter> -c 16384 --port 8099`.
Skrypt: `uv run --group train --with gguf python eval/fidelity/lora_fidelity.py ...`.

Wynik: `--out` (JSON z wierszami) i obok `.meta.json` (argumenty, sumy plików, wersje).
"""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import math
import random
import re
import sys
import urllib.request
from collections.abc import Callable, Sequence
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any

# numpy, gguf, torch i transformers są importowane w funkcjach: testy mapowania
# tokenów działają w CI bez nich.
if TYPE_CHECKING:
    import numpy as np

TOOLS = ("grep", "glob", "read", "finish")
NAME_PREFIX = '<function name="'
START_TOP = 20  # ile tokenów rozkładu startu tury trafia do pliku wyników

# Rozkład następnego tokenu: identyfikator -> prawdopodobieństwo.
Dist = Callable[[Sequence[int]], dict[int, float]]


def permute(w: np.ndarray, n_head: int) -> np.ndarray:
    """Permutacja wierszy q/k z convert_hf_to_gguf.py (LlamaModel.permute)."""
    return (
        w.reshape(n_head, 2, w.shape[0] // n_head // 2, *w.shape[1:])
        .swapaxes(1, 2)
        .reshape(w.shape)
    )


def unpermute(w: np.ndarray, n_head: int) -> np.ndarray:
    return (
        w.reshape(n_head, w.shape[0] // n_head // 2, 2, *w.shape[1:])
        .swapaxes(1, 2)
        .reshape(w.shape)
    )


GGUF_TO_HF = {
    "attn_q": "self_attn.q_proj",
    "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj",
    "attn_output": "self_attn.o_proj",
    "ffn_gate": "mlp.gate_proj",
    "ffn_up": "mlp.up_proj",
    "ffn_down": "mlp.down_proj",
}


def load_deltas(path: Path, n_head: int, n_head_kv: int) -> dict[str, tuple[Any, Any]]:
    import numpy as np
    from gguf import GGUFReader

    r = GGUFReader(str(path))
    alpha = float(r.fields["adapter.lora.alpha"].contents())
    tensors = {t.name: np.array(t.data, dtype=np.float32) for t in r.tensors}
    deltas = {}
    for name, a in tensors.items():
        if not name.endswith(".lora_a"):
            continue
        base = name.removesuffix(".lora_a")
        b = tensors[base + ".lora_b"]  # [out, r]
        match = re.fullmatch(r"blk\.(\d+)\.(\w+)\.weight", base)
        if match is None or match[2] not in GGUF_TO_HF:
            raise SystemExit(f"nieznany tensor adaptera: {name}")
        layer, kind = match[1], match[2]
        if kind == "attn_q":
            b = unpermute(b, n_head)
        elif kind == "attn_k":
            b = unpermute(b, n_head_kv)
        deltas[f"model.layers.{layer}.{GGUF_TO_HF[kind]}"] = (a, (alpha / a.shape[0]) * b)
    if not deltas:
        raise SystemExit(f"{path}: brak tensorów LoRA")
    return deltas


def model_config() -> Any:
    from transformers import AutoConfig

    from anna_grep.train.sft import HF_REPO, HF_REVISION

    return AutoConfig.from_pretrained(HF_REPO, revision=HF_REVISION)


def decision_points(paths: list[Path], n_records: int, max_tokens: int, seed: int):
    from transformers import AutoTokenizer

    from anna_grep.train.sft import HF_REPO, HF_REVISION, chat_renderer, load_records

    tok = AutoTokenizer.from_pretrained(HF_REPO, revision=HF_REVISION)
    records = load_records(paths)
    random.Random(seed).shuffle(records)
    points = []
    for rec in records[:n_records]:
        render = chat_renderer(tok, rec["tools"])
        msgs = rec["messages"]
        for i, m in enumerate(msgs):
            if m["role"] != "assistant" or not m.get("tool_calls"):
                continue
            prompt = render(msgs[:i], True)
            ids = tok.encode(prompt, add_special_tokens=False)
            if len(ids) > max_tokens:
                break
            points.append(
                {
                    "instance_id": rec["instance_id"],
                    "turn": i,
                    "target_tool": m["tool_calls"][0]["function"]["name"],
                    "prompt": prompt,
                    "start": ids,
                    "name": tok.encode(prompt + NAME_PREFIX, add_special_tokens=False),
                }
            )
    return tok, points


def suffix_ids(prefix: list[int], full: list[int], label: str) -> list[int]:
    """Tokeny dopisane po `prefix`; odmowa, gdy dopisanie tekstu zmienia tokeny przed nim."""
    if full[: len(prefix)] != prefix or len(full) <= len(prefix):
        raise SystemExit(f"tokenizacja {label} nie przedłuża prefiksu")
    return full[len(prefix) :]


def tool_probs(dist: Dist, prefix: Sequence[int], suffixes: dict[str, list[int]]):
    """P(narzędzie) = iloczyn po kolejnych tokenach nazwy. Brak tokenu to `KeyError`."""
    cache: dict[tuple[int, ...], dict[int, float]] = {}
    out = {}
    for tool, ids in suffixes.items():
        seen = tuple(prefix)
        p = 1.0
        for token_id in ids:
            if seen not in cache:
                cache[seen] = dist(seen)
            p *= cache[seen][token_id]
            seen = (*seen, token_id)
        out[tool] = p
    return out


def measure(dist: Dist, tok: Any, point: dict[str, Any]) -> dict[str, Any]:
    """Miary jednego punktu decyzyjnego dla jednego silnika i jednej skali adaptera."""
    prompt, start_ids, name_ids = point["prompt"], point["start"], point["name"]
    function_id = suffix_ids(start_ids, name_ids, NAME_PREFIX)[0]
    if tok.convert_ids_to_tokens(function_id) != "<function":
        raise SystemExit("`<function` nie jest jednym tokenem tego tokenizera")
    suffixes = {
        tool: suffix_ids(
            name_ids, tok.encode(prompt + NAME_PREFIX + tool, add_special_tokens=False), tool
        )
        for tool in TOOLS
    }
    start = dist(start_ids)
    top = heapq.nlargest(START_TOP, start, key=start.__getitem__)
    return {
        "start_top": tok.convert_ids_to_tokens(top[0]),
        "p_function": start[function_id],
        "tools": tool_probs(dist, name_ids, suffixes),
        "start": [{"id": i, "token": tok.convert_ids_to_tokens(i), "p": start[i]} for i in top],
    }


def measure_all(dist: Dist, tok: Any, points, label: str) -> list[dict[str, Any]]:
    res = []
    for n, p in enumerate(points):
        res.append(measure(dist, tok, p))
        print(f"{label} {n + 1}/{len(points)}", file=sys.stderr, flush=True)
    return res


# --- PyTorch ------------------------------------------------------------------------------


def torch_results(points, deltas, tok, merged: bool):
    import torch
    from transformers import AutoModelForCausalLM

    from anna_grep.train.sft import HF_REPO, HF_REVISION

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(
        HF_REPO, revision=HF_REVISION, dtype=torch.bfloat16
    ).to(dev)
    model.eval()

    def dist(ids):
        with torch.no_grad():
            logits = (
                model(torch.tensor([list(ids)], device=dev), logits_to_keep=1)
                .logits[0, -1]
                .float()
                .cpu()
            )
        if dev == "mps":
            torch.mps.empty_cache()
        return dict(enumerate(torch.softmax(logits, -1).tolist()))

    out = {"base": measure_all(dist, tok, points, "pt base")}
    mods = dict(model.named_modules())
    for name, (a, b) in deltas.items():
        lin = mods[name]
        ta = torch.from_numpy(a).to(dev, torch.float32)
        tb = torch.from_numpy(b).to(dev, torch.float32)
        if (tb.shape[0], ta.shape[1]) != (lin.out_features, lin.in_features):
            raise SystemExit(f"adapter nie pasuje do modelu: {name}")
        if merged:
            with torch.no_grad():
                lin.weight += (tb @ ta).to(lin.weight.dtype)
            continue

        # Bez scalania: scalenie w bf16 gubi małe poprawki (8 bitów mantysy).
        def hook(_m, inp, outp, ta=ta, tb=tb):
            x = inp[0].float()
            return outp + ((x @ ta.T) @ tb.T).to(outp.dtype)

        lin.register_forward_hook(hook)
    out["lora"] = measure_all(dist, tok, points, "pt lora")
    return out


# --- llama-server -------------------------------------------------------------------------


def server_probs(entries: list[dict[str, Any]]) -> dict[int, float]:
    """`top_logprobs` llama-server -> id tokenu -> p (`token` to zdekodowany tekst)."""
    return {e["id"]: math.exp(e["logprob"]) for e in entries}


def request_json(url: str, body: dict[str, Any] | None = None) -> Any:
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as res:
        return json.loads(res.read())


def check_server_adapter(adapters: list[dict[str, Any]], adapter: Path) -> None:
    """Serwer ma dokładnie ten adapter, którego sumę zapisujemy w meta."""
    if [a["id"] for a in adapters] != [0]:
        raise SystemExit(f"serwer musi mieć dokładnie jeden adapter, ma: {adapters}")
    loaded = file_id(Path(adapters[0]["path"]))
    if loaded["sha256"] != file_id(adapter)["sha256"]:
        raise SystemExit(f"serwer ma inny adapter niż --adapter: {adapters[0]['path']}")


def server_results(points, url: str, tok, vocab_size: int, adapter: Path):
    check_server_adapter(request_json(url + "/lora-adapters"), adapter)
    out = {}
    for label, scale in (("base", 0.0), ("lora", 1.0)):

        def dist(ids, scale=scale):
            body = {
                "prompt": list(ids),
                "n_predict": 1,
                "temperature": 0.0,
                # Cały słownik: żaden potrzebny token nie wypada poza top-k.
                "n_probs": vocab_size,
                "post_sampling_probs": False,
                "cache_prompt": True,
                "lora": [{"id": 0, "scale": scale}],
            }
            res = request_json(url + "/completion", body)
            if res["tokens_evaluated"] != len(ids):
                raise SystemExit(
                    f"serwer ocenił {res['tokens_evaluated']} tokenów, a wysłano {len(ids)}"
                )
            return server_probs(res["completion_probabilities"][0]["top_logprobs"])

        out[label] = measure_all(dist, tok, points, f"srv {label}")
    return out


# --- pochodzenie wyników ------------------------------------------------------------------


def file_id(path: Path) -> dict[str, str]:
    with path.open("rb") as f:
        return {"file": path.name, "sha256": hashlib.file_digest(f, "sha256").hexdigest()}


def provenance(args: argparse.Namespace) -> dict[str, Any]:
    from anna_grep.harness.run_baseline import git_commit
    from anna_grep.train.sft import HF_REPO, HF_REVISION

    meta: dict[str, Any] = {
        "engine": args.engine,
        "records": args.records,
        "max_tokens": args.max_tokens,
        "seed": args.seed,
        "data": [file_id(p) for p in args.data],
        "adapter": file_id(args.adapter),
        "model": {"repo": HF_REPO, "revision": HF_REVISION},
        "anna_grep_commit": git_commit(),
        "versions": {name: version(name) for name in ("numpy", "gguf", "transformers")},
    }
    if args.engine == "server":
        props = request_json(args.url + "/props")
        meta["llama_server"] = {
            "build": props["build_info"],
            "model": file_id(Path(props["model_path"])),
        }
    else:
        meta["versions"]["torch"] = version("torch")
    return meta


def check_permute(f16_gguf: Path) -> None:
    """Czy nasza odwrotna permutacja zgadza się z bazowym GGUF (F16) vs HF."""
    import numpy as np
    from gguf import GGUFReader
    from huggingface_hub import snapshot_download
    from safetensors import safe_open

    from anna_grep.train.sft import HF_REPO, HF_REVISION

    config = model_config()
    n_head, n_head_kv = config.num_attention_heads, config.num_key_value_heads
    snap = Path(snapshot_download(HF_REPO, revision=HF_REVISION))
    st = next(snap.glob("*.safetensors"))
    r = GGUFReader(str(f16_gguf))
    g = {t.name: t for t in r.tensors if t.name.startswith("blk.0.attn_")}
    with safe_open(str(st), "pt") as f:
        for gname, hname, nh in (
            ("blk.0.attn_q.weight", "model.layers.0.self_attn.q_proj.weight", n_head),
            ("blk.0.attn_k.weight", "model.layers.0.self_attn.k_proj.weight", n_head_kv),
        ):
            hw = f.get_tensor(hname).float().numpy()
            gw = np.array(g[gname].data, dtype=np.float32)
            print(
                gname,
                "równe bez permutacji:",
                float(np.abs(gw - hw).max()),
                "po permutacji:",
                float(np.abs(gw - permute(hw, nh)).max()),
                "unpermute(gguf)==hf:",
                float(np.abs(unpermute(gw, nh) - hw).max()),
            )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--data", type=Path, nargs="+", required=True)
    ap.add_argument("--records", type=int, default=20)
    ap.add_argument("--max-tokens", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--engine",
        choices=["torch", "torch-merged-bf16", "server", "check-permute"],
        required=True,
    )
    ap.add_argument("--url", default="http://127.0.0.1:8099")
    ap.add_argument("--f16-gguf", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    if args.engine == "check-permute":
        if args.f16_gguf is None:
            ap.error("check-permute wymaga --f16-gguf")
        check_permute(args.f16_gguf)
        return 0

    meta = provenance(args)
    tok, points = decision_points(args.data, args.records, args.max_tokens, args.seed)
    print(f"{len(points)} punktów decyzyjnych", file=sys.stderr)
    if args.engine == "server":
        results = server_results(points, args.url, tok, model_config().vocab_size, args.adapter)
    else:
        config = model_config()
        deltas = load_deltas(args.adapter, config.num_attention_heads, config.num_key_value_heads)
        results = torch_results(points, deltas, tok, merged=args.engine == "torch-merged-bf16")
    rows = [
        {
            "instance_id": p["instance_id"],
            "turn": p["turn"],
            "target": p["target_tool"],
            "base": results["base"][n],
            "lora": results["lora"][n],
        }
        for n, p in enumerate(points)
    ]
    args.out.write_text(json.dumps(rows, ensure_ascii=False) + "\n", encoding="utf-8")
    args.out.with_suffix(".meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"zapisano {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
