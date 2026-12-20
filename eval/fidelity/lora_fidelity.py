"""Krok 2: czy llama-server nakłada adapter LoRA tak, jak PyTorch.

Dla punktów decyzyjnych z danych SFT liczymy rozkład następnego tokenu:
  * start tury asystenta (`<function` czy tekst),
  * nazwa narzędzia (`<function name="` -> grep/glob/read/finish).
w konfiguracjach: PyTorch bf16 bez/z adapterem (wagi adaptera odczytane z adapter.gguf,
z odwróconą permutacją q/k, doliczane w fp32 bez scalania z wagami) oraz llama-server
(F16 i Q4_K_S) bez/z adapterem (skala 0/1 w żądaniu). Te same identyfikatory tokenów idą
do obu silników. Serwer uruchamia się osobno: `llama-server -m <model> --lora <adapter>
-c 16384 --port 8099`. Wyniki i wnioski: D-050 w DECISIONS.md.

Wynik: JSON z prawdopodobieństwami i podsumowaniem do stdout.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import urllib.request
from pathlib import Path

import numpy as np

TOOLS = ("grep", "glob", "read", "finish")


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


def load_deltas(path: Path, n_head: int, n_head_kv: int) -> dict[str, np.ndarray]:
    from gguf import GGUFReader

    r = GGUFReader(str(path))
    alpha = float(r.fields["adapter.lora.alpha"].contents())
    tensors = {t.name: np.array(t.data, dtype=np.float32) for t in r.tensors}
    deltas = {}
    for name, a in tensors.items():
        if not name.endswith(".lora_a"):
            continue
        base = name[: -len(".lora_a")]
        b = tensors[base + ".lora_b"]  # [out, r]
        rank = a.shape[0]
        _, layer, kind, _ = base.split(".")
        if kind == "attn_q":
            b = unpermute(b, n_head)
        elif kind == "attn_k":
            b = unpermute(b, n_head_kv)
        deltas[f"model.layers.{layer}.{GGUF_TO_HF[kind]}"] = (a, (alpha / rank) * b)
    return deltas


def decision_points(paths: list[Path], n_records: int, max_tokens: int, seed: int):
    from transformers import AutoTokenizer

    from anna_grep.train.sft import HF_REPO, HF_REVISION, _renderer

    tok = AutoTokenizer.from_pretrained(HF_REPO, revision=HF_REVISION)
    records = [json.loads(line) for p in paths for line in p.open()]
    random.Random(seed).shuffle(records)
    points = []
    for rec in records[:n_records]:
        render = _renderer(tok, rec["tools"])
        msgs = rec["messages"]
        for i, m in enumerate(msgs):
            if m["role"] != "assistant" or not m.get("tool_calls"):
                continue
            prompt = render(msgs[:i], True)
            ids = tok.encode(prompt, add_special_tokens=False)
            if len(ids) > max_tokens:
                break
            target = m["tool_calls"][0]["function"]["name"]
            points.append(
                {
                    "instance_id": rec["instance_id"],
                    "turn": i,
                    "target_tool": target,
                    "start": ids,
                    "name": tok.encode(prompt + '<function name="', add_special_tokens=False),
                    "name_g": tok.encode(prompt + '<function name="g', add_special_tokens=False),
                }
            )
    return tok, points


def tool_probs(first: dict[str, float], after_g: dict[str, float], tok) -> dict[str, float]:
    """P(narzędzie) z rozkładów: po `name="` i po `name="g`. Słowniki: tekst tokenu -> p."""
    out = {}
    for tool in TOOLS:
        ids = tok.encode(f'<function name="{tool}', add_special_tokens=False)
        pre = tok.encode('<function name="', add_special_tokens=False)
        rest = tok.convert_ids_to_tokens(ids[len(pre) :])
        if len(rest) == 1:
            out[tool] = first.get(rest[0], 0.0)
        elif len(rest) == 2 and rest[0] == "g":
            out[tool] = first.get("g", 0.0) * after_g.get(rest[1], 0.0)
        else:
            raise SystemExit(f"nieobsłużona tokenizacja {tool}: {rest}")
    return out


# --- PyTorch ------------------------------------------------------------------------------


def torch_dists(points, deltas, tok, topk: int, only_lora: bool = False):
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
                model(torch.tensor([ids], device=dev), logits_to_keep=1).logits[0, -1].float().cpu()
            )
        if dev == "mps":
            torch.mps.empty_cache()
        lp = torch.log_softmax(logits, -1)
        v, i = lp.topk(topk)
        pairs = zip(v, i, strict=True)
        return {tok.convert_ids_to_tokens(int(k)): math.exp(float(x)) for x, k in pairs}

    out = {}
    labels = ("lora",) if only_lora else ("base", "lora")
    for label in labels:
        if label == "lora":
            # Bez scalania: scalenie w bf16 gubi małe poprawki (8 bitów mantysy).
            mods = dict(model.named_modules())
            for name, (a, b) in deltas.items():
                lin = mods[name]
                ta = torch.from_numpy(a).to(dev, torch.float32)
                tb = torch.from_numpy(b).to(dev, torch.float32)
                assert (tb.shape[0], ta.shape[1]) == (lin.out_features, lin.in_features), name

                def hook(_m, inp, outp, ta=ta, tb=tb):
                    x = inp[0].float()
                    return outp + ((x @ ta.T) @ tb.T).to(outp.dtype)

                lin.register_forward_hook(hook)
        res = []
        for n, p in enumerate(points):
            res.append({k: dist(p[k]) for k in ("start", "name", "name_g")})
            print(f"pt {label} {n + 1}/{len(points)}", file=sys.stderr, flush=True)
        out[label] = res
    return out


# --- llama-server -------------------------------------------------------------------------


def server_dist(url: str, ids, scale: float, topk: int):
    body = {
        "prompt": ids,
        "n_predict": 1,
        "temperature": 0.0,
        "n_probs": topk,
        "post_sampling_probs": False,
        "cache_prompt": True,
        "lora": [{"id": 0, "scale": scale}],
    }
    req = urllib.request.Request(
        url + "/completion", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    res = json.loads(urllib.request.urlopen(req, timeout=600).read())
    if res.get("tokens_evaluated") is not None and res["tokens_evaluated"] != len(ids):
        raise SystemExit(f"serwer ocenił {res['tokens_evaluated']} tokenów, a wysłano {len(ids)}")
    probs = res["completion_probabilities"][0]["top_logprobs"]
    return {e["token"]: math.exp(e["logprob"]) for e in probs}


def server_dists(points, url, topk):
    out = {}
    for label, scale in (("base", 0.0), ("lora", 1.0)):
        res = []
        for n, p in enumerate(points):
            res.append(
                {k: server_dist(url, p[k], scale, topk) for k in ("start", "name", "name_g")}
            )
            print(f"srv {label} {n + 1}/{len(points)}", file=sys.stderr, flush=True)
        out[label] = res
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--data", type=Path, nargs="+", required=True)
    ap.add_argument("--records", type=int, default=20)
    ap.add_argument("--max-tokens", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--engine", choices=["torch", "server", "check-permute"], required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8099")
    ap.add_argument("--f16-gguf", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    if args.engine == "check-permute":
        # Czy nasza odwrotna permutacja zgadza się z bazowym GGUF (F16) vs HF.
        from gguf import GGUFReader
        from huggingface_hub import snapshot_download
        from safetensors import safe_open

        from anna_grep.train.sft import HF_REPO, HF_REVISION

        snap = Path(snapshot_download(HF_REPO, revision=HF_REVISION))
        st = next(snap.glob("*.safetensors"))
        r = GGUFReader(str(args.f16_gguf))
        g = {
            t.name: t for t in r.tensors if t.name in ("blk.0.attn_q.weight", "blk.0.attn_k.weight")
        }
        with safe_open(str(st), "pt") as f:
            for gname, hname, nh in (
                ("blk.0.attn_q.weight", "model.layers.0.self_attn.q_proj.weight", 16),
                ("blk.0.attn_k.weight", "model.layers.0.self_attn.k_proj.weight", 2),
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
        return 0

    tok, points = decision_points(args.data, args.records, args.max_tokens, args.seed)
    print(f"{len(points)} punktów decyzyjnych", file=sys.stderr)
    if args.engine == "torch":
        deltas = load_deltas(args.adapter, 16, 2)
        dists = torch_dists(points, deltas, tok, args.topk)
    else:
        dists = server_dists(points, args.url, args.topk)
    rows = []
    for n, p in enumerate(points):
        row = {"instance_id": p["instance_id"], "turn": p["turn"], "target": p["target_tool"]}
        for label in ("base", "lora"):
            d = dists[label][n]
            row[label] = {
                "start_top": max(d["start"], key=d["start"].get),
                "p_function": d["start"].get("<function", 0.0),
                "tools": tool_probs(d["name"], d["name_g"], tok),
                "start": d["start"],
            }
        rows.append(row)
    args.out.write_text(json.dumps(rows, ensure_ascii=False) + "\n")
    print(f"zapisano {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
