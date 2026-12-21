"""Porównanie parami: model bazowy kontra adaptery (dev-tune 50 i 120 odłożonych). Próg: brak."""
import json, random, statistics as st
from collections import Counter
from pathlib import Path
from anna_grep.harness.score import load_predictions
from anna_grep.harness.scoring import load_gold, score_run
S = Path(__file__).resolve().parent
R = Path("<repo>/eval/results")
LORA = {"sft-v1": "43fedb2b", "sft-v2": "f98cc8b0", "sft-v3": "140a5e6e", "sft-v3-lr1e4": "0c888262", "sft-v4-finish": "312a26e7", "sft-v4-finish-lr1e4": "8d8c3d67", "sft-v5-lr1e4-ep3": "08afba9a"}
ep3 = R.parent / "cache/sft-v3-ep3/adapter.gguf"
if ep3.exists():
    import hashlib; LORA["sft-v3-ep3"] = hashlib.sha256(ep3.read_bytes()).hexdigest()[:8]
stem = "agent-minicpm5-2b-q4_k_s-dev-tune-path-none"
def f(x): return x.files.f1
def l(x): return x.lines.f1 if x.lines else None
def beh(recs):
    c = [x for r in recs for t in r.get("trace", {}).get("turns", []) for x in t["calls"]]
    n = Counter(x["name"] for x in c); s = Counter(x["status"] for x in c)
    return dict(awarie=sum(r["status"] != "ok" for r in recs), powt=s["duplicate"], blad=s["error"], malf=s["malformed"], glob=n["glob"], grep=n["grep"], read=n["read"] or n["read_file"])
def ci(d, repos):
    rnd = random.Random(0); g = {}
    for x, r in zip(d, repos): g.setdefault(r, []).append(x)
    ms = sorted(st.mean([rnd.choice(v) for v in g.values() for _ in v]) for _ in range(5000))
    return f"{st.mean(d):+.3f} [{ms[125]:+.3f}, {ms[4874]:+.3f}] lepiej {sum(x>1e-9 for x in d)} gorzej {sum(x<-1e-9 for x in d)}"
for name, gold, dirs in (("dev-tune 50", S/"wt-nb/eval/tasks/gold.jsonl", [S/"devtune/eval/results", R]), ("odłożone 120", S/"heldout/eval/tasks/gold.jsonl", [S/"heldout/eval/results"])):
    tasks = load_gold(gold, "dev-tune"); base = None
    print("##", name, len(tasks))
    for m, h in {"bazowy": None, **LORA}.items():
        p = next((d/f"{stem}{'-lora-'+h if h else ''}.predictions.jsonl" for d in dirs if (d/f"{stem}{'-lora-'+h if h else ''}.predictions.jsonl").exists()), None)
        if not p: print(m, "brak"); continue
        preds, recs = load_predictions(p); sc = {k: v[None] for k, v in score_run(preds, tasks).items()}
        ln = [l(x) for x in sc.values() if l(x) is not None]
        print(m, f"F1 plików {st.mean(map(f, sc.values())):.3f} linii {st.mean(ln):.3f} P/R plików {st.mean(x.files.precision for x in sc.values()):.3f}/{st.mean(x.files.recall for x in sc.values()):.3f}", beh(recs))
        if base is None: base = sc; continue
        ids = [t.instance_id for t in tasks]; repo = {t.instance_id: t.repo for t in tasks}
        print("   Δ pliki", ci([f(sc[i])-f(base[i]) for i in ids], [repo[i] for i in ids]))
        li = [i for i in ids if l(sc[i]) is not None]
        print("   Δ linie", ci([l(sc[i])-l(base[i]) for i in li], [repo[i] for i in li]))
