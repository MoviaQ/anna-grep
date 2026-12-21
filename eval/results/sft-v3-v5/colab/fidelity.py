# Odpowiedź zachłanna (temperatura 0) modelu bez i z adapterem na promptach ostatniej tury
# trzech przykładów treningowych. Na Macu porównujemy to z llama-server (`--lora`), żeby
# sprawdzić, że GGUF adaptera działa jak adapter w PyTorchu. Q4 vs bf16 może dać drobne
# różnice; ważne, czy zmiana bez->z adapterem idzie w tę samą stronę.
import json, sys, torch
from pathlib import Path
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from anna_grep.train.sft import HF_REPO, HF_REVISION, _renderer, load_records
data, adapter, out = [Path(a) for a in sys.argv[1:4]]
tok = AutoTokenizer.from_pretrained(HF_REPO, revision=HF_REVISION)
model = AutoModelForCausalLM.from_pretrained(HF_REPO, revision=HF_REVISION, dtype=torch.bfloat16).cuda()
model = PeftModel.from_pretrained(model, adapter)
rows = []
for r in load_records([data])[:3]:
    ms = r["messages"]
    prompt = _renderer(tok, r["tools"])(ms[:-1], True)
    ids = tok(prompt, add_special_tokens=False, return_tensors="pt").input_ids.cuda()
    row = {"instance_id": r["instance_id"], "prompt": prompt}
    for name, ctx in (("base", model.disable_adapter()), ("lora", torch.no_grad())):
        with ctx, torch.no_grad():
            gen = model.generate(ids, max_new_tokens=200, do_sample=False)
        row[name] = tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=False)
    rows.append(row)
out.write_text(json.dumps(rows, ensure_ascii=False, indent=1))
print(*(f"{r['instance_id']}\n  base: {r['base'][:150]!r}\n  lora: {r['lora'][:150]!r}" for r in rows), sep="\n")