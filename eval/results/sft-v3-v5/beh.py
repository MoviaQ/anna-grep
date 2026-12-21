import json, statistics as st
from collections import Counter
from pathlib import Path
C=Path("<repo>/eval/cache/sft-teachers-final.jsonl")
rs=[json.loads(l) for l in C.open()]
print(rs[0].keys())
n=Counter();per=[];turns=[];dup=0;dupn=0;first=Counter()
for r in rs:
    seen=set(); at=[m for m in r["messages"] if m["role"]=="assistant"]; turns.append(len(at))
    for i,m in enumerate(at):
        cs=m.get("tool_calls") or []; per.append(len([c for c in cs if c["function"]["name"]!="finish"]))
        for c in cs:
            k=(c["function"]["name"],json.dumps(c["function"]["arguments"],sort_keys=True)); n[(min(i,5),k[0])]+=1
            dup+=k in seen; seen.add(k)
print("nauczyciel: tury",Counter(turns),"wyw/turę",Counter(per).most_common(8),"dup",dup); print(sorted(n.items()))
for tag in ("","-lora-140a5e6e"):
    p=Path("../heldout/eval/results/agent-minicpm5-2b-q4_k_s-dev-tune-path-none%s.predictions.jsonl"%tag)
    rr=[json.loads(l) for l in p.open()]; n=Counter();per=Counter();d=Counter();seenf=Counter();nl=[]
    for r in rr:
        nl.append(sum(e-s+1 for _,s,e in r.get("locations") or []))
        for t in r["trace"]["turns"]:
            per[sum(c["name"]!="finish" for c in t["calls"])]+=1
            for c in t["calls"]: n[(t["index"],c["name"])]+=1; d[(t["index"],c["name"],c["status"])]+=c["status"]!="ok"
    print(tag or "bazowy",sorted(n.items()),"wyw/turę",sorted(per.items()),"nie-ok",{k:v for k,v in sorted(d.items()) if v},"linie odp. mediana",st.median(nl))
print(json.dumps([[ (c["name"],c.get("arguments"),c["status"]) for c in t["calls"]] for r in rr[:4] for t in r["trace"]["turns"]],ensure_ascii=False)[:3500])
