import json,re,sys,io,contextlib,statistics as st
sys.argv=["x"]
with contextlib.redirect_stdout(io.StringIO()): exec(open("../pair.py").read())
C=R.parent/"cache/sft-teachers-final.jsonl"
seen={}
for x in map(json.loads,open(C)):
    r=x["instance_id"].rsplit("-",1)[0]
    ans=[c for m in x["messages"] if m["role"]=="assistant" for c in (m.get("tool_calls") or []) if c["function"]["name"]=="finish"]
    seen.setdefault(r,set()).update(re.findall(r'"path\\?":\s*\\?"([^"\\]+)',json.dumps(ans)))
gold=S/"heldout/eval/tasks/gold.jsonl"; tasks=load_gold(gold,"dev-tune"); G={x["instance_id"]:x for x in map(json.loads,open(gold))}
def paths(i):
    f0=G[i]["files"]; return [x["path"] if isinstance(x,dict) else x for x in f0]
grp={i.instance_id:any(p in seen.get(i.instance_id.rsplit("-",1)[0],()) for p in paths(i.instance_id)) for i in tasks}
def sc(h): return {k:v[None] for k,v in score_run(load_predictions(S/f"heldout/eval/results/{stem}{'-lora-'+h if h else ''}.predictions.jsonl")[0],tasks).items()}
b=sc(None)
for n,h in LORA.items():
    try: a=sc(h)
    except FileNotFoundError: continue
    for w in (True,False):
        ids=[i for i in grp if grp[i]==w]; rp=[i.rsplit("-",1)[0] for i in ids]
        li=[i for i in ids if l(a[i]) is not None]
        print(n,"plik był w odpowiedziach treningu" if w else "pliku nie było",len(ids),"baza",round(st.mean(f(b[i]) for i in ids),3),"Δpliki",ci([f(a[i])-f(b[i]) for i in ids],rp),"Δlinie",ci([l(a[i])-l(b[i]) for i in li],[i.rsplit("-",1)[0] for i in li]))
