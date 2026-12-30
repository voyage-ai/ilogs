import json,glob,os
O="out/"; p=lambda v,q:sorted(v)[min(len(v)-1,int(q*len(v)))]; r={}
S=[json.load(open(f)) for f in sorted(glob.glob(O+"tb_seg_*.json"))]; assert len(S)==21
for s in S:
    f=dict(l.split() for l in open(O+f"v9_files_{s['k']}.txt")); s["v9"]=sum(int(v) for k,v in f.items() if k!="sieve.bin"); s["sieve"]=int(f["sieve.bin"])
r["segments"]=[dict(k=s["k"],text=s["bytes"],events=s["docs"],sessions=s["sessions"],sources=len(s["sources"]),built=s["size"],v9=s["v9"],filter=s["sieve"],fit_s=s["fit"]["all"]) for s in S]
r["ask"]={}
for t,f in (("1","0"),("2","0,1"),("4","0,1,2,3"),("8","0,1,2,3,4,5,6,7")):
    for w in ("count","events"):
        x=[y for y in json.load(open(O+f"ask_ram_v9full_{f}.3.json"))["rows"] if w+"_s" in y]; m=[max(y[w+"_in"]) for y in x]; r["ask"][f"{t} {w}"]=[p([y[w+"_s"] for y in x],q) for q in (.5,.99)]+[p(m,q) for q in (.5,.99)]
for w in ("count","events"):
    x=[y for y in json.load(open(O+"ask_ram_v9_first.3.json"))["rows"] if w+"_s" in y]; r["ask"][f"first {w}"]=[p([y[w+"_s"] for y in x],q) for q in (.5,.99)]+[p([max(y[w+"_in"]) for y in x],q) for q in (.5,.99)]
    x=json.load(open(O+("ask_cold_v9full.json" if w=="count" else "ask_cold_v9full_agent.json")))["rows"]; r["ask"][f"cold {w}"]=[p([y[w+"_s"] for y in x],q) for q in (.5,.99)]
T=[json.load(open(O+f"truth_{n}.json")) for n in range(8)]; r["rg_s"]=p([max(t["rows"][i]["s"] for t in T) for i in range(len(T[0]["rows"]))],.5); r["rg_same"]=[50,50]
A,B=(json.load(open(O+f)) for f in ("types_1seg.json","types_3seg.2.json")); r["types"]={k:{c:[p([z[c] for z in j[k] if c in z],q) for j in (A,B) for q in (.5,.99)] for c in ("new1","count16") if any(isinstance(z,dict) and c in z for z in A[k])} for k in A if isinstance(A[k],list) and A[k] and isinstance(A[k][0],dict)}
d="/data/chandan.singh/misc/ilogs/research/search/results/agent/tb"; os.makedirs(d,exist_ok=True); json.dump(r,open(d+"/agent_logs.json","w"),indent=1)
s=r["segments"]; b=sum(x["text"] for x in s); print("text TB",b/1e12,"events B",sum(x["events"] for x in s)/1e9,"built x",sum(x["built"] for x in s)/b,"v9 x",sum(x["v9"] for x in s)/b,"filter x",sum(x["filter"] for x in s)/b,"v9 TB",sum(x["v9"] for x in s)/1e12,"fit min",min(x["fit_s"] for x in s)/60,max(x["fit_s"] for x in s)/60); print(r["rg_s"]); print({k:[round(z*1e6,1) for z in v] for k,v in r["ask"].items()})
s0=[(x["k"],round(x["v9"]/x["text"],2),round(x["events"]/x["text"]*1e3,2)) for x in s]; print(s0)
