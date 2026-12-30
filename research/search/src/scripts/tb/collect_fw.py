import json,glob,os
O="out/"; p=lambda v,q:sorted(v)[min(len(v)-1,int(q*len(v)))]; r={"ask":{}}
S=[json.load(open(O+f"fw_seg_{k}.json")) for n in (0,1,2,3,5,6) for k in range(3*n+1,3*n+4)]; assert len(S)==18
r["segments"]=[dict(k=s["k"],text=s["bytes"],events=s["docs"],v9=s["size"]-s["files"]["sieve.bin"],filter=s["files"]["sieve.bin"],fit_s=s["fit"]["all"]) for s in S]
W=lambda x,w:[p([y[w+"_s"] for y in x],q) for q in (.5,.99)]+[p([max(y[w+"_in"]) for y in x],q) for q in (.5,.99)]
for t,f in (("1","0"),("2","0,1"),("4","0,1,2,3"),("6","0,1,2,3,5,6")):
    for w in ("count","events"): r["ask"][f"{t} {w}"]=W([y for y in json.load(open(O+f"fw_ram_v9_{f}.3.json"))["rows"] if w+"_s" in y],w)
for w in ("count","events"):
    r["ask"][f"first {w}"]=W([y for y in json.load(open(O+"fw_ram_first.2.json"))["rows"] if w+"_s" in y],w); r["ask"][f"cold {w}"]=W(json.load(open(O+"fw_cold.json"))["rows"],w)
T=[json.load(open(O+f"truth_{n}.json")) for n in (0,1,2,3,5,6)]; r["rg_s"]=p([max(t["rows"][i]["s"] for t in T) for i in range(len(T[0]["rows"]))],.5); r["rg_same"]=[50,50]
json.dump(r,open("/data/chandan.singh/misc/ilogs/research/search/results/agent/tb/fineweb.json","w"),indent=1); s=r["segments"]; b=sum(x["text"] for x in s)
print("TB",b/1e12,"M docs",sum(x["events"] for x in s)/1e6,"v9 x",sum(x["v9"] for x in s)/b,"filter x",sum(x["filter"] for x in s)/b,"fit",min(x["fit_s"] for x in s)/60,max(x["fit_s"] for x in s)/60,"rg",r["rg_s"]); print({k:[round(z*1e6,1) for z in v] for k,v in r["ask"].items()})
f=S[0]["files"]; print(sorted(((round(v/S[0]["bytes"],3),k) for k,v in f.items()),reverse=True)[:14]); print(S[0]["fit"])
