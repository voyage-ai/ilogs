"""Train-only test of a rank-two pivot that implies four events. Each command stores only its location."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import time
import zlib
import numpy as np
from numba import njit
import torch
import triton
import triton.language as tl

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/"data/benchmarks")]
from pivot_train_data import OUT, material, digest
from v18_hint_bench import elapsed,load_benchmark_gate,reencode
from ilogs import versions,gb_archive
from ilogs.engine_coder import EngineCoder
from ilogs.vllm_coder import _varint,_read_varint

# Freeze these choices before examining either outcome; development chooses only a bit cutoff.
SPAN=4
THRESHOLDS=(0,4,8,12,16)
RADIUS=256
MIN_DIST=16


@njit
def find_pivots(x):
    out=np.full(len(x),-1,np.int32)
    for at in range(MIN_DIST+1,len(x)-SPAN+1):
        a_score=b_score=-1
        a_id=b_id=-1
        a_src=b_src=-1
        for d in range(MIN_DIST,min(RADIUS,at-1)+1):
            q=at-d
            if x[q-1]!=x[at-1]: continue
            order=1+int(q>=2 and x[q-2]==x[at-2])
            score=1024*order-d
            tok=x[q]
            if tok==a_id:
                if score>a_score: a_score,a_src=score,q
            elif score>a_score:
                b_score,b_id,b_src=a_score,a_id,a_src
                a_score,a_id,a_src=score,tok,q
            elif score>b_score:
                b_score,b_id,b_src=score,tok,q
        if b_src>=0 and x[at]==b_id:
            good=True
            for j in range(1,SPAN):
                if x[at+j]!=x[b_src+j]: good=False
            if good: out[at]=b_src
    return out


@triton.jit
def _resolve(MAP,G,OFF,CNT,S,NB,OK,F,P,V,R:tl.constexpr,D:tl.constexpr):
    i=tl.program_id(0)
    ok=tl.load(OK+i)!=0
    s=tl.load(S+i)
    off=tl.load(OFF+s)
    n=tl.load(NB+i)
    cnt=tl.load(CNT+s)
    j=tl.arange(0,8)
    word=tl.load(MAP+off+n+j,n+j<cnt,0)
    first=tl.where(ok,tl.min(tl.where(word>0,j,8),0),8)
    pivot=off+n+first+1-tl.max(tl.where(j==first,word,0),0)
    src=tl.full((),-1,tl.int64)
    if first<8:
        rel=pivot-off
        k1=rel-1-n
        k2=rel-2-n
        t1=tl.load(G+pivot-1,k1<0,0)+tl.load(F+i*D+k1,(k1>=0)&(k1<D),0)
        t2=tl.load(G+pivot-2,k2<0,0)+tl.load(F+i*D+k2,(k2>=0)&(k2<D),0)
        dist=16+tl.arange(0,256)
        allow=(dist<=256)&(rel-dist>=1)
        q=pivot-dist
        eq=tl.load(G+q-1,allow,-1)==t1
        eq2=(rel-dist>=2)&(tl.load(G+q-2,allow&(rel-dist>=2),-1)==t2)
        score=tl.where(allow&eq,1024+eq2.to(tl.int32)*1024-dist,-10000)
        top=tl.max(score,0)
        tokens=tl.load(G+q,allow,-1)
        a=tl.max(tl.where(score==top,tokens,-1),0)
        second=tl.max(tl.where(tokens!=a,score,-10000),0)
        where=tl.max(tl.where((score==second)&(tokens!=a),q,-1),0)
        src=tl.where(second>0,where,-1)
    tl.store(P+i,pivot)
    tl.store(V+i,src)


@triton.jit
def _branch(G,OFF,S,NB,OK,F,C,SCO,MK,LIM,USE,P,V,R:tl.constexpr,D:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    j=tl.arange(0,8)
    live=(i<R)&(tl.load(OK+i,i<R,0)!=0)
    s=tl.load(S+i,live,0)
    base=tl.load(OFF+s,live,0)+tl.load(NB+i,live,0)
    pivot=tl.load(P+i,live,0)
    ref=tl.load(V+i,live,-1)
    m=tl.load(MK+i,live,0)
    limit=tl.minimum(D-m,tl.load(LIM+i,live,0))
    lead=pivot-base
    # Preserve pre-fork prefix probability. At the current position a certified root can outrank ordinary rows.
    prev_col=tl.maximum(0,lead-1)+m
    prev=tl.load(SCO+i*D+prev_col,live&(lead>0)&(prev_col<D),0)
    ceiling=tl.where(lead>0,prev,100000000)
    delta=j[None,:]-lead[:,None]
    valid=live[:,None]&(ref[:,None]>=0)&(j[None,:]<limit[:,None])&(delta>=0)&(delta<4)
    x=tl.load(G+ref[:,None]+delta,valid,0)
    index=i[:,None]*D+j[None,:]
    tl.store(F+index,x,valid)
    tl.store(C+index+m[:,None],x,valid)
    tl.store(SCO+index+m[:,None],ceiling[:,None]-j[None,:]-1,valid)
    # After switching chains, avoid assigning a stale incumbent tail more rows than its new prefix.
    tail=live[:,None]&(ref[:,None]>=0)&(j[None,:]<limit[:,None])&(delta>=4)
    tl.store(SCO+index+m[:,None],D-j[None,:],tail)
    tl.store(USE+i,1,live&(ref>=0))


@triton.jit
def _pay_bounds(G,OFF,S,N,OK,TAKE,MK,LIM,ST,DN,LO,HI,P,V,R:tl.constexpr,D:tl.constexpr,L:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    j=tl.arange(0,8)
    live=(i<R)&(tl.load(OK+i,i<R,0)!=0)
    s=tl.load(S+i,live,0)
    base=tl.load(OFF+s,live,0)+tl.load(N+i,live,0)
    delta=base[:,None]+j[None,:]-tl.load(P+i,live,0)[:,None]
    ref=tl.load(V+i,live,-1)
    n=tl.minimum(tl.load(TAKE+i,live,0)-tl.load(MK+i,live,0),tl.load(LIM+i,live,0))
    use=live[:,None]&(ref[:,None]>=0)&(j[None,:]<n[:,None])&(delta>=0)&(delta<L)
    row=tl.load(ST+i,live,0)[:,None]+j[None,:]
    source=tl.load(G+ref[:,None]+delta,use,0)
    given=tl.load(DN+row,use,0)
    tl.store(LO+row,0,use)
    tl.store(HI+row,tl.where(source==given,1073741824,0),use)


@triton.jit
def _pay_literal(G,OFF,S,N,OK,T,LO,HI,P,V,R:tl.constexpr,L:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    live=(i<R)&(tl.load(OK+i,i<R,0)!=0)
    s=tl.load(S+i,live,0)
    delta=tl.load(OFF+s,live,0)+tl.load(N+s,live,0)-tl.load(P+i,live,0)
    ref=tl.load(V+i,live,-1)
    use=live&(ref>=0)&(delta>=0)&(delta<L)
    source=tl.load(G+ref+delta,use,0)
    tl.store(T+i,source,use)
    tl.store(LO+i,0,use)
    tl.store(HI+i,1073741824,use)


class PivotMap:
    def __init__(self,positions,omit):
        self.map=torch.from_numpy(positions).cuda()
        self.omit=omit
        self.buffers={}

    def prioritize(self,g,s,nb,ok,f,c,score,mk,lim,use,r,d):
        if r not in self.buffers:
            self.buffers[r]=tuple(torch.empty(r,dtype=torch.int64,device="cuda") for _ in range(2))
        p,v=self.buffers[r]
        assert len(self.map)==len(g.tok)
        _resolve[(r,)](self.map,g.tok,g.off,g.count,s,nb,ok,f,p,v,r,d)
        _branch[(triton.cdiv(r,64),)](g.tok,g.off,s,nb,ok,f,c,score,mk,lim,use,p,v,r,d,64)

    def bounds(self,g,s,nb,ok,take,mk,lim,st,dn,lo,hi,r,d):
        p,v=self.buffers[r]
        _pay_bounds[(triton.cdiv(r,64),)](g.tok,g.off,s,nb,ok,take,mk,lim,st,dn,lo,hi,p,v,r,d,self.omit,64)

    def literal(self,g,s,ok,t,lo,hi,r):
        p,v=self.buffers[r]
        _pay_literal[(triton.cdiv(r,128),)](g.tok,g.off,s,g.n,ok,t,lo,hi,p,v,r,self.omit,128)


def opportunities(record):
    segs,_,bounds=record
    out=[]
    offset=0
    for seq,(lo,hi) in zip(segs,bounds,strict=True):
        x=np.asarray(seq,np.int64)
        src=find_pivots(x)
        bits=30-np.log2(np.asarray(hi,np.int64)-lo)
        for p in np.flatnonzero(src>=0):
            out.append((offset+int(p),float(bits[p:p+4].sum())))
        offset+=len(seq)+1
    return offset+1,out


def map_bytes(size,starts,omit):
    # Both encodings describe exactly the same sorted positions. No source, rank, or length per command.
    raw=bytearray()
    last=-1
    for at in starts:
        raw.extend(_varint(at-last-1))
        last=at
    dense=np.zeros(size,np.uint8)
    dense[starts]=1
    opts=[zlib.compress(raw,6),zlib.compress(np.packbits(dense,bitorder="little"),6)]
    mode=int(len(opts[1])<len(opts[0]))
    return struct.pack("<4sBBII",b"IPV1",omit,mode,size,len(opts[mode]))+opts[mode]


def read_wire(wire):
    sig,omit,mode,size,n=struct.unpack_from("<4sBBII",wire)
    assert sig==b"IPV1" and omit in (1,4) and mode in (0,1)
    raw=zlib.decompress(wire[14:14+n])
    if mode:
        starts=np.flatnonzero(np.unpackbits(np.frombuffer(raw,np.uint8),bitorder="little",count=size))
    else:
        starts=[]; i=0; last=-1
        while i<len(raw):
            gap,i=_read_varint(raw,i)
            last+=1+gap
            starts.append(last)
        starts=np.asarray(starts,dtype=int)
    assert np.all(np.diff(starts)>=16) and np.all(starts+3<size)
    positions=np.zeros(size,np.uint8)
    for j in range(4): positions[starts+j]=j+1
    return positions,omit,14+n


def build(base,coder,record,opps,size,threshold,omit):
    last=-16
    starts=[]
    for pos,bits in opps:
        if pos>=last+16 and bits>=threshold:
            starts.append(pos); last=pos
    wire=map_bytes(size,starts,omit)
    positions,_,_=read_wire(wire)
    assert np.array_equal(np.flatnonzero(positions==1),starts)
    paid=(positions>0)&(positions<=omit)
    blob=wire+reencode(base,coder.archive_stats["hdr_bytes"],len(coder.seg_counts),paid,record)
    return blob,dict(omit=omit,threshold=threshold,commands=len(starts),side_bytes=len(wire),
                     old_payload_bytes_removed=len(base)+len(wire)-len(blob),bytes=len(blob))


def bench(split):
    OUT.mkdir(exist_ok=True)
    frozen_path=OUT/"frozen.json"
    if split=="check":
        frozen=json.loads(frozen_path.read_text())
        assert frozen["thresholds_considered"]==list(THRESHOLDS)
    corpus,manifest=material(split)
    if split=="check":
        development=json.loads((OUT/"dev_manifest.json").read_text())
        for field in ("source","session_sha256","content_sha256"):
            assert not ({r[field] for r in development}&{r[field] for r in manifest})
    manifest_bytes=(json.dumps(manifest,separators=(",",":"))+"\n").encode()
    manifest_file=OUT/(split+"_manifest.json")
    if manifest_file.exists(): assert manifest_file.read_bytes()==manifest_bytes
    manifest_file.write_bytes(manifest_bytes)
    nb=sum(len(t.encode()) for t in corpus)
    settings=versions.VERSIONS["ilogs-gpu-v18"]
    coder=EngineCoder(settings["model"],**settings["coder"])
    coder.decompress_many(coder.compress_many(["hello\n"*50]))
    save=[]
    original=coder._zip_bounds_mk
    def capture(segs,marks):
        intervals=original(segs,marks)
        save.append((segs,marks,intervals))
        return intervals
    coder._zip_bounds_mk=capture
    start=elapsed()
    base=gb_archive.compress_archive(coder,corpus,**settings["archive"])
    zip_s=elapsed()-start
    del coder._zip_bounds_mk
    record=save.pop()
    start=elapsed()
    size,opps=opportunities(record)
    discover_s=elapsed()-start
    rows=[]; archives={}
    settings_to_try=THRESHOLDS if split=="dev" else (frozen["chosen_threshold"],)
    for thr in settings_to_try:
        for omit in (1,4):
            start=elapsed()
            blob,r=build(base,coder,record,opps,size,thr,omit)
            r["finish_s"]=elapsed()-start
            rows.append(r); archives[(thr,omit)]=blob
    if split=="dev":
        # Select largest speed opportunity subject to an actual unchanged byte budget;
        # if no arm pays for itself, freeze the smallest size and report raw and fallback separately.
        arms=[r for r in rows if r["omit"]==4]
        passing=[r for r in arms if r["bytes"]<=len(base) and r["commands"]]
        winner=max(passing,key=lambda r:r["commands"]) if passing else min(arms,key=lambda r:r["bytes"])
        frozen=dict(chosen_threshold=winner["threshold"],thresholds_considered=list(THRESHOLDS),
                    rule="runner-up followed by three known events; min distance 16; local window 256; space commands by 16",
                    dev_manifest_sha=digest(manifest_bytes),selection="most commands at no archive growth, else smallest")
        frozen_path.write_text(json.dumps(frozen,indent=2)+"\n")
    threshold=frozen["chosen_threshold"]
    print("PIVOT-PACK",split,len(base),rows,flush=True)
    del record,save,opps
    events=coder.archive_stats["events"]
    n_jobs=sum(coder.seg_counts)
    runs=[]
    # Always execute the raw frozen candidate, even when a conservative production encoder would return baseline.
    order=[0,1,4] if split=="dev" else [0,4,1,1,4,0]
    for omit in order:
        blob=base if omit==0 else archives[(threshold,omit)]
        start=elapsed()
        if omit:
            p,L,h=read_wire(blob); coder._run_map=PivotMap(p,L); payload=memoryview(blob)[h:]
        else:
            coder._run_map=None; payload=base
        y=gb_archive.decompress_archive(coder,payload)
        u=elapsed()-start
        assert y==corpus
        st=coder.stats
        row=dict(omit=omit,unzip_s=u,ratio=nb/len(blob),exact=True,sha=digest(blob),steps=st["unzip_steps"],
                 steady_s=st["steady_s"],steady_events=st["steady_tokens"],drain_s=st["drain_s"],
                 accepted=st["accepted_per_step"],slots=st["cap_slots"])
        runs.append(row); print("PIVOT",row,flush=True)
        coder._run_map=None
    return dict(split=split,manifest_sha=digest(manifest_bytes),frozen_sha=digest(frozen_path.read_bytes()),
                job=os.environ.get("SLURM_JOB_ID"),hardware=torch.cuda.get_device_name(0),
                original_bytes=nb,documents=len(corpus),events=events,segments=n_jobs,base_bytes=len(base),base_zip_s=zip_s,
                discover_s=discover_s,threshold=threshold,trials=rows,decode=runs)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("split",choices=("dev","check"))
    split=ap.parse_args().split
    with tempfile.TemporaryDirectory() as tmp:
        load_benchmark_gate(tmp)
        result=bench(split)
    (OUT/(split+".json")).write_text(json.dumps(result,indent=2)+"\n")
    print("PIVOT-DONE",split)
