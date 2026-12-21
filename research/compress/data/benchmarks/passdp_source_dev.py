"""Standalone wire check on the train-only development archive."""
from pathlib import Path
import json
import sys
import time

import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/"data/benchmarks")]
from passdp_data import corpus,OUT
from passdp_parse import plan
from passdp_source import pack,open_wire,restore
from copy_entropy import tok_coder
from ilogs import gb_archive,gb_fields,hoist,dedup

texts,_=corpus("dev")
coder=tok_coder()
b,_=gb_fields.extract([hoist.hoist(t,64)[0] for t in texts],("auto","lnum2"))
x=np.concatenate([np.asarray(v,np.int32) for v in coder.encode_texts(b)])
result={}
for arm in ("baseline","conservative"):
    k,c=gb_archive.parse(x,4096,48,128)
    if arm!="baseline":c,*_=plan(x,k,c,0.,36.)
    orig=dedup.encode_copies_cols(c)
    w,m=pack(x,c)
    cp,mode,esc=open_wire(w)
    t=time.perf_counter();z=restore(x[k],cp,mode,esc,len(x));cold=time.perf_counter()-t
    assert np.array_equal(z,x)
    t=time.perf_counter();restore(x[k],cp,mode,esc,len(x));hot=time.perf_counter()-t
    result[arm]=dict(copies=len(c),native=len(orig),rank=len(w),modes=m,exact=True,expand_warm_s=hot)
(OUT/"source_dev.json").write_text(json.dumps(result,indent=2)+"\n")
print(result)
