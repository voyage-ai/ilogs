"""Frozen four-long-head mask versus released v18.5 at a decimal GB, with ordinary gains."""
import cProfile
import hashlib
import json
import os
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT/"data/benchmarks"
sys.path[:0] = [str(ROOT),str(BENCH)]
from codesign_head_zip import SHORT, VERSION, MASKS, i3, ia, load_kernel, merged, specialise
from passdp_bench import tick,write
from passdp_data import corpus
from ilogs import gb_archive as archive, versions
from ilogs.engine_coder import EngineCoder

OUT=BENCH/"results/fk/codesign_gb.json"


def measure(arm):
    ranks=json.loads((BENCH/"results/fk/codesign_routes.json").read_text())["ranked"]
    # Keep the model fixed before the full-size archive. The zip kernel must already
    # have produced the identical candidate bytes at 96 MB with the new schedule.
    screen=json.loads((BENCH/"results/fk/codesign_head_zip.json").read_text())
    previous=json.loads((BENCH/"results/fk/codesign_heads.json").read_text())
    assert screen["arms"]["learned4"]["sha256"]==previous["arms"]["learned4"]["sha256"]
    texts,info=corpus("gb")
    assert sum(len(x.encode()) for x in texts)==10**9
    v=versions.VERSIONS[VERSION]
    job=os.environ["SLURM_JOB_ID"]
    if arm=="native":
        base=dict(job=job,version=VERSION,input=info,ranks=ranks,arms={})
    else:
        base=json.loads(OUT.read_text())
        assert base["job"]==job and base["input"]["sha"]==info["sha"]
        assert base["arms"]["native"]["exact"]
    with tempfile.TemporaryDirectory(prefix="ilogs-heads-gb-") as scratch:
        kernel=load_kernel(Path(scratch)/"codesign_head_zip_kernel.py",ranks)
        def dispatch(*args,**kwargs):
            if kwargs["W"] in SHORT and kwargs["recomp"]:
                return kernel.iattn(*args,**kwargs)
            return specialise(*args,**kwargs,ranks=ranks)
        # Reset both coders, including the ordinary per-archive tuner. Each timed
        # call pays its own archive gain fit and serializes its own result.
        t=tick()
        coder=EngineCoder(v["model"],**v["coder"])
        load_s=tick()-t
        with ExitStack() as stack:
            if arm=="learned4":
                coder.fp=hashlib.sha256(coder.fp+repr((MASKS["locals"],SHORT,ranks,4)).encode()).digest()[:8]
                coder.eng.win=[(MASKS["locals"].get(w,w),s) for w,s in coder.eng.win]
                stack.enter_context(patch.object(ia,"iattn_loc",merged))
                stack.enter_context(patch.object(i3,"iattn",dispatch))
            warm=["short round-trip before the archive " * 260]
            assert coder.decompress_many(coder.compress_many(warm))==warm
            t=tick()
            blob=archive.compress_archive(coder,texts,**v["archive"])
            zip_s=tick()-t
            stats=coder.archive_stats
            bodies={}
            offset=0
            for source,meta in info["sources"].items():
                nxt=offset+meta["documents"]
                bodies[source]=sum(stats["body_bytes"][offset:nxt])
                offset=nxt
            row=dict(zip_s=zip_s,load_s=load_s,bytes=len(blob),ratio=10**9/len(blob),
                     sha256=hashlib.sha256(blob).hexdigest(),body=bodies,
                     zip_stats={k:stats.get(k) for k in ("zip_gpu_s","gains_s","gains_bytes","events","hdr_bytes","prep_s")})
            base["arms"][arm]=row
            write(OUT,base)
            print("ZIP",arm,zip_s,row["ratio"],flush=True)
            t=tick()
            rebuilt=archive.decompress_archive(coder,blob)
            unzip_s=tick()-t
            assert rebuilt==texts
            row["unzip_s"]=unzip_s
            row["exact"]=True
            row["decode"]={k:coder.stats.get(k) for k in ("unzip_steps","slot_steps","steady_s","steady_tokens",
                                    "accepted_per_step","unzip_gpu_s","drain_s","capture_s","cap_slots")}
            write(OUT,base)
            print("DECODE",arm,unzip_s,row["decode"],flush=True)
    base["complete"]=arm=="learned4"
    write(OUT,base)


if __name__=="__main__":
    if len(sys.argv)==1:
        measure("native")
        # exec releases CUDA contexts, graphs, tuner caches and worker resources
        # before the second arm and retains the same Slurm allocation and GPU.
        os.execv(sys.executable,[sys.executable,"-P",str(Path(__file__).resolve()),"learned4"])
    assert sys.argv[1:]==["learned4"]
    measure("learned4")
