"""Use one zip launch per long layer instead of launching disjoint head ranges.
The selected masks and the archive format are exactly those of codesign_heads.
"""
import cProfile
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT/"data/benchmarks"
sys.path[:0] = [str(ROOT),str(BENCH)]
from codesign_heads import SHORT, ORIGINAL, i3, ia, merged, specialise, dataset, VERSION, MASKS
from passdp_bench import tick,write
from ilogs import gb_archive as archive, versions
from ilogs.engine_coder import EngineCoder

OUT = BENCH / "results/fk/codesign_head_zip.json"


def load_kernel(path,ranks):
    src = (ROOT/"ilogs/engine_int_attn.py").read_text()
    a,b = src.index("def _iattn("),src.index("def iattn(")
    body = src[a:b]
    marker = "    kh = tl.program_id(1)\n"
    assert body.count(marker)==1
    rules = [marker]
    for w,s in SHORT.items():
        mask = sum(1<<h for h in ranks[str(w)][:4])
        rules.append(f"    if W == {w}:\n        W = tl.where((({mask} >> kh) & 1) != 0, {w}, {s})\n")
    path.write_text(src[:a]+body.replace(marker,"".join(rules))+src[b:])
    spec = importlib.util.spec_from_file_location("codesign_head_zip_kernel",path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def run(scratch):
    ranks=json.loads((BENCH/"results/fk/codesign_routes.json").read_text())["ranked"]
    kernel=load_kernel(Path(scratch)/"codesign_head_zip_kernel.py",ranks)
    reference=json.loads((BENCH/"results/fk/codesign_heads.json").read_text())
    texts,info=dataset()
    v=versions.VERSIONS[VERSION]
    coder=EngineCoder(v["model"],**v["coder"])
    fp=coder.fp
    wins=list(coder.eng.win)
    cfg=dict(v["archive"])
    del cfg["gains"]
    opt_fp=hashlib.sha256(fp+repr((MASKS["locals"],SHORT,ranks,4)).encode()).digest()[:8]
    def dispatch(*args,**kwargs):
        if kwargs["W"] in SHORT and kwargs["recomp"]:
            return kernel.iattn(*args,**kwargs)
        return specialise(*args,**kwargs,ranks=ranks)
    result=dict(job=os.environ["SLURM_JOB_ID"],input=info,version=VERSION,arms={})
    for arm in ("learned4","native","native","learned4"):
        alt=arm=="learned4"
        coder.fp=opt_fp if alt else fp
        coder.eng.win=[(MASKS["locals"].get(w,w),s) for w,s in wins] if alt else wins
        coder._graphs.clear()
        with ExitStack() as stack:
            if alt:
                stack.enter_context(patch.object(ia,"iattn_loc",merged))
                stack.enter_context(patch.object(i3,"iattn",dispatch))
            if arm not in result["arms"]:
                warm=["preflight of the same attention mask "*260]
                assert coder.decompress_many(coder.compress_many(warm))==warm
                result["arms"][arm]=dict(zip_runs=[],zip_gpu_runs=[],decode=[])
            row=result["arms"][arm]
            t=tick()
            blob=archive.compress_archive(coder,texts,**cfg)
            z=tick()-t
            digest=hashlib.sha256(blob).hexdigest()
            assert digest==reference["arms"][arm]["sha256"]
            row["zip_runs"].append(z)
            row["zip_gpu_runs"].append(coder.archive_stats["zip_gpu_s"])
            row.update(zip_s=sum(row["zip_runs"])/len(row["zip_runs"]),sha256=digest,ratio=info["bytes"]/len(blob))
            write(OUT,result)
            print("ZIP",arm,z,row["ratio"],flush=True)
            if not row["decode"]:
                t=tick()
                rebuilt=archive.decompress_archive(coder,blob)
                u=tick()-t
                assert texts==rebuilt
                row["decode"].append(dict(s=u,exact=True,**{k:coder.stats[k] for k in
                    ("steady_tokens","steady_s","unzip_steps","unzip_gpu_s","drain_s")}))
                write(OUT,result)
                print("DECODE",arm,u,flush=True)
    result["complete"]=True
    write(OUT,result)


if __name__=="__main__":
    with tempfile.TemporaryDirectory(prefix="ilogs-heads-") as scratch:
        run(scratch)
