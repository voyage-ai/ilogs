"""Archive test for one signed-int8 P.V dot, with the original windows and full v18.5 speculation."""
import cProfile
import hashlib
import importlib.util
import os
import subprocess
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "data/benchmarks"
sys.path[:0] = [str(ROOT),str(BENCH)]
from codesign_tiles import VERSION, dataset
from passdp_bench import tick, write
from ilogs import engine_intv3 as i3, gb_archive as archive, versions
from ilogs.engine_coder import EngineCoder

OUT = BENCH / "results/fk/codesign_p7.json"


def compare(module):
    texts, info = dataset()
    v = versions.VERSIONS[VERSION]
    settings = dict(v["archive"])
    del settings["gains"]
    coder = EngineCoder(v["model"],**v["coder"])
    native = coder.fp
    alt = hashlib.sha256(native+b"v1-p7-nearest-cap127").digest()[:8]
    assert not i3.SPLITW and all(w for w, _ in coder.eng.win)
    result = dict(job=os.environ["SLURM_JOB_ID"],input=info,version=VERSION,arms={})
    blobs = {}
    for arm in ("native","p7","p7","native"):
        coder.fp = native if arm == "native" else alt
        coder._graphs.clear()
        with ExitStack() as stack:
            if arm=="p7":
                stack.enter_context(patch.object(i3,"iattn",module.iattn))
            if arm not in blobs:
                warm = ["attention pilot for a full block of causal data " * 160]
                assert coder.decompress_many(coder.compress_many(warm)) == warm
                t = tick()
                blobs[arm] = archive.compress_archive(coder,texts,**settings)
                z = tick()-t
                stats = coder.archive_stats
                body = {}
                i = 0
                for name,n in info["sources"].items():
                    body[name] = sum(stats["body_bytes"][i:i+n])
                    i += n
                result["arms"][arm]=dict(zip_s=z, zip_gpu_s=stats["zip_gpu_s"], body=body,
                    events=stats["events"],bytes=len(blobs[arm]),ratio=info["bytes"]/len(blobs[arm]),
                    sha=hashlib.sha256(blobs[arm]).hexdigest(),decode=[])
                write(OUT,result)
                print("ZIP",arm,z,result["arms"][arm]["ratio"],flush=True)
            t = tick()
            restored = archive.decompress_archive(coder,blobs[arm])
            u = tick()-t
            assert restored == texts
            row = dict(s=u,exact=True,**{k:coder.stats[k] for k in
                       ("unzip_steps","steady_s","steady_tokens","accepted_per_step","unzip_gpu_s","drain_s")})
            result["arms"][arm]["decode"].append(row)
            write(OUT,result)
            print("DECODE",arm,row,flush=True)
    result["complete"] = True
    write(OUT,result)


if __name__ == "__main__":
    # Keep the repository engine untouched. Triton needs a real source file to JIT.
    with tempfile.TemporaryDirectory(prefix="ilogs-codesign-") as scratch:
        path = Path(scratch)/"codesign_p7_kernel.py"
        subprocess.run(["patch","--batch","--fuzz=0","-o",str(path),str(ROOT/"ilogs/engine_int_attn.py"),
                        str(BENCH/"codesign_p7.patch")],check=True)
        spec = importlib.util.spec_from_file_location("codesign_p7_kernel",path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        compare(module)
