"""Equal-budget offline gain tuning of the native v18.5 windows and a one-tile alternative."""
import cProfile
import gc
import hashlib
import os
import sys
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/"data/benchmarks")]
from codesign_tiles import MASKS, VERSION, dataset, merged, ia
from passdp_bench import tick, write
from passdp_data import CACHE, corpus
from ilogs import gb_archive as archive, versions
from ilogs.engine_coder import EngineCoder
from ilogs.finetune import archive_gains as gains
from ilogs.finetune.qwen3 import set_layer_windows

OUT = ROOT/"data/benchmarks/results/fk/codesign_gain.json"


def run():
    train, src = corpus("dev")
    offset = 0
    training = []
    for meta in src["sources"].values():
        n = meta["documents"]
        training.extend(gains.cut_texts(train[offset:offset+n], 4_000_000))
        offset += n
    texts, info = dataset()
    v = versions.VERSIONS[VERSION]
    fitter = gains.Tuner(v["coder"]["int_model"])
    widths = [layer.win or 1024 for layer in fitter.m.layers]
    result = dict(input=info, train_sha=src["sha"], train_bytes=sum(len(x.encode()) for x in training),
                  job=os.environ["SLURM_JOB_ID"], arms={})
    deltas = {}
    for arm in ("native","locals"):
        mask = MASKS[arm]
        set_layer_windows(fitter.m,{i:mask.get(w,w) for i,w in enumerate(widths)})
        t = tick()
        d, st = fitter.tune(training,S=4096,lr=.003,seed=17,epochs=1,heldout_frac=0)
        secs = tick()-t
        deltas[arm] = d
        packed = gains.serialize(d)
        # These are shared, frozen model parameters. Keep them next to the train manifest
        # for reproducing the decoder, and fingerprint them in every research archive.
        (CACHE / f"codesign-{arm}.gains").write_bytes(packed)
        result["arms"][arm] = dict(fit_s=secs, segments=st["train_segments"], gains_bytes=len(packed),
            gains_sha256=hashlib.sha256(packed).hexdigest(), training_bits=st["train_bits_per_token"])
        write(OUT,result)
        print("FIT",arm,secs,st["train_segments"],len(packed),flush=True)
    del fitter
    gc.collect()
    torch.cuda.empty_cache()
    coder = EngineCoder(v["model"],**v["coder"])
    native = list(coder.eng.win)
    fp = coder.fp
    settings = dict(v["archive"]);del settings["gains"]
    for arm in ("locals","native"):
        row = result["arms"][arm]
        mask = MASKS[arm]
        coder.eng.win = [(mask.get(w,w),ns) for w,ns in native]
        coder.fp = hashlib.sha256(fp + repr(coder.eng.win).encode() + bytes.fromhex(row["gains_sha256"])).digest()[:8]
        coder._graphs.clear()
        archive._set_gains(coder.eng,deltas[arm],1)
        try:
            with patch.object(ia,"iattn_loc",merged if arm=="locals" else ia.iattn_loc):
                warm = ["small window test "*90]
                assert coder.decompress_many(coder.compress_many(warm)) == warm
                t = tick(); blob = archive.compress_archive(coder,texts,**settings); z = tick()-t
                t = tick(); restored = archive.decompress_archive(coder,blob); u = tick()-t
            assert restored == texts
            row.update(zip_s=z,unzip_s=u,bytes=len(blob),ratio=info["bytes"]/len(blob),exact=True,
                       sha256=hashlib.sha256(blob).hexdigest(),steps=coder.stats["unzip_steps"],
                       steady_tokens=coder.stats["steady_tokens"],steady_s=coder.stats["steady_s"])
            print("ARCHIVE",arm,row["ratio"],z,u,flush=True)
        finally:
            archive._set_gains(coder.eng,deltas[arm],-1)
        write(OUT,result)
    result["complete"] = True
    write(OUT,result)


if __name__ == "__main__":
    run()
