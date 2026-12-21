"""Held-out GB residual streams for the specx simulations (token ids only; no text is printed or stored).

stream(set, mb, S) -> dict(y int32 [n] (coded tokens with one MARKER after each hole, as archive_gains.stream_of_texts),
seg int32 [n] (segment index, S stream tokens each), info). Sets: heldout_agent, heldout_syslog (the GB bench's held-out
sets), rate_enwik8, rate_pairlogs (data/benchmarks/gb_header_probe.docs), the first `mb` MB of minified inputs.
Cached at /data20/chandan.singh/runs/specx/streams/<set>_<mb>_<S>.npz.
"""
import json, os, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUN = Path("/data20/chandan.singh/runs/specx")
MODEL = "/data20/chandan.singh/runs/lp03_ft/v18wd_long/merged"
INT = "/data20/chandan.singh/models/ilogs-int-v3-v18wd_long/model.safetensors"
MARKER = 151669
SETS = {"agent": ("heldout_agent", 64), "syslog": ("heldout_syslog", 64), "enwik8": ("rate_enwik8", 32), "pairlogs": ("rate_pairlogs", 32)}


def stream(name, S=8192):
    gset, mb = SETS[name]
    f = RUN / "streams" / f"{name}_{mb}_{S}.npz"
    if f.exists():
        z = np.load(f)
        return dict(y=z["y"], seg=z["seg"], info=json.loads(str(z["info"])))
    sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
    import gb_header_probe as G
    from ilogs_research.finetune import qwen3  # noqa: F401  (before prepare)
    from ilogs_research.finetune import prepare as P
    from ilogs_research.finetune import archive_gains as AG
    t0 = time.time()
    texts = [d.decode("utf-8", "replace") for d in G.docs(gset, int(mb * (1 << 20)))]
    tok = P.tokenizer(MODEL)
    st, nbytes, info = AG.stream_of_texts(tok, texts, S)
    st = st.astype(np.int32)
    seg = (np.arange(len(st)) // S).astype(np.int32)
    info.update(set=name, gset=gset, mb=mb, S=S, inputs=len(texts), bytes=nbytes, segments=int(seg.max()) + 1,
                build_s=round(time.time() - t0, 1))
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez(f, y=st, seg=seg, info=json.dumps(info))
    os.chmod(f, 0o644)
    return dict(y=st, seg=seg, info=info)


if __name__ == "__main__":
    for n in sys.argv[1:] or list(SETS):
        d = stream(n)
        print(n, {k: v for k, v in d["info"].items()}, flush=True)
