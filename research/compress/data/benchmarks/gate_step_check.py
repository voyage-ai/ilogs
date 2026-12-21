"""Step-level exactness of the fused gated step (ilogs/engine/gate_fused.py) against the torch step (engine_coder._graph_gate): zips SET's
first MB megabytes as a GB archive (GB_VERSION's mask / vpack / marker, no gains) and unzips it with both step functions built
for every row bucket; at every EVERY-th replay it snapshots the whole mutable state (slot state, range decoders and their
token log without its dump slot, drafter tables, gate calibration, marker pointers, index counts), runs the torch step twice (A, A') and the fused
step (B) from that snapshot (after one draft pass, so the drafter's racy inserts are done before the snapshot) and compares every state tensor and the step buffers (drafts, tiles). A = A' shows which tensors
the torch step itself leaves nondeterministic (the drafter's concurrent inserts); B must equal A wherever A = A'. Other replays
run the fused graph. Writes data/benchmarks/results/v15_gb/stepcheck_<version>_<set>.json.
Run: GB_VERSION=... GB_SEGMENT=4096 .venv/bin/python data/benchmarks/gate_step_check.py SET MB [EVERY]"""
import json, os, sys, time
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
import gb_header_probe as G  # noqa: E402
from ilogs.archive import gb as gb_archive  # noqa: E402
from ilogs_research import versions  # noqa: E402
from ilogs.engine import coder as E  # noqa: E402

gset, mb = sys.argv[1], float(sys.argv[2])
EVERY = int(sys.argv[3]) if len(sys.argv) > 3 else 97
VER = os.environ.get("GB_VERSION", "ilogs-gpu-v17.4-s4k")
V = versions.VERSIONS[VER]; A = V.get("archive", {})
c = E.EngineCoder(V["model"], **dict(V["coder"], **({"segment": int(os.environ["GB_SEGMENT"])} if os.environ.get("GB_SEGMENT") else {})))
x = [d.decode("utf-8", "replace") for d in G.docs(gset, int(mb * (1 << 20)))]
c.decompress_many(c.compress_many(["hello\n" * 50]))
a = gb_archive.compress_archive(c, x, 64, 192, None, vmask=A.get("vmask", True), marker=A.get("marker"),
                                **{k: v for k, v in A.items() if k in ("vmask_min_tokens", "vmask_max_frac", "vpack")})
REC = dict(n=0, checks=0, diffs={}, nondet={}, bad=[])


def state(gr, g, st, dr):
    """Every tensor a step may write (by name)."""
    T = {f"st.{k}": v for k, v in st.items() if torch.is_tensor(v)}
    T.update({f"g.{k}": getattr(g, k) for k in ("pos", "trail", "low", "high", "code", "n", "err", "tok")})
    for k in ("done", "key", "val"):
        if hasattr(dr, k):
            T[f"dr.{k}"] = getattr(dr, k)
    if c._mkt is not None:
        T["mkp"] = c._mkt[1]
    if c._ix is not None:
        T.update({f"ix.{k}": getattr(c._ix, k) for k in ("cA", "cDG", "cDI", "cI")})
    return T


class Both:
    def __init__(self, ga, gb, g, st, dr):
        self.ga, self.gb, self.g, self.st, self.dr = ga, gb, g, st, dr

    def replay(self):
        gb, ga = self.gb, self.ga
        gb["row_slot"].copy_(ga["row_slot"])
        REC["n"] += 1
        if REC["n"] % EVERY:
            gb["graph"].replay()
            return
        # one draft pass first: it inserts this step's new n-gram windows, so the three runs below only look up (the
        # drafter's concurrent inserts are its one nondeterministic part; a real step does these same inserts)
        self.dr.draft(self.st["stream"][ga["row_slot"]], torch.empty(len(ga["row_slot"]), c.spec, dtype=torch.int64, device="cuda"))
        torch.cuda.synchronize()
        T = state(ga, self.g, self.st, self.dr)
        snap = {k: v.clone() for k, v in T.items()}
        outs = []
        for which in ("A", "A2", "B"):
            for k, v in T.items():
                v.copy_(snap[k])
            (gb if which == "B" else ga)["step"]()
            torch.cuda.synchronize()
            o = {k: (v[:-1] if k == "g.tok" else v).clone() for k, v in T.items()}  # g.tok[-1]: the log's dump slot (never read)
            o["tiles"] = (gb if which == "B" else ga)["tiles"].clone()
            outs.append(o)
        a1, a2, b = outs
        REC["checks"] += 1
        for k in a1:
            nd = a1[k].shape != a2[k].shape or not torch.equal(a1[k], a2[k])
            if nd:
                REC["nondet"][k] = REC["nondet"].get(k, 0) + 1
            if a1[k].shape != b[k].shape or not torch.equal(a1[k], b[k]):
                REC["diffs"][k] = REC["diffs"].get(k, 0) + 1
                if not nd and len(REC["bad"]) < 20:
                    ne = (a1[k] != b[k]).nonzero()
                    REC["bad"].append(dict(replay=REC["n"], tensor=k, n_diff=int(ne.shape[0]), first=ne[:3].tolist(),
                                           a=a1[k][tuple(ne[0])].item() if ne.shape[0] else None, b=b[k][tuple(ne[0])].item() if ne.shape[0] else None))
        # continue from the fused step's state (already in place)


_orig = E.EngineCoder._graph_gate


def _gg(self, R, g, st, dr):
    key = ("gate", R)
    if key in self._graphs:
        return self._graphs[key]
    os.environ["ILOGS_FUSE_GATE"] = "0"; ga = _orig(self, R, g, st, dr); self._graphs.pop(key)
    os.environ["ILOGS_FUSE_GATE"] = "1"; gb = _orig(self, R, g, st, dr); self._graphs.pop(key)
    d = dict(ga, graph=Both(ga, gb, g, st, dr))
    self._graphs[key] = d
    return d


E.EngineCoder._graph_gate = _gg
t = time.time(); y = gb_archive.decompress_archive(c, a); u = time.time() - t
res = dict(version=VER, set=gset, mb=mb, every=EVERY, replays=REC["n"], checks=REC["checks"], roundtrip=y == x,
           nondeterministic_in_torch_step=REC["nondet"], differs_fused_vs_torch=REC["diffs"], bad=REC["bad"],
           unexplained=[k for k in REC["diffs"] if k not in REC["nondet"]], unzip_s=round(u, 1), cpu_draft_env=os.environ.get("ILOGS_CPU_DRAFT"))
print(json.dumps(res, indent=1))
json.dump(res, open(ROOT / f"data/benchmarks/results/v15_gb/stepcheck_{VER}_{gset}.json", "w"), indent=1)
