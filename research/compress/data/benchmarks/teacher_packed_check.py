"""Check of train.py --teacher-packed (2026-12-12, il02-kvw2): a pair-model teacher (v28q merged) reads the packed student row and KD
is fused_kd over the full head [embed; pair out rows] of student and teacher.

Student = v28q merged as train.py sets it up (QAT spec of its config incl. e=m63, pair rows from the checkpoint, no head split).
On packed rows of held-out GB residual streams (pair_eval.stream_of: enwik8 and pairlogs, 4,096-token segments, rows of T = 16,512
with 3 units as in training):
  (a) KL(teacher || student) per event with teacher = the same v28q weights without QAT: only the QAT gap, so ~0; also with the
      student's QAT off (must be ~0 up to bf16: checks that pair ids index the concatenated heads the same way);
  (b) the hard NLL of the new path (fused_kd's nll) equals the existing path's (pairs.pair_kd with the v15c token teacher on the
      unpacked rows), since both are -log q(event) over the student's full head;
  (c) teacher forward time per row batch: v28q (14 layers, packed rows) vs v15c (20 layers, unpacked rows) vs the student forward.
Run (1 GPU): .venv/bin/python data/benchmarks/teacher_packed_check.py [--rows 12]
Writes data/benchmarks/results/teacher_packed/check.json
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ilogs_research.finetune import qwen3 as Q, pairs as PP  # noqa: E402
from ilogs_research.finetune.qwen3 import fused_kd  # noqa: E402

R = "/data20/chandan.singh/runs/lp03_ft"
EOS = 151643


class SegCorpus:
    def __init__(self, segs):
        self.segs = segs

    def tokens(self, fid, off, n):
        return self.segs[off][:n]


def kl_events(h, ht, Ws, Wt, lab, chunk=2048):
    """sum over valid events of KL(softmax(ht Wt) || softmax(h Ws)) and the teacher's entropy."""
    h, ht, y = h.reshape(-1, h.shape[-1]), ht.reshape(-1, ht.shape[-1]), lab.reshape(-1)
    kl = torch.zeros((), device=h.device, dtype=torch.float64); ent = torch.zeros_like(kl)
    for s in range(0, len(y), chunk):
        v = y[s:s + chunk] >= 0
        lp = torch.log_softmax((h[s:s + chunk] @ Ws.t()).float(), -1)
        lt = torch.log_softmax((ht[s:s + chunk] @ Wt.t()).float(), -1)
        pt = lt.exp()
        kl += ((pt * (lt - lp)).sum(-1) * v).sum().double()
        ent += (-(pt * lt).sum(-1) * v).sum().double()
    return kl, ent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", default=f"{R}/v28q_heal/merged")
    ap.add_argument("--teacher", default=f"{R}/v28q_heal/merged")
    ap.add_argument("--old-teacher", default=f"{R}/v15c_heal/merged")
    ap.add_argument("--rows", type=int, default=12, help="rows per set (3 per micro-batch)")
    ap.add_argument("--T", type=int, default=16512)
    ap.add_argument("--alpha", type=float, default=0.5)
    a = ap.parse_args()
    sys.path.insert(0, str(ROOT / "data/benchmarks"))
    from pair_eval import stream_of
    dev = torch.device("cuda")
    cfg = json.loads((Path(a.student) / "config.json").read_text())
    spec = ",".join(f"{k}={v}" for k, v in cfg["ilogs_qat"].items())
    st = Q.load(a.student, 0, 0, dev, attn="fa4")
    Q.embed_qat(st, cfg["ilogs_qat"]["e"])
    tn = Q.no_qat(Q.load(a.teacher, 0, 0, dev, attn="fa4"))
    to = Q.no_qat(Q.load(a.old_teacher, 0, 0, dev, attn="fa4"))
    pd = PP.PairDict(cfg["ilogs_pairs"]["path"]); PD = pd.dev(dev)
    assert tn.config["ilogs_pairs"]["sha256"] == pd.sha256
    Q.MAX_UNIT = 8193 * 2
    Wt = tn.head_weight().detach()  # as train.py t_head
    hid = {k: torch.compile(m.hidden, dynamic=False) for k, m in (("student", st), ("teacher_packed", tn), ("teacher_v15c", to))}
    out, times = {}, {k: [] for k in hid}
    for name in ("enwik8", "pairlogs"):
        segs, _ = stream_of(name, None)
        segs = [s for s in segs if len(s) == 4096][:a.rows * 3]
        units = np.array([[0, i, len(s)] for i, s in enumerate(segs)], np.int64)
        corpus = SegCorpus(segs)
        acc = {k: 0.0 for k in ("events", "nll_new", "nll_old", "loss_new", "loss_old", "kl_qat", "kl_noqat", "ent_t")}
        for b in range(0, len(segs) // 3 // 3 * 3, 3):  # micro-batches of 3 rows x 3 units
            arr = [PP.make_rows(corpus, units, [3 * r, 3 * r + 1, 3 * r + 2], a.T, EOS, pd) for r in range(b, b + 3)]
            for j, x in enumerate(arr):
                x[5][:] += j * a.T
            ids_s, pos, doc, lab, ids_t, i1, a1, v2 = (torch.from_numpy(np.stack(x)).to(dev) for x in zip(*arr))
            mask = st.make_mask(doc.to(torch.int32), a.T, pos)
            with torch.no_grad():
                Q.set_qat(spec)
                for k, (m, ids) in dict(student=(st, ids_s), teacher_packed=(tn, ids_s), teacher_v15c=(to, ids_t)).items():
                    torch.cuda.synchronize(); t0 = time.time()
                    hh = hid[k](ids, pos, mask[:2])
                    torch.cuda.synchronize(); times[k].append(time.time() - t0)
                    if k == "student":
                        h = hh
                    elif k == "teacher_packed":
                        ht_n = hh
                    else:
                        ht_o = hh
                Ws = st.head_weight()
                ln, nn = fused_kd(h, ht_n, Ws, lab, a.alpha, Wt=Wt)
                lo, no = PP.pair_kd(h, st.pair_rows("out").to(torch.bfloat16), st.embed, to.embed, ht_o, lab, i1, a1, v2, a.alpha, PD)
                kq, et = kl_events(h, ht_n, Ws, Wt, lab)
                Q.set_qat(None)
                h0 = st.hidden(ids_s, pos, mask)
                k0, _ = kl_events(h0, ht_n, st.head_weight(), Wt, lab)
            for k, v in dict(events=(lab >= 0).sum(), nll_new=nn, nll_old=no, loss_new=ln, loss_old=lo, kl_qat=kq, kl_noqat=k0, ent_t=et).items():
                acc[k] += float(v)
        e = acc["events"]
        out[name] = dict(events=int(e), **{k: acc[k] / e for k in acc if k != "events"},
                         nll_rel_diff=(acc["nll_new"] - acc["nll_old"]) / acc["nll_old"], kl_qat_over_nll=acc["kl_qat"] / acc["nll_new"])
        print(name, json.dumps({k: round(v, 6) if isinstance(v, float) else v for k, v in out[name].items()}), flush=True)
    out["forward_s_per_microbatch_median"] = {k: float(np.median(v[1:])) for k, v in times.items()}  # first call compiles
    out["note"] = "per-event nats; kl_qat = KL(v28q no-QAT || v28q QAT student); kl_noqat: student QAT off (head mapping check)"
    od = ROOT / "data/benchmarks/results/teacher_packed"; od.mkdir(parents=True, exist_ok=True)
    (od / "check.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["forward_s_per_microbatch_median"]))


if __name__ == "__main__":
    main()
