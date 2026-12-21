"""il02-strd (2026-12-12, decode-speed review): checks of qwen3.set_stride_heads (config ilogs_stride_heads) on kvw16_B (v19), 1 GPU.
Arm S: the long (full-window) KV heads of stored layers 3 (heads 3, 5, 6, 7) and 10 (heads 4, 5, 6, 7) compute attention at even
in-unit positions only (p counted from the unit's [EOS] = 0); odd p reuses p - 1's output (per query head, before o_proj). Arm L: lag 1.
check   (a) stride off: event bits and final hidden states of one pairlogs and one enwik8 16K-event segment equal (torch.equal) to a
        snapshot of the committed qwen3.py (--snap, `git archive HEAD`) and to a second run; (b) stride on: layers 0-2 attention
        outputs and layer 3's K / V unchanged, layer 3's long heads at odd p equal off's at p - 1 (even p: equal off's), its short
        heads unchanged; layer 10's long heads at odd p equal its own p - 1 (positions sharing a source equal). Same for Arm L's rule (src 2k - 1). Writes results/fk/strd_check.json.
dirs    unhealed model dirs $R/strd_<arm>_unhealed/merged: kvw16_B/merged's files linked, config.json + ilogs_stride_heads, for
        quality_diag.py score (unpacked single segments, as kvw16_B's own 8K / 16K rows).
Result (2026-12-12, jobs 2678566 / 2678576, check all_ok; Fig. 2a-weighted bits vs kvw16_B, quality_diag score): unhealed Arm S
+37.1% (8K) / +38.2% (16K), Arm L +87.0% / +89.8%; healed Arm S (strd_S, 2,500 steps, job 2678574) +5.63% / +5.70%: STOP (> +0.6%).
Run: sbatch slurm_scripts/il02_strd_probe.sbatch"""
import argparse, json, os, subprocess, sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
CODE = Path(os.environ.get("STRD_SNAP") or ROOT)  # STRD_SNAP: import ilogs / quality_diag from a snapshot of the committed code (check (a))
sys.path[:0] = [str(CODE), str(CODE / "data/benchmarks")]
R = Path("/data20/chandan.singh/runs/lp03_ft")
V19 = R / "kvw16_B/merged"
LONG = {3: [3, 5, 6, 7], 10: [4, 5, 6, 7]}  # v19's full-window KV heads (ilogs_head_windows lists the 245 ones)
ARMS = {"S": dict(stride=2, lag=0), "L": dict(stride=2, lag=1)}
OUT = ROOT / "data/benchmarks/results/fk/strd_check.json"


def spec(arm):
    return {str(L): dict(ARMS[arm], heads=hs) for L, hs in LONG.items()}


def segs(n=16384):
    """One pairlogs and one enwik8 segment of n events (quality_diag's ev grid, the first segment of each set)."""
    import quality_diag as QD
    from ilogs_research.finetune import prepare as P, pairs as PP
    tok = P.tokenizer(str(V19))
    pd = PP.PairDict(json.loads((V19 / "config.json").read_text())["ilogs_pairs"]["path"])
    return [QD.segments(s, tok, n, "ev", pd)[0][0] for s in ("pairlogs", "enwik8")], tok.eos_token_id


def forward(model, e, eos):
    """(event bits [n], final hidden [T, d]) of one unpacked segment, as quality_diag.bits_of."""
    from ilogs_research.finetune import pairs as PP
    from ilogs_research.finetune.splice import MARKER
    n = len(e); T = -(-(n + 1) // 128) * 128
    ids = np.full(T, eos, np.int64); ids[1:n + 1] = e
    lab = np.full(T, -100, np.int64); lab[:n] = np.where(e == MARKER, -100, e)
    pos = np.arange(T, dtype=np.int64); doc = np.zeros(T, np.int32); doc[n + 1:] = 1
    ids_t, pos_t, doc_t, lab_t = (torch.from_numpy(x)[None].cuda() for x in (ids, pos, doc, lab))
    with torch.no_grad():
        h = model.hidden(ids_t, pos_t, model.make_mask(doc_t, T, pos_t))
    return PP.event_bits(model, ids_t, pos_t, doc_t, lab_t, T).cpu(), h[0].float().cpu()


def load():
    import quality_diag as QD
    return QD.load_model(argparse.Namespace(model=str(V19), qat=None, master=None))[0]


def cmd_snap(a):
    """Run with STRD_SNAP = the snapshot dir: save bits / hidden of the stride-off forward of the committed code."""
    from ilogs_research.finetune import qwen3 as Q
    assert Path(Q.__file__).resolve().is_relative_to(Path(os.environ["STRD_SNAP"]).resolve()), Q.__file__
    m = load(); ss, eos = segs()
    torch.save([forward(m, e, eos) for e in ss], a.out)


def cmd_check(a):
    from ilogs_research.finetune import qwen3 as Q
    res = {}
    ss, eos = segs()
    if a.snap:  # (a) committed code in a subprocess
        f = Path(a.tmp) / "strd_snap.pt"
        env = dict(os.environ, PYTHONPATH=a.snap, STRD_SNAP=a.snap)
        subprocess.run([sys.executable, __file__, "snap", "--out", str(f)], env=env, check=True, cwd=a.snap)
        ref = torch.load(f)
    m = load()
    assert not any(l.stride_heads for l in m.layers)
    off = [forward(m, e, eos) for e in ss]
    res["a_off_rerun_equal"] = all(torch.equal(x[0], y[0]) and torch.equal(x[1], y[1]) for x, y in zip(off, [forward(m, e, eos) for e in ss]))
    if a.snap:
        res["a_off_vs_committed_equal"] = all(torch.equal(x[0], y[0]) and torch.equal(x[1], y[1]) for x, y in zip(off, ref))
    G = m.layers[3].nh // m.layers[3].nkv

    def caps(e):
        for l in m.layers:
            l.capture = {}
        forward(m, e, eos)
        out = [dict(l.capture) for l in m.layers]
        for l in m.layers:
            l.capture = None
        return out

    for arm in ARMS:
        r = {}
        for si, e in enumerate(ss):
            n = len(e) + 1  # unit 0: [EOS] + n events (the padding unit after it is ignored)
            Q.set_stride_heads(m, None); c0 = caps(e)
            Q.set_stride_heads(m, {int(L): d for L, d in spec(arm).items()}); c1 = caps(e)
            p = torch.arange(n); src = (p - p % ARMS[arm]["stride"] - ARMS[arm]["lag"]).clamp(min=0)
            ok = dict(layers_0_2_equal=all(torch.equal(c0[i]["a"], c1[i]["a"]) for i in range(3)),
                      layer3_kv_equal=torch.equal(c0[3]["k"], c1[3]["k"]) and torch.equal(c0[3]["v"], c1[3]["v"]))
            for L in (3, 10):
                lq = torch.tensor([h * G + j for h in LONG[L] for j in range(G)])
                sq = torch.tensor([q for q in range(m.layers[L].nh) if q not in set(lq.tolist())])
                a0, a1 = c0[L]["a"][:n].cpu(), c1[L]["a"][:n].cpu()
                if L == 3:  # same inputs: on = off gathered at src for the long heads, short heads unchanged
                    ok["layer3_long_eq_off_at_src"] = torch.equal(a1[:, lq], a0[src][:, lq])
                    ok["layer3_short_unchanged"] = torch.equal(a1[:, sq], a0[:, sq])
                grp = p - p % ARMS[arm]["stride"]  # positions with the same src carry one output (the group's first position)
                ok[f"layer{L}_long_const_in_group"] = torch.equal(a1[:, lq], a1[grp][:, lq])
                ok[f"layer{L}_long_changed_somewhere"] = not torch.equal(a1[:, lq], a0[:, lq])
            r[["pairlogs", "enwik8"][si]] = ok
        res[f"b_arm_{arm}"] = r
    Q.set_stride_heads(m, None)
    res["all_ok"] = bool(res["a_off_rerun_equal"] and res.get("a_off_vs_committed_equal", True)
                         and all(v for k in res if k.startswith("b_") for d in res[k].values() for v in d.values()))
    print(json.dumps(res, indent=1))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1) + "\n")


def cmd_dirs(a):
    for arm in a.arms:
        d = R / f"strd_{arm}_unhealed/merged"
        d.mkdir(parents=True, exist_ok=True)
        for f in V19.iterdir():
            if f.name != "config.json" and not (d / f.name).exists():
                (d / f.name).symlink_to(f)
        cfg = json.loads((V19 / "config.json").read_text())
        cfg["ilogs_stride_heads"] = spec(arm)
        (d / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
        os.chmod(d / "config.json", 0o644)
        print(d)


def main():
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("check"); c.add_argument("--snap", default=None); c.add_argument("--tmp", default="/home/chandan.singh/.claude/jobs/f00a1f6d/tmp")
    sn = sp.add_parser("snap"); sn.add_argument("--out", required=True)
    d = sp.add_parser("dirs"); d.add_argument("--arms", nargs="+", default=list(ARMS))
    a = p.parse_args()
    {"check": cmd_check, "snap": cmd_snap, "dirs": cmd_dirs}[a.cmd](a)


if __name__ == "__main__":
    main()
