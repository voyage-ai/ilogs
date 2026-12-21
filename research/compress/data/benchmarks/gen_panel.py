"""Generalization panel (2026-12-13, il02-gen): bits per byte on held-out, out-of-distribution text, per domain and per source,
for the mix v6 heals (v6_13l, v6_12l) against v19 = kvw16_B, P13_lr4 = v20 (13L, default) and P12_lr4 (12L variant).

Scoring path = quality_diag.py score at 4,096 events (cut "ev"): per source, the minified texts -> zip_tokens (hoist 64, no
dedup) -> gb_archive.parse at S = 4,096 (m_far 64, m_near 192) -> splice marker B before the first residual token after each
hole (pair_eval.stream_of) -> p4096_a1bg pair packing -> segments of 4,096 events, one row each ([EOS] first, markers inputs
only, quality_diag.bits_of). Bits per byte = LM bits / minified UTF-8 bytes of the source's texts (copy lists left out, the
same for every model), as quality_diag's agent / syslog sets.
K / V steps: static, as the integer file (seed_code.fixed_kv_grids logic: K one 2^ek step per layer, V one 2^ev step per channel),
so a segment's bits do not depend on what else is in the batch. The steps come from intfmt.calibrate run on the model being
scored, exactly as intv3_ref.build calibrates (Q.load + intfmt.layer_forward, 40K validation tokens per calibration domain);
an un-packaged merge (no int file) thus gets its own int calibration. For a model that has an int file
(/data20/chandan.singh/models/ilogs-int-v3-<tag>), the calibrated steps are checked against the file's (kv_check in the json).

Domains (each a fixed sample frozen in results/gen_panel/manifest.json: per item the path or (source, shard, row), sha256 of the
text bytes scored, and per source the sha256 of the packed event stream; every model sees identical events):
  agent        heldout_eval.AGENT sources, the frozen heldout_agent documents (heldout_sets.json), per source
  ra_blind     ResearchArena blind cohort of report 01c (data/agent_logs/blind_select.py, /data20/chandan.singh/data/blind_ra),
               per agent (claudecode, codex, opencode), sessions in manifest order up to RA_CAP raw bytes per agent
  syslog       heldout_eval.SYSLOG sources, the frozen heldout_syslog documents, per source
  loghub       Loghub systems (data/loghub/make_sets.py rate files, first LOGHUB_CAP bytes of <system>_00.log) and
               clp_hadoop_part1 (tokenizer-only, never trained: heldout_eval asserts it is not in SYSLOG_TRAIN_V6)
  enwik8       first 1 MB slices enwik8_0..3 (report 01 benchmark; Wikipedia is kept out of FineWeb: ilogs data.py audit guard)
  multiling    FineWeb-2 rows of multiling_fw2b's validation split (split 1; training reads split 0 only, mix.py / prepare_zip),
               seeded, up to ML_CAP bytes; sha1 checked against split 0 of multiling_fw2 and multiling_fw2b
  fineweb_val  the frozen fineweb_val documents (FineWeb-Edu split 1, English prose: an in-mix type, held-out rows)
  code_py      heldout_code: numpy / sympy / pandas / networkx sources (frozen file prefixes)
  code_other   heldout_code2: C, C++, Go, Java, JavaScript, TypeScript cut from stackv2 shard 763 (no training source reads it)
  json         heldout_json: MongoDB sample collections (frozen file prefixes)
Every session source is asserted absent from the v6 runs' args.json sources and tokonly_sources.

Commands
  build                 freeze the sample (manifest.json) and cache the packed events (EV_DIR, outside the repo)
  score --model DIR --name TAG   -> results/gen_panel/<TAG>.json
  table [TAG ...]       per merge: % vs v20 (P13_lr4), P12_lr4 (12L merges) and v19 per domain, macro mean, worst, FLAGs
Run (1 GPU): slurm_scripts/il02_gen_panel.sbatch (MODEL=DIR NAME=TAG)
"""
import argparse, glob, hashlib, json, math, sys, time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data/benchmarks"))
OUT = ROOT / "data/benchmarks/results/gen_panel"
MAN = OUT / "manifest.json"
EV_DIR = Path("/data20/chandan.singh/results/gen_panel/events")
DICT = "/data20/chandan.singh/models/ilogs-pairs/p4096_a1bg"
TOKZ = "/data20/chandan.singh/runs/lp03_ft/kvw16_B/merged"  # tokenizer (all compared models share it: Qwen3 vocabulary)
RUNS = ["/data20/chandan.singh/runs/lp03_ft/v6_13l", "/data20/chandan.singh/runs/lp03_ft/v6_12l"]
S, SEG = 4096, 4096
RA_CAP, LOGHUB_CAP, HADOOP_CAP, ML_CAP, ENWIK_CAP = 3_000_000, 393_216, 1_500_000, 3_000_000, 1_000_000
DOMAINS = ["agent", "ra_blind", "syslog", "loghub", "enwik8", "multiling", "fineweb_val", "code_py", "code_other", "json"]
BASE = {"v19": "kvw16_B", "v20": "prn13_lr4", "P12_lr4": "prn12_lr4"}  # v20 = P13_lr4 (13L default); P12_lr4 = 12L variant
LONG_BASE = {"v18wc_long": "v18wc_long"}  # long-window panel (16K / 32K events) reference: 20 layers, no token pairs
FLAG_PCT = 0.3
RULE_PP = 0.2  # checkpoint rule: keep the last merge unless its macro is worse than 22.5K's by more than this (points of %)
# Sources left out of their domain's bpb in the table (still scored, still in the per-source lines): gen_panel_leak.py
# (leak_check.json) found 1.9% of the OpenSSH sample's 32-token windows, all rare, in webserver_logs_id (training system-log
# source since mix v2, so v19 / P13_lr4 / P12_lr4 saw it too: 0.52% of their tokens, 0.26% of mix v6), above the 1% rule
SEEN = {"loghub": ["OpenSSH"]}
INTS = "/data20/chandan.singh/models/ilogs-int-v3-{}/model.safetensors"


def sha(b):
    return hashlib.sha256(b).hexdigest()


def doc_items(H, docs):
    """[(source, text, item)] of frozen heldout_sets documents (read_docs checks each sha1)."""
    texts = H.read_docs(docs)
    order = [d for d in docs if "file" in d] + sorted([d for d in docs if "file" not in d], key=lambda d: (d["source"], d["shard"], d["row"]))
    # read_docs returns file docs in input order, then session docs grouped by (source, shard) sorted, rows sorted
    out = []
    for d, (s, t) in zip(order, texts):
        assert d["source"] == s
        it = {k: d[k] for k in ("file", "shard", "row", "sha1", "max_bytes") if k in d}
        out.append((Path(s).stem.replace(".py", "") if "file" in d else s, t, it))
    return out


def session_sample(H, D, root, source, split, cap, seed, exclude_sha1=()):
    """Seeded documents of a session source (not secret, >= MIN_TOK tokens, split if given) until cap minified bytes."""
    rows = []
    for name, d in H.shards(root, source):
        m = ~d["secret"] & (d["ntok"] >= H.MIN_TOK)
        if split is not None:
            m &= d["split"] == split
        rows += [(name, int(i), d[i]) for i in np.nonzero(m)[0] if int(d[i]["sha1"]) not in exclude_sha1]
    rng = np.random.default_rng([seed, 7])
    docs, tot = [], 0
    for k in rng.permutation(len(rows)):
        name, i, r = rows[k]
        docs.append(dict(source=source, shard=name, row=int(r["row"]), sha1=int(r["sha1"]), max_bytes=H.MAX_BYTES))
        tot += min(int(r["nbytes"]), H.MAX_BYTES)
        if tot >= cap:
            break
    return docs


def cmd_build(a):
    from ilogs_research.finetune import heldout_eval as H, data as D, prepare as P
    from ilogs_research.finetune import pairs as PP
    from ilogs_research.finetune.prepare_zip import zip_tokens
    from ilogs_research.finetune.splice import MARKER
    from ilogs.archive.gb import parse
    # disjointness from mix v6 (both runs' args)
    trained = set()
    for r in RUNS:
        ar = json.loads((Path(r) / "args.json").read_text())
        trained |= set(ar["sources"]) | set(ar.get("tokonly_sources") or [])
    assert not set(H.AGENT) & set(H.AGENT_TRAIN_V6) and not set(H.AGENT) & trained, set(H.AGENT) & trained
    assert not set(H.SYSLOG) & trained and "clp_hadoop_part1" not in trained and "researcharena" not in trained
    sets = json.loads(H.SETS.read_text())["sets"]
    items = {}  # domain -> source -> [(text, item)]
    for dom, key in (("agent", "heldout_agent"), ("syslog", "heldout_syslog"), ("fineweb_val", "fineweb_val"),
                     ("code_py", "heldout_code"), ("code_other", "heldout_code2"), ("json", "heldout_json")):
        for s, t, it in doc_items(H, sets[key]["docs"]):
            src = dom if dom == "fineweb_val" else s
            items.setdefault(dom, {}).setdefault(src, []).append((t, it))
    # ResearchArena blind cohort
    ram = json.loads((ROOT / "data/agent_logs/results/blind_ra_manifest.json").read_text())
    for agent in ("claudecode", "codex", "opencode"):
        used = 0
        for f in sorted(glob.glob(f"/data20/chandan.singh/data/blind_ra/{agent}/*.json")):
            if used >= RA_CAP:
                break
            t, sha1 = H.file_text(f, RA_CAP - used)
            used += len(t.encode())
            items.setdefault("ra_blind", {}).setdefault(agent, []).append((t, dict(file=f, raw_prefix_sha1=sha1)))
    # Loghub rate files + clp_hadoop_part1
    for sysn in json.loads(Path("/data20/chandan.singh/data/loghub/manifest.json").read_text())["systems"]:
        f = f"/data20/chandan.singh/data/loghub/rate/{sysn}_00.log"
        t, sha1 = H.file_text(f, LOGHUB_CAP)
        items.setdefault("loghub", {})[sysn] = [(t, dict(file=f, raw_prefix_sha1=sha1))]
    hd = session_sample(H, D, H.TOKONLY, "clp_hadoop_part1", None, HADOOP_CAP, 1)
    items["loghub"]["clp_hadoop_part1"] = [(t, it) for _, t, it in doc_items(H, hd)]
    # enwik8
    for k in range(4):
        f = f"/data20/chandan.singh/data/enwik8/enwik8_{k}.xml"
        t, sha1 = H.file_text(f, ENWIK_CAP)
        items.setdefault("enwik8", {}).setdefault("enwik8", []).append((t, dict(file=f, raw_prefix_sha1=sha1)))
    # FineWeb-2 validation rows (multiling_fw2b split 1), sha1 not in split 0 of multiling_fw2 / multiling_fw2b
    tr_sha = set()
    for s in ("multiling_fw2", "multiling_fw2b"):
        for _, d in H.shards(D.TOK_ROOT, s):
            tr_sha |= set(d["sha1"][d["split"] == 0].tolist())
    ml = session_sample(H, D, D.TOK_ROOT, "multiling_fw2b", 1, ML_CAP, 2, exclude_sha1=tr_sha)
    items["multiling"] = {"fw2b_val": [(t, it) for _, t, it in doc_items(H, ml)]}
    # events per source
    tok = P.tokenizer(TOKZ)
    grid = PP.PairDict(DICT)
    EV_DIR.mkdir(parents=True, exist_ok=True)
    man = dict(built=H.now(), dict=DICT, dict_sha256=grid.sha256, pipeline="minified text -> zip_tokens(S 8192, no dedup) -> "
               "gb_archive.parse(S 4096, 64, 192) -> marker B -> p4096_a1bg pack -> 4,096-event segments", seg=SEG,
               trained_sources_checked=len(trained), domains={})
    for dom in DOMAINS:
        man["domains"][dom] = {}
        for src, lst in items[dom].items():
            texts = [t for t, _ in lst]
            G = np.concatenate([np.asarray(zip_tokens(tok, t, 8192, 0, 0)[0], np.int64) for t in texts])
            keep, _ = parse(G.astype(np.int32), S, 64, 192)
            first = np.zeros(len(G), bool); first[1:] = keep[1:] & ~keep[:-1]
            pos = np.flatnonzero(keep)
            stream = np.insert(G[keep], np.flatnonzero(first[pos]), MARKER)
            ev, _ = grid.pack(stream)
            ev = np.asarray(ev, np.int64)
            f = EV_DIR / f"{dom}__{src}.npy"
            np.save(f, ev)
            man["domains"][dom][src] = dict(
                bytes=sum(len(t.encode("utf-8")) for t in texts), tokens=int(len(G)), residual_tokens=int(keep.sum()),
                events=int(len(ev)), segments=-(-len(ev) // SEG), events_file=str(f), events_sha256=sha(ev.tobytes()),
                items=[dict(it, text_sha256=sha(t.encode("utf-8")), bytes=len(t.encode("utf-8"))) for t, it in lst])
            print(dom, src, {k: man["domains"][dom][src][k] for k in ("bytes", "events", "segments")}, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    MAN.write_text(json.dumps(man, indent=1) + "\n")


def calibrated_steps(model_dir):
    """K / V int steps of the model as intv3_ref.build calibrates them (intfmt.calibrate); restores Q.Layer.forward."""
    import torch
    from ilogs_research.finetune import intfmt, qwen3 as Q
    from ilogs_research.finetune.intv2_tools import pow2_exp
    orig = Q.Layer.forward
    Q.Layer.forward = intfmt.layer_forward
    try:
        fm = Q.load(model_dir, 0, 0, torch.device("cuda"), attn="fa4")
        for i, layer in enumerate(fm.layers):
            layer._li = i
        cfg = json.loads((Path(model_dir) / "config.json").read_text())
        intfmt.calibrate(fm, torch.device("cuda"), cfg["eos_token_id"])
        stats = [dict(kc=float(s["kc"]), v=s["v"].double().cpu()) for s in intfmt.STATE["stats"]]
    finally:
        Q.Layer.forward = orig
    del fm
    torch.cuda.empty_cache()
    return [(int(pow2_exp(s["kc"])), pow2_exp(s["v"]).cpu()) for s in stats]


def int_file_steps(path):
    import torch
    from safetensors import safe_open
    from ilogs_research.finetune.intv2_tools import pow2_exp
    with safe_open(path, "pt") as f:
        stats = json.loads(f.metadata()["ilogs"])["stats"]
    return [(int(pow2_exp(s["kc"])), pow2_exp(torch.tensor(s["v"]))) for s in stats]


def install_grids(model, steps):
    """seed_code.fixed_kv_grids with the given (ek, ev) exponents per layer instead of a fixed int file."""
    import torch
    from ilogs_research.finetune import qwen3 as Q
    assert len(steps) == len(model.layers)
    st = [(2.0 ** ek, torch.pow(2.0, ev.float()).cuda()) for ek, ev in steps]
    orig, cur = Q.int_grid, [None]

    def grid(x, n=127, dims=None):
        i = cur[0]
        if i is None or dims not in (None, (0, 1)):
            return orig(x, n, dims)
        sk, sv = st[i]
        s = sk if dims is None else sv.reshape(1, 1, *sv.shape).to(x.device)
        d = x.detach().float()
        return (torch.round(d / s).clamp(-n, n) * s).to(x.dtype) + (x - x.detach())
    Q.int_grid = grid
    for i, layer in enumerate(model.layers):
        layer.register_forward_pre_hook(lambda mod, args, i=i: cur.__setitem__(0, i))


def cmd_score(a):
    import torch
    import quality_diag as QD
    from ilogs_research.finetune.splice import MARKER
    from ilogs_research.finetune import pairs as PP
    man = json.loads(MAN.read_text())
    segs = [g for g in a.seg if a.force or not out_file(a.name, g).exists()]
    if not segs:
        print(f"{a.name}: every --seg result exists (--force rescores)"); return
    t0 = time.time()
    steps = calibrated_steps(a.model)
    kv = dict(source="intfmt.calibrate on this model (as intv3_ref.build)", k_log2=[e for e, _ in steps],
              v_log2_range=[[int(v.min()), int(v.max())] for _, v in steps])
    tag = a.int_tag or a.name
    if Path(INTS.format(tag)).exists():
        fs = int_file_steps(INTS.format(tag))
        kv["int_file"] = INTS.format(tag)
        kv["matches_int_file"] = bool(all(e1 == e2 and torch.equal(v1.long(), v2.long()) for (e1, v1), (e2, v2) in zip(steps, fs)))
        kv["v_channels_differing"] = int(sum(int((v1.long() != v2.long()).sum()) for (_, v1), (_, v2) in zip(steps, fs)))
    print("kv steps", kv, flush=True)
    model, tok, pd, spec, cfg, _ = QD.load_model(SimpleNamespace(model=a.model, qat=None, master=None))
    assert pd.N == 0 or pd.sha256 == man["dict_sha256"]
    grid = PP.PairDict(DICT)
    install_grids(model, steps)
    eos = tok.eos_token_id
    for seg in segs:
        t1 = time.time()
        res = dict(model=a.model, name=a.name, qat=spec, layers=cfg["num_hidden_layers"], kv=kv, manifest_sha256=sha(MAN.read_bytes()),
                   seg_events=seg, packed=bool(pd.N), domains={},
                   cut="segments of seg_events pair events of the manifest; a model without token pairs codes the same segments "
                       "unpacked (original tokens), as quality_diag --cut ev")
        with torch.no_grad():
            for dom, srcs in man["domains"].items():
                dd = res["domains"][dom] = dict(sources={})
                for src, m in srcs.items():
                    ev = np.load(m["events_file"])
                    assert sha(ev.tobytes()) == m["events_sha256"], f"{dom}/{src}: events differ from the manifest"
                    bits = 0.0
                    for i in range(0, len(ev), seg):
                        e = ev[i:i + seg]
                        bits += float(QD.bits_of(model, e if pd.N else unpack(grid, e), eos).sum())
                    dd["sources"][src] = dict(bits=round(bits, 1), bytes=m["bytes"], bpb=round(bits / m["bytes"], 6),
                                              events=int((ev != MARKER).sum()))
                dd["bits"] = round(sum(v["bits"] for v in dd["sources"].values()), 1)
                dd["bytes"] = sum(v["bytes"] for v in dd["sources"].values())
                dd["bpb"] = round(dd["bits"] / dd["bytes"], 6)
                print(seg, dom, dd["bpb"], {s: v["bpb"] for s, v in dd["sources"].items()}, flush=True)
        res["seconds"] = round(time.time() - t1)
        out_file(a.name, seg).write_text(json.dumps(res, indent=1) + "\n")


def out_file(name, seg):
    """results/gen_panel/<name>.json at the default 4,096 events, <name>_ev<seg>.json otherwise."""
    return OUT / (f"{name}.json" if seg == SEG else f"{name}_ev{seg}.json")


def unpack(grid, e):
    """original tokens of a segment of pair events (pair id BASE + k -> its two tokens); markers and plain ids unchanged."""
    from ilogs_research.finetune import pairs as PP
    e = np.asarray(e, np.int64)
    isp = e >= PP.BASE
    out = np.repeat(e, 1 + isp.astype(np.int64))
    j = np.flatnonzero(isp) + np.arange(int(isp.sum()))  # output index of each pair's first token
    pr = grid.pairs[e[isp] - PP.BASE]
    out[j], out[j + 1] = pr[:, 0], pr[:, 1]
    return out


def pct(x, y):
    return 100 * (x / y - 1)


def cmd_table(a):
    sfx = "" if a.seg == SEG else f"_ev{a.seg}"
    R = {p.stem[:len(p.stem) - len(sfx)]: r for p in OUT.glob("*.json") if p.stem not in ("manifest", "table")
         for r in [json.loads(p.read_text())] if "domains" in r and "model" in r and r.get("seg_events", SEG) == a.seg}
    REF = a.ref
    bmap = dict(BASE, **LONG_BASE)
    for r in R.values():  # domain bpb without the SEEN sources
        for d, srcs in SEEN.items():
            dd = r["domains"][d]
            k = [v for s_, v in dd["sources"].items() if s_ not in srcs]
            dd["bpb_all_sources"] = dd["bpb"]
            dd["bpb"] = sum(v["bits"] for v in k) / sum(v["bytes"] for v in k)
    base = {k: R[v] for k, v in bmap.items() if v in R}
    la = OUT / "leak_audit_full.json"
    CLEAN = {(d, s_) for d, v in json.loads(la.read_text())["domains"].items() for s_, x in v["per_panel_source"].items()
             if x["share"] > 0.01} if la.exists() else set()
    tags = a.tags or sorted(t for t in R if t not in bmap.values())
    out = {}
    print("DEV data: this panel picks checkpoints (rule below); the frozen FINAL set is separate and not read here")
    print(f"Generalization panel at {a.seg} events per segment (bits per minified byte, % vs reference; negative = fewer bits). "
          f"FLAG: worse than {REF} by > {FLAG_PCT}%")
    print(f"domain bpb leaves out (seen in training, gen_panel_leak.py): {SEEN}")
    print("baselines: " + "  ".join(f"{k}={bmap[k]}" for k in base))
    print(f"{'domain':12s} " + " ".join(f"{k:>9s}" for k in base))
    for d in DOMAINS:
        print(f"{d:12s} " + " ".join(f"{b['domains'][d]['bpb']:9.4f}" for b in base.values()))
    for t in tags:
        r = R[t]
        refs = (["v20", "v19"] + (["P12_lr4"] if r.get("layers") == 12 else [])) if REF == "v20" else [REF] + [k for k in base if k != REF]
        row = dict(layers=r.get("layers"), bpb={d: r["domains"][d]["bpb"] for d in DOMAINS}, vs={}, flags=[])
        print(f"\n== {t} ({r.get('layers')}L) ==")
        print(f"{'domain':12s} {'bpb':>8s} " + " ".join(f"{'vs ' + x:>11s}" for x in refs))
        for x in refs:
            if x not in base:
                continue
            v = {d: pct(r["domains"][d]["bpb"], base[x]["domains"][d]["bpb"]) for d in DOMAINS}
            row["vs"][x] = dict(per_domain={d: round(y, 3) for d, y in v.items()}, macro=round(float(np.mean(list(v.values()))), 3),
                                worst=round(max(v.values()), 3), worst_domain=max(v, key=v.get),
                                per_source={d: {s: round(pct(r["domains"][d]["sources"][s]["bpb"], base[x]["domains"][d]["sources"][s]["bpb"]), 3)
                                                for s in r["domains"][d]["sources"]} for d in DOMAINS})
        row["flags"] = [d for d in DOMAINS if REF in row["vs"] and row["vs"][REF]["per_domain"][d] > FLAG_PCT]
        for d in DOMAINS:
            print(f"{d:12s} {row['bpb'][d]:8.4f} " + " ".join(f"{row['vs'][x]['per_domain'][d]:+10.2f}%" for x in refs if x in row["vs"])
                  + ("  FLAG" if d in row["flags"] else ""))
        for k in ("macro", "worst"):
            print(f"{k:12s} {'':8s} " + " ".join(f"{row['vs'][x][k]:+10.2f}%" for x in refs if x in row["vs"])
                  + (f"  ({', '.join(row['vs'][x]['worst_domain'] for x in refs if x in row['vs'])})" if k == "worst" else ""))
        if a.sources:
            for d in DOMAINS:
                ps = row["vs"].get(REF, {}).get("per_source", {}).get(d, {})
                if len(ps) > 1:
                    print(f"  {d} per source vs {REF}: " + " ".join(f"{s}={y:+.2f}%" for s, y in ps.items()))
        if CLEAN and REF in base:  # leak-clean view: panel sources with > 1% of windows found in training left out
            def cb(rr):
                o = {}
                for d in DOMAINS:
                    k = [v for s_, v in rr["domains"][d]["sources"].items() if (d, s_) not in CLEAN]
                    if k:
                        o[d] = sum(v["bits"] for v in k) / sum(v["bytes"] for v in k)
                return o
            xb, bb = cb(r), cb(base[REF])
            v = {d: pct(xb[d], bb[d]) for d in xb}
            row["clean_vs_ref"] = row["clean_vs_" + REF] = dict(per_domain={d: round(y, 3) for d, y in v.items()}, macro=round(float(np.mean(list(v.values()))), 3),
                                       worst=round(max(v.values()), 3), domains=len(v))
            print(f"{'clean macro':12s} {'':8s} {row['clean_vs_ref']['macro']:+10.2f}%  worst {row['clean_vs_ref']['worst']:+.2f}% "
                  f"over {len(v)} domains (leak audit: {len(CLEAN)} panel sources with > 1% shared windows left out)")
        out[t] = row
    rule = {}
    for run in (("v6_13l", "v6_12l") if a.seg == SEG else ()):  # checkpoint rule fixed in advance (ilogs-main, 2026-12-13): the last merge unless its DEV
        # macro (% vs v20) is worse than the 22.5K merge's by more than RULE_PP points; never chosen on Fig. 2a
        last, prev = out.get(run), out.get(f"{run}_step22500")
        if last and prev:
            dl, dp = last["vs"]["v20"]["macro"], prev["vs"]["v20"]["macro"]
            rule[run] = dict(last_macro=dl, step22500_macro=dp, pick=run if dl - dp <= RULE_PP else f"{run}_step22500")
            print(f"\ncheckpoint rule {run}: last macro {dl:+.2f}% vs 22.5K {dp:+.2f}% -> {rule[run]['pick']}")
    (OUT / f"table{sfx}.json").write_text(json.dumps(dict(label="DEV data", seg_events=a.seg, ref=REF, base={k: bmap[k] for k in base}, flag_pct=FLAG_PCT, checkpoint_rule=rule, rows=out), indent=1) + "\n")
    if a.fig2a and a.seg == SEG:  # in-distribution context: Fig. 2a (quality_diag score at 4K events, as v28q_table), below the held-out view
        print("\nIn-distribution context (quality_diag ev4096, Fig. 2a = geometric 3/4 PairLogs + 1/4 enwik8; % vs v20 = prn13_lr4, v19 = kvw16_B):")
        QS = ROOT / "data/benchmarks/results/quality_diag/score"
        def f2(t):
            b = {s: json.loads((QS / t / f"{s}_ev4096.json").read_text())["bpb"] for s in ("pairlogs", "enwik8") if (QS / t / f"{s}_ev4096.json").exists()}
            return (math.exp(0.75 * math.log(b["pairlogs"]) + 0.25 * math.log(b["enwik8"])), b) if len(b) == 2 else (None, b)
        r20, r19 = f2("prn13_lr4")[0], f2("kvw16_B")[0]
        for t in list(BASE.values()) + tags:
            x, b = f2(t)
            if x:
                print(f"  {t:24s} fig2a_bpb={x:.4f} ratio={8 / x:.3f} pairlogs={b['pairlogs']:.4f} enwik8={b['enwik8']:.4f}"
                      f"  vs v20 {pct(x, r20):+.2f}%  vs v19 {pct(x, r19):+.2f}%")
                if t in out:
                    out[t]["fig2a"] = dict(bpb=round(x, 6), vs_v20=round(pct(x, r20), 3), vs_v19=round(pct(x, r19), 3))
        (OUT / "table.json").write_text(json.dumps(dict(base=BASE, flag_pct=FLAG_PCT, rows=out), indent=1) + "\n")

def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    p = sub.add_parser("score")
    p.add_argument("--model", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--int-tag", default=None, help="tag of /data20/chandan.singh/models/ilogs-int-v3-<tag> to check the calibrated steps against")
    p.add_argument("--force", action="store_true")
    p.add_argument("--seg", type=int, nargs="+", default=[SEG], help="pair events per segment (default 4096; the long-window panel: 16384 32768)")
    p = sub.add_parser("table")
    p.add_argument("tags", nargs="*")
    p.add_argument("--sources", action="store_true")
    p.add_argument("--fig2a", action="store_true")
    p.add_argument("--seg", type=int, default=SEG, help="table of the results at this segment length")
    p.add_argument("--ref", default="v20", help="reference for %%, FLAGs and the clean macro (long-window panel: v18wc_long)")
    a = ap.parse_args()
    dict(build=cmd_build, score=cmd_score, table=cmd_table)[a.cmd](a)


if __name__ == "__main__":
    main()
