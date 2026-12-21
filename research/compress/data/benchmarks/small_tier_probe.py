"""Small-input speed probe (2026-12-12, user: "tweaks that keep 1 GB speed/ratio the same but provide a substantial improvement at
the 1 MB / 10 MB size"; then "switch statements that trigger a different simpler algorithm for <=1 MB (and 1-10 MB)").

  fresh ROLE SET CFG : (1 GPU) one fresh process = one user call: ROLE zip (read the set, zip, write the archive to $TIER_DIR) or
                       unzip (read that archive, unzip, check against the set, write nothing big). Timers: interpreter start
                       (env TIER_T0 = launch time), each import, EngineCoder init split into tokenizer / integer engine / weights
                       sha / rest (monkeypatched timers), the call's phases (archive_stats / coder.stats: prep, GPU, steps, drain,
                       capture) and the end. -> results/small_tier/fresh_<role>_<set>_<cfg>_<job>_<pid>.json
  sweep CFG.. -- SET..: (1 GPU) one warm process: every config on every set, zip + unzip (rep 0 after a warm-up of the first
                       set), ratio, sha, round trip, GPU-phase seconds -> results/small_tier/sweep_<set>_<cfg>_<job>.json
Configs (CFGS below): "base" = the version's archive options; others force a size tier (gb_archive size_tiers) whose overrides
are listed in CFGS, plus decoder-side env (ILOGS_SMALL_ROWS) per config. Sets as data/benchmarks/small_hdr_probe.py.
Run: .venv/bin/python data/benchmarks/small_tier_probe.py fresh zip pl1m_0 base
"""
import hashlib, json, os, sys, time

T0 = float(os.environ.get("TIER_T0", time.time()))
_tl = time.time()
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data" / "benchmarks"))
OUT = ROOT / "data/benchmarks/results/small_tier"
VER = os.environ.get("TIER_VERSION", "ilogs-gpu-v19.9")
TDIR = Path(os.environ.get("TIER_DIR", "/data20/chandan.singh/runs/small_tier"))
BIG = 1 << 40
# name -> (archive overrides of a forced size tier, or None = the version's options as they are; decoder env)
CFGS = {
    "base": (None, {}),
    "base_old": (None, {"ILOGS_INIT_PAR": "0", "ILOGS_SMALL_REUSE": "0", "ILOGS_TOK_LIGHT": "0"}),  # v19.9 engine as committed (no init threads, no bucket reuse, transformers tokenizer)
    "s8k": ({"segment": 8192}, {}),  # tier path at the same segment (the version-5 bytes of base)
    "s4k": ({"segment": 4096}, {}), "s2k": ({"segment": 2048}, {}), "s1k": ({"segment": 1024}, {}), "s512": ({"segment": 512}, {}),
    "base_sr": (None, {"ILOGS_SMALL_ROWS": "1048576"}),
    "s4k_sr": ({"segment": 4096}, {"ILOGS_SMALL_ROWS": "1048576"}), "s2k_sr": ({"segment": 2048}, {"ILOGS_SMALL_ROWS": "1048576"}),
    "s1k_sr": ({"segment": 1024}, {"ILOGS_SMALL_ROWS": "1048576"}), "s512_sr": ({"segment": 512}, {"ILOGS_SMALL_ROWS": "1048576"}),
    "base_sr2k": (None, {"ILOGS_SMALL_ROWS": "2048"}), "s2k_sr2k": ({"segment": 2048}, {"ILOGS_SMALL_ROWS": "2048"}),
    "s1k_sr4k": ({"segment": 1024}, {"ILOGS_SMALL_ROWS": "4096"}), "s2k_sr4k": ({"segment": 2048}, {"ILOGS_SMALL_ROWS": "4096"}),
    "vf": ({"vfull_max_tokens": BIG}, {}), "s2k_vf": ({"segment": 2048, "vfull_max_tokens": BIG}, {}),
    "nopairs": ({"pairs": None}, {}), "nofields": ({"fields": None}, {}), "nocopies": ({"m_far": 1 << 20, "m_near": 1 << 20}, {}),
    "s2k_nopairs": ({"segment": 2048, "pairs": None}, {}), "s1k_nopairs": ({"segment": 1024, "pairs": None}, {}),
    # v19.10 candidates (real size tiers): n = ratio-neutral pick at 1 MB (2K + full vocabulary) and the J pick at 10 MB (4K);
    # f = the J pick at both (512 at 1 MB)
    "v1910n": ([(1 << 20, {"segment": 2048, "vfull_max_tokens": BIG}), (16 << 20, {"segment": 4096})], {}),
    "v1910f": ([(1 << 20, {"segment": 512}), (16 << 20, {"segment": 4096})], {}),
    "s16k": ({"segment": 16384}, {}), "s8k_vf": ({"segment": 8192, "vfull_max_tokens": BIG}, {}),
    "s16k_vf": ({"segment": 16384, "vfull_max_tokens": BIG}, {}),
    # v20 middle tiers (2026-12-13): n = ratio-neutral (8K + full vocabulary up to 4 MiB), f = J pick (2K + full vocab to 4 MiB,
    # 4K to 32 MiB); both keep v20's <= 1 MiB tier (2K + full vocabulary)
    "v201n": ([(1 << 20, {"segment": 2048, "vfull_max_tokens": BIG}), (4 << 20, {"segment": 8192, "vfull_max_tokens": BIG})], {}),
    "v201f": ([(1 << 20, {"segment": 2048, "vfull_max_tokens": BIG}), (4 << 20, {"segment": 2048, "vfull_max_tokens": BIG}),
               (32 << 20, {"segment": 4096})], {}),
    "s4k_vf": ({"segment": 4096, "vfull_max_tokens": BIG}, {}), "s1k_vf": ({"segment": 1024, "vfull_max_tokens": BIG}, {}),
    "s512_vf": ({"segment": 512, "vfull_max_tokens": BIG}, {}),
    "s2k_vf_nopairs": ({"segment": 2048, "vfull_max_tokens": BIG, "pairs": None}, {}),
    "s1k_vf_nopairs": ({"segment": 1024, "vfull_max_tokens": BIG, "pairs": None}, {}),
    "s2k_vf_nofields": ({"segment": 2048, "vfull_max_tokens": BIG, "fields": None}, {}),
    "s2k_vf_nocopies": ({"segment": 2048, "vfull_max_tokens": BIG, "m_far": 1 << 20, "m_near": 1 << 20}, {}),
}
AR_KEYS = ("vmask_min_tokens", "vmask_max_frac", "vpack", "pairs", "fields", "copy_dp_on", "m_far", "m_near", "marker", "vmask",
           "vfull_max_tokens", "compact_max_bytes", "fmt", "size_tiers", "nmix")


def archive_opts(cfg):
    from ilogs_research import versions
    V = versions.VERSIONS[VER]
    AR = {k: v for k, v in V["archive"].items() if k in AR_KEYS}
    ov = CFGS[cfg][0]
    if isinstance(ov, list):  # real size tiers [(max input bytes, overrides), ..]
        AR["size_tiers"] = ov
    elif ov is not None:
        AR["size_tiers"] = [(BIG, dict(ov))]
    return V, AR


def texts(name):
    """small_hdr_probe sets, plus exact-size cuts (report 01c Sec. 5 protocol): pl1e6 / e81e6 / pl1e7 / e81e7 = the first
    1,000,000 / 10,000,000 bytes of rate_pairlogs / rate_enwik8 as one input (cut back to a UTF-8 character boundary, then
    newlines up to the exact size)"""
    import small_hdr_probe as SH
    import re
    if re.fullmatch(r"\d+e\d", name[2:]):  # e.g. pl2e6 = 2,000,000 bytes, e832e6 = 32,000,000
        import gb_header_probe as GH
        n = int(float(name[2:]))
        b = b"".join(GH.docs(f"rate_{SH.PART[name[:2]]}", n + (1 << 20)))[:n]
        t = b.decode("utf-8", "ignore")
        t += "\n" * (n - len(t.encode("utf-8", "surrogateescape")))
        assert len(t.encode("utf-8", "surrogateescape")) == n
        return [t]
    return SH.texts(name)


def _timed(mod, attr, acc, key):
    f = getattr(mod, attr)

    def w(*a, **k):
        t = time.time()
        try:
            return f(*a, **k)
        finally:
            acc[key] = acc.get(key, 0.0) + time.time() - t
    setattr(mod, attr, w)


def fresh(role, name, cfg):
    for k, v in CFGS[cfg][1].items():  # decoder / engine env first: module constants read at import
        os.environ[k] = v
    imp = {"python_start": round(_tl - T0, 3)}
    for m in ("numpy", "torch", "triton", "ilogs.engine.coder", "ilogs.archive.gb", "ilogs_research.versions"):  # (transformers: in EngineCoder)
        t = time.time(); __import__(m); imp[m] = round(time.time() - t, 3)
    import torch
    from ilogs.archive import gb as gb_archive
    from ilogs.engine import intv3 as engine_intv3
    from ilogs.engine import intv2_coder as engine_intv2_coder
    from ilogs.engine.coder import EngineCoder
    ini = {}
    _timed(engine_intv3.IntV3Engine, "__init__", ini, "int_engine")
    _timed(engine_intv2_coder, "install_fused", ini, "install_fused")
    V, AR = archive_opts(cfg)
    t = time.time()
    c = EngineCoder(V["model"], **V["coder"])
    torch.cuda.synchronize(); ini["total"] = time.time() - t
    ini = {k: round(v, 3) for k, v in ini.items()}
    ini.update(getattr(c, "init_times", {}))  # tok_s / sha_s (threads, ILOGS_INIT_PAR) or inline; tok_wait_s / sha_wait_s: main thread waits
    d = TDIR / cfg; d.mkdir(parents=True, exist_ok=True)
    f = d / f"{name}.ilgb"
    t = time.time(); x = texts(name); t_read = time.time() - t
    nb = sum(len(s.encode("utf-8", "surrogateescape")) for s in x)
    res = dict(version=VER, role=role, set=name, cfg=cfg, job=os.environ.get("SLURM_JOB_ID"), host=os.uname().nodename,
               triton_cache=os.environ.get("TRITON_CACHE_DIR"), cold=os.environ.get("TIER_COLD") == "1", imports=imp, init=ini,
               read_s=round(t_read, 3), bytes=nb)
    torch.cuda.synchronize(); t = time.time()
    if role == "zip":
        a = gb_archive.compress_archive(c, x, **AR)
        torch.cuda.synchronize(); res["call_s"] = round(time.time() - t, 3)
        t = time.time(); f.write_bytes(a); res["write_s"] = round(time.time() - t, 3)
        st = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in c.archive_stats.items() if not isinstance(v, (dict, list))}
        res.update(out_bytes=len(a), ratio=nb / len(a), sha=hashlib.sha256(a).hexdigest()[:16], stats=st,
                   zip_gpu_s=c.stats.get("zip_gpu_s"))
    else:
        a = f.read_bytes()
        y = gb_archive.decompress_archive(c, a)
        torch.cuda.synchronize(); res["call_s"] = round(time.time() - t, 3)
        t = time.time(); ok = y == x; res["check_s"] = round(time.time() - t, 3)
        res.update(out_bytes=len(a), ratio=nb / len(a), sha=hashlib.sha256(a).hexdigest()[:16], roundtrip=ok,
                   stats={k: (round(v, 4) if isinstance(v, float) else v) for k, v in c.stats.items() if not isinstance(v, (dict, list))})
    res["end_to_end_s"] = round(time.time() - T0, 3)
    print(json.dumps(res), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = "cold" if res["cold"] else "warm"
    (OUT / f"fresh_{role}_{tag}_{name}_{cfg}_{res['job']}_{os.getpid()}.json").write_text(json.dumps(res, indent=1))


def sweep(cfgs, sets):
    import torch
    from ilogs.archive import gb as gb_archive
    from ilogs_research import versions
    from ilogs.engine.coder import EngineCoder
    V = versions.VERSIONS[VER]
    c = EngineCoder(V["model"], **V["coder"])
    job = os.environ.get("SLURM_JOB_ID")
    X = {s: texts(s) for s in sets}

    def one(cfg, s):
        for k in ("ILOGS_SMALL_ROWS",):
            os.environ.pop(k, None)
        env = CFGS[cfg][1]
        c.small_rows = int(env.get("ILOGS_SMALL_ROWS", 0))
        _, AR = archive_opts(cfg)
        x = X[s]
        nb = sum(len(t.encode("utf-8", "surrogateescape")) for t in x)
        torch.cuda.synchronize(); t = time.time()
        a = gb_archive.compress_archive(c, x, **AR)
        torch.cuda.synchronize(); z = time.time() - t
        zst = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in c.archive_stats.items() if not isinstance(v, (dict, list))}
        zg = c.stats.get("zip_gpu_s")
        t = time.time(); y = gb_archive.decompress_archive(c, a); torch.cuda.synchronize(); u = time.time() - t
        ust = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in c.stats.items() if not isinstance(v, (dict, list))}
        return dict(set=s, cfg=cfg, job=job, bytes=nb, out_bytes=len(a), ratio=nb / len(a), zip_s=round(z, 3), unzip_s=round(u, 3),
                    roundtrip=y == x, sha=hashlib.sha256(a).hexdigest()[:16], zip_gpu_s=zg, zstats=zst, ustats=ust)

    for cfg in cfgs:  # warm-up: every config once on the first set (JIT, tokenizer tables), not recorded
        r = one(cfg, sets[0]); print("warm", cfg, sets[0], r["zip_s"], r["unzip_s"], r["roundtrip"], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    for s in sets:
        for cfg in cfgs:
            r = one(cfg, s)
            print(json.dumps({k: v for k, v in r.items() if k not in ("zstats", "ustats")}), flush=True)
            (OUT / f"sweep_{s}_{cfg}_{job}.json").write_text(json.dumps(r, indent=1))


def eexit(sets, nseg=4, T=2048, D=7):
    """Self-speculative early exit, offline estimate (int replay, research/compress/ilogs_research/finetune/intv3_ref.IntV3 reference forward): the residual
    after layer k through the model's own final norm + head (no trained exit head) gives argmax drafts; on the set's coded token
    stream (tokenized, minified as Table 1; no pairs or copies) per k: top-1 accuracy, and a chain decode simulation (each step takes
    1 + the drafts accepted, at most D; a draft at depth j is the k-exit argmax given the true prefix, as accepted drafts equal the
    true tokens) -> steps per token vs 1 token per step. k = 14 (the full model) is the bound for any draft model of this head."""
    import numpy as np, torch
    from ilogs_research import versions
    from ilogs.engine import intv3_ref as R3
    from transformers import AutoTokenizer
    V = versions.VERSIONS[VER]
    dev = torch.device("cuda")
    m = R3.IntV3(V["coder"]["int_model"], dev)
    R3.sha = lambda x: x.clone()  # forward(per_layer=[]) then keeps each layer's residual
    tok = AutoTokenizer.from_pretrained(V["model"])
    eos = tok.convert_tokens_to_ids("<|endoftext|>")
    out = {}
    for s in sets:
        ids = np.array(tok(texts(s)[0], add_special_tokens=False)["input_ids"], np.int64)
        st = np.linspace(0, len(ids) - T - 1, nseg).astype(int)
        hit = {}
        for a in st:
            seg = torch.from_numpy(np.concatenate([[eos], ids[a:a + T]])).to(dev)
            L = []
            with torch.no_grad():
                m.forward(seg[None, :T], per_layer=L)
                for k, x in enumerate(L, 1):
                    p = torch.cat([m.logits(x[0][c:c + 512]).argmax(1) for c in range(0, T, 512)])
                    hit.setdefault(k, []).append((p == seg[1:T + 1]).cpu().numpy())
            del L
        res = {}
        for k, hs in hit.items():
            acc = float(np.mean(np.concatenate(hs)))
            steps = toks = 0
            for h in hs:
                pos = 0
                while pos < len(h):
                    r = 0
                    while r < D and pos + r < len(h) and h[pos + r]:
                        r += 1
                    pos += r + 1; steps += 1
                toks += len(h)
            res[k] = dict(top1=round(acc, 4), tokens_per_step=round(toks / steps, 4))
        out[s] = dict(tokens=int(nseg * T), segments=nseg, T=T, D=D, by_layer=res)
        print(s, json.dumps(res), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"eexit_{os.environ.get('SLURM_JOB_ID')}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "eexit":
        eexit(sys.argv[2:]); sys.exit()
    if sys.argv[1] == "fresh":
        fresh(*sys.argv[2:5])
    else:
        a = sys.argv[2:]
        i = a.index("--")
        sweep(a[:i], a[i + 1:])
