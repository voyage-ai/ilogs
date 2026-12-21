"""Per-KV-head windows (engine head_windows) against the co-design arm of data/benchmarks/codesign_heads.py / codesign_head_zip.py:
the same 96 MB set, the same archive fingerprint, so the archive sha256 must equal results/fk/codesign_head_zip.json "learned4".
  table  print the ILOGS_HEAD_WINDOWS string of the co-design rule for VERSION's windows (locals 64 -> 53, 128 -> 117; long
         layers: the 4 best-ranked KV heads keep the window, the others get 512 -> 117, 1024 -> 181)
  check  zip + unzip the set with that table, compare the sha, time both
Run: .venv/bin/python data/benchmarks/fk_headwin.py table|check [VERSION]"""
import hashlib, json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "data/benchmarks"
sys.path[:0] = [str(ROOT), str(BENCH)]
LOCALS, SHORT, KEEP = {64: 53, 128: 117}, {512: 117, 1024: 181}, 4


def table(windows, ranks, nkv=8, sinks=4):
    out = []
    for li, w in enumerate(windows):
        if w in LOCALS:
            out += [[li, h, LOCALS[w], sinks] for h in range(nkv)]
        elif w in SHORT:
            keep = ranks[str(w)][:KEEP]
            out += [[li, h, SHORT[w], sinks] for h in range(nkv) if h not in keep]
    return out


if __name__ == "__main__":
    from ilogs_research import versions
    mode = sys.argv[1]
    ver = sys.argv[2] if len(sys.argv) > 2 else "ilogs-gpu-v18.5-short-window-model"
    ranks = json.loads((BENCH / "results/fk/codesign_routes.json").read_text())["ranked"]
    v = versions.VERSIONS[ver]
    cfg = json.load(open(Path(v["model"]) / "config.json"))
    from ilogs.engine.qwen3 import layer_windows
    win, ns = layer_windows(cfg, v["coder"].get("windows"))
    tab = table(win, ranks, sinks=ns)
    if mode == "table":
        print(";".join(",".join(map(str, e)) for e in tab))
        sys.exit(0)
    import torch
    from codesign_tiles import dataset, MASKS
    from ilogs.archive import gb as gb_archive
    from ilogs.engine.coder import EngineCoder
    ref = json.loads((BENCH / "results/fk/codesign_head_zip.json").read_text())["arms"]
    texts, info = dataset()
    A = dict(v["archive"]); A.pop("gains", None)
    res = {}
    only = sys.argv[3] if len(sys.argv) > 3 else None  # one arm per process (two coders do not fit one GPU)
    for arm, hw in (("native", None), ("learned4", tab)):
        if only and arm != only:
            continue
        c = EngineCoder(v["model"], **dict(v["coder"], **({"head_windows": hw} if hw else {})))
        if hw:  # the co-design arm's fingerprint (codesign_heads.py), so the archives can be compared byte for byte
            native_fp = hashlib.sha256(repr(sorted((k, v_) for k, v_ in c.config.items() if k != "head_windows")).encode()).digest()[:8]
            c.fp = hashlib.sha256(native_fp + repr((MASKS["locals"], SHORT, ranks, 4)).encode()).digest()[:8]
        warm = ["preflight of the same attention mask " * 260]
        assert c.decompress_many(c.compress_many(warm)) == warm
        t = time.time(); a = gb_archive.compress_archive(c, texts, **A); torch.cuda.synchronize(); z = time.time() - t
        sha = hashlib.sha256(a).hexdigest()
        t = time.time(); y = gb_archive.decompress_archive(c, a); torch.cuda.synchronize(); u = time.time() - t
        st = c.stats
        res[arm] = dict(sha256=sha, same_as_codesign=sha == ref[arm]["sha256"], ratio=info["bytes"] / len(a), roundtrip=y == texts,
                        zip_s=round(z, 1), zip_gpu_s=round(c.archive_stats["zip_gpu_s"], 1), unzip_s=round(u, 1), slots=c.slots,
                        steady_tok_s=round(st["steady_tokens"] / st["steady_s"]), groups=[None if g is None else [(w, h.tolist()) for w, h in g] for g in c.eng.hgroups])
        print("FKHW", arm, {k: v_ for k, v_ in res[arm].items() if k not in ("fp", "groups",)}, flush=True)
    (BENCH / f"results/fk/headwin_check{'_' + only if only else ''}.json").write_text(json.dumps(dict(version=ver, input=info, table=tab, arms=res), indent=1) + "\n")
    assert all(r["roundtrip"] and r["same_as_codesign"] for r in res.values()), "sha or round trip mismatch"
