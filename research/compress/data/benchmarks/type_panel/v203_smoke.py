"""v20.3 smoke (one H100): self-test archive hashes of ilogs-gpu-v20.3 and ilogs-gpu-v20.2 (api._selftest's variants: each size
tier forced, then the default path), and a few DEV panel files through ilogs.api with v20.3 (round trip, same sha twice, the
mixture probe's decision). Prints JSON lines; writes data/benchmarks/results/type_panel/v203_smoke.json.

    v203_smoke.py FILE [FILE ...]     # panel-relative paths, e.g. repetitive/one_line.txt
"""
import hashlib, json, os, sys, time
from pathlib import Path

ROOT = Path(__file__).absolute().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
RES = ROOT / "data/benchmarks/results/type_panel"


def main():
    from ilogs import api
    from ilogs.archive import gb as gb_archive
    out = dict(selftest={}, files={}, job=os.environ.get("SLURM_JOB_ID"), host=os.uname().nodename)
    for name in ([] if os.environ.get("SMOKE_NOST") == "1" else ["ilogs-gpu-v20.2", "ilogs-gpu-v20.3"]):
        coder, opts = api._coder(name)
        text = api._selftest_text()
        base = {k: v for k, v in opts.items() if k != "size_tiers"}
        variants = [dict(base, size_tiers=[(1 << 62, t)]) for _, t in sorted(opts.get("size_tiers") or [], key=lambda x: x[0])]
        variants.append(base)
        got, probes = [], []
        for o in variants:
            blob = gb_archive.compress_archive(coder, [text], **o)
            probes.append(coder.stats.get("nmix_probe") if o.get("nmix_probe") else None)
            (back,) = gb_archive.decompress_archive(coder, blob)
            got.append(hashlib.sha256(blob).hexdigest()[:16] if back == text else "ROUNDTRIP-FAIL")
        out["selftest"][name] = dict(identity=api._identity(name), shas=got, probes=probes, stored=api.SELFTEST.get(name))
        print(json.dumps({name: out["selftest"][name]}), flush=True)
        del coder  # api holds one coder per process: drop this reference so the next load can free it
    man = json.loads((RES / "dev_manifest.json").read_text())
    root = Path(man["root"])
    for f in sys.argv[1:]:
        data = (root / f).read_bytes()
        r = {}
        for i, name in enumerate(os.environ.get("SMOKE_ORDER", "ilogs-gpu-v20.3 ilogs-gpu-v20.2").split()):
            t = time.time(); a = api.compress(data, coder=name); z = time.time() - t
            st = api._cur[1].stats.get("nmix_probe") if name.endswith("v20.3") else None
            a2 = api.compress(data, coder=name)
            us = []
            for _ in range(2):
                t = time.time(); ok = api.decompress(a) == data; us.append(round(time.time() - t, 2))
            r[f"{i}:{name}"] = dict(bytes=len(a), sha=hashlib.sha256(a[6:]).hexdigest()[:16], zip_s=round(z, 2), unzip_s=us, exact=ok, same_sha_twice=a == a2, probe=st)
        out["files"][f] = dict(n=len(data), **r)
        print(json.dumps({f: out["files"][f]}), flush=True)
    (RES / "v203_smoke.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
