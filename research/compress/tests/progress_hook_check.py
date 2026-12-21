"""EngineCoder.progress check (needs one GPU, so not in the default pytest run):
    .venv/bin/python -P tests/progress_hook_check.py [CODER ...]   (default: ilogs.api.DEFAULT_CODER)

With progress= set, ilogs.api.compress / decompress must give the same archive and round trip as without it; the engine
hook (EngineCoder.progress, which the API sets around each model frame) must fire in zip and unzip, starting at done 0 and
ending at done == total; the API's byte progress must never go backwards and must end at the input size.
Inputs: pairlogs 0.5 MiB, 4 MB and enwik8 10 MiB (each size tier). Prints one JSON line per (coder, input).
"""
import hashlib, json, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "benchmarks"))
from ilogs import api  # noqa: E402

ENG = []  # (done, total) as the engine reported them
_set = api._set_hook


def _spy(coder, fn):
    _set(coder, None if fn is None else (lambda d, t: (ENG.append((d, t)), fn(d, t))))


api._set_hook = _spy
import gb_header_probe as G  # noqa: E402


def cut(docs, n):
    b = b"".join(docs)
    return b[:n]


def main():
    coders = sys.argv[1:] or [api.DEFAULT_CODER]
    pls = [d if isinstance(d, bytes) else d.encode() for d in G.docs("t1_pairlogs", 10_000_000)]
    ens = [d if isinstance(d, bytes) else d.encode() for d in G.docs("t1_enwik8", 12_000_000)]
    cases = [("pairlogs 0.5 MiB", cut(pls, 1 << 19)), ("pairlogs 4 MB", cut(pls, 4_000_000)), ("enwik8 10 MiB", cut(ens, 10 << 20))]
    ok = True
    for name in coders:
        for label, data in cases:
            a = api.compress(data, coder=name)
            ev = {}
            for k in ("zip", "unzip"):
                ENG.clear(); byt = []
                if k == "zip":
                    b = api.compress(data, coder=name, progress=lambda d, t: byt.append(d))
                else:
                    out = api.decompress(b, progress=lambda d, t: byt.append(d))
                ev[k] = dict(engine_calls=len(ENG), engine_first=ENG[0] if ENG else None, engine_last=ENG[-1] if ENG else None,
                             api_calls=len(byt), api_monotone=all(x <= y for x, y in zip(byt, byt[1:])), api_last=byt[-1] if byt else None)
                ok &= bool(ENG) and ENG[0][0] == 0 and ENG[-1][0] == ENG[-1][1] and ev[k]["api_monotone"] and byt[-1] == len(data)
            res = dict(coder=name, input=label, bytes=len(data), same=a == b, exact=out == data,
                       sha=hashlib.sha256(b).hexdigest()[:16], **ev)
            ok &= res["same"] and res["exact"]
            print(json.dumps(res), flush=True)
    print("PROGRESS OK" if ok else "PROGRESS FAIL", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
