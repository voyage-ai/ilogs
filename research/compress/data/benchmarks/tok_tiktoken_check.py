"""Token-id identity check for ILOGS_TOK_TIKTOKEN (research/compress/ilogs_research/tok_tiktoken.py): the tiktoken Encoding vs the HF fast tokenizer
(normalizer removed, as on the zip path) on every distinct tok_seg segment of each set's first MB megabytes, and on
adversarial unicode (every code point class near the pre-tokenizer's \\s, \\p{L}, \\p{N}, newline and contraction rules, the
added tokens, field placeholders, random strings). Also checks the version's prep texts (after hoist and field extraction).
Run: .venv/bin/python data/benchmarks/tok_tiktoken_check.py [MB] [SET ...] -> data/benchmarks/results/prep/tiktoken_check.json
"""
import json, os, random, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "data/benchmarks")]
MB = float(sys.argv[1]) if len(sys.argv) > 1 else 64
SETS = sys.argv[2:] or ["rate_pairlogs", "rate_enwik8", "agenttrove", "swe_smith", "clp_logs", "heldout_agent", "heldout_syslog"]
_W = None


def _cmp(chunk):
    fast, enc = _W
    A = [e.ids for e in fast.encode_batch_fast(chunk, add_special_tokens=False)]
    bad = [s for s, a in zip(chunk, A) if a != enc.encode(s, allowed_special="all")]
    return len(chunk), bad


def compare(fast, enc, segs, procs=16):
    global _W
    import multiprocessing as mp
    segs = list(segs)
    ch = [segs[i:i + 2000] for i in range(0, len(segs), 2000)]
    _W = (fast, enc)
    with mp.get_context("fork").Pool(procs) as p:
        r = p.map(_cmp, ch)
    return sum(n for n, _ in r), [b for _, bs in r for b in bs]


def adversarial(tok):
    rnd = random.Random(0)
    cps = list(range(0, 0x250)) + list(range(0x0300, 0x0370)) + [0x85, 0xa0, 0x1680, 0x180e, 0x2000, 0x200a, 0x200b, 0x200c, 0x200d,
           0x2028, 0x2029, 0x202f, 0x205f, 0x2060, 0x3000, 0xfeff, 0x0660, 0x0669, 0x06f0, 0x0966, 0x2160, 0x2167, 0x00bd, 0x00b2, 0x2070,
           0x2460, 0x3007, 0xff10, 0x1d7ce, 0x1f600, 0x1f3fd, 0x1d518, 0x10ffff, 0xe000, 0xf8ff, 0xfffd, 0x0130, 0x0131, 0x01c5, 0x1e9e,
           0xfb01, 0x03a3, 0x0345, 0x4e00, 0xac00, 0x0e01, 0x0e31, 0x05d0, 0x0627, 0x064b]
    pieces = ["'s", "'S", "'ll", "'LL", "'Re", "'ve", "'m", "'d", "'t", "\r\n", "\n", "\r", " ", "  ", "\t", "x", "1", "a b", ".",
              "’s"] + list(tok.get_added_vocab())
    out = []
    for c in cps:
        ch = chr(c)
        out += [ch, " " + ch, ch + " ", ch * 3, "a" + ch + "b", "1" + ch + "2", ch + "\n", "\n" + ch, " " + ch + "\n\n ", ch + "'s"]
    for _ in range(200000):
        out.append("".join(rnd.choice(pieces) if rnd.random() < 0.5 else chr(rnd.choice(cps)) for _ in range(rnd.randint(1, 24))))
    return out


def main():
    from prep_prof import Tok, V
    from ilogs_research import tok_seg
    from ilogs_research import tok_tiktoken
    import gb_header_probe as G
    tk = Tok(V["model"]); fast = tk.tok._tokenizer
    enc = tok_tiktoken.build(fast)
    res = {}
    t0 = time.time()
    n, bad = compare(fast, enc, adversarial(tk.tok))
    res["adversarial"] = dict(segments=n, differ=len(bad), examples=[repr(b)[:80] for b in bad[:5]])
    print("adversarial", res["adversarial"], round(time.time() - t0, 1), flush=True)
    for s in SETS:
        t0 = time.time()
        docs = [d.decode("utf-8", "replace") for d in G.docs(s, int(MB * (1 << 20)))]
        segs = {x for d in docs for x in tok_seg.segments(d)}
        n, bad = compare(fast, enc, segs)
        res[s] = dict(mb=MB, docs=len(docs), segments=n, differ=len(bad), examples=[repr(b)[:80] for b in bad[:5]])
        print(s, res[s], round(time.time() - t0, 1), flush=True)
    for k, pk in (("rate_pairlogs_fields", "prep_pl64_fields.pkl"),):  # prep texts after hoist + fields (placeholders in)
        import pickle
        f = Path("/data20/chandan.singh/runs/pre") / pk
        if f.exists():
            segs = {x for d in pickle.load(open(f, "rb")) for x in tok_seg.segments(d)}
            n, bad = compare(fast, enc, segs)
            res[k] = dict(segments=n, differ=len(bad), examples=[repr(b)[:80] for b in bad[:5]])
            print(k, res[k], flush=True)
    od = ROOT / "data/benchmarks/results/prep"; od.mkdir(parents=True, exist_ok=True)
    json.dump(dict(version=os.environ.get("GB_VERSION", "default"), **res), open(od / "tiktoken_check.json", "w"), indent=1)


if __name__ == "__main__":
    main()
