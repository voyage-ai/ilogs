"""CPU check of ilogs/archive/copy_dp.py with a stand-in coder whose segment bounds depend only on the segment's events and markers:
every reused or rescored segment must equal a fresh scoring of the final parse, and copies + events must give back G."""
import numpy as np

from ilogs.archive import copy_dp as C
from ilogs.archive import gb as A
from ilogs.archive import pairs as P
from ilogs.engine.coder import EngineCoder


class Fake:
    segment, hoist, frame2, n3, marker = 64, 0, True, 0.0, 10 ** 6
    zip_rows = 16384  # EngineCoder default (copy_dp sizes its score groups by it)
    fp = b"12345678"
    eng = None
    _mk_cuts = EngineCoder._mk_cuts

    def __init__(self):
        self.stats = {}

    def _zip_bounds_mk(self, segs, segm):
        out = []
        for s, m in zip(segs, segm):
            q = np.insert(np.asarray(s, np.int64), m, self.marker)
            prev = np.concatenate([[7], q[:-1]])
            w = 1 + ((q * 31 + prev * 17) % 1000)  # context-dependent width
            w = w[q != self.marker]
            lo = np.zeros(len(w), np.int64); hi = (1 << 30) // w
            out.append((lo, hi))
        return out


def make(rng):
    base = rng.integers(0, 300, 4000).astype(np.int32)
    parts = [base]
    for _ in range(30):
        a = rng.integers(0, 3500); parts.append(base[a:a + rng.integers(3, 120)]); parts.append(rng.integers(0, 300, rng.integers(1, 40)).astype(np.int32))
    G = np.concatenate(parts).astype(np.int32)
    cut = np.sort(rng.choice(np.arange(1, len(G)), 5, replace=False))
    offs = np.concatenate([[0], cut, [len(G)]]).astype(np.int64)
    return G, offs


def check(use_pairs, seed):
    rng = np.random.default_rng(seed)
    G, offs = make(rng)
    coder = Fake()
    keep, copies = A.parse(G, coder.segment, 48, 128)
    mk = A.markers(keep, offs)
    pr, prec = None, b""
    res = [G[offs[k]:offs[k + 1]][keep[offs[k]:offs[k + 1]]].astype(np.int64) for k in range(len(offs) - 1)]
    if use_pairs:
        R = G[keep].astype(np.int64)
        pr = np.stack([rng.integers(0, 300, 400), rng.integers(0, 300, 400)], 1).astype(np.int32)
        P_find = P.find_shared
        evs, emk, ecuts, _, _, _, _ = None, None, None, None, None, None, None
        # zip_side with seg="events" and a fixed dictionary (mode 2 = archive dictionary in the record)
        orig = P.resolve
        P.resolve = lambda opt, eng, R, ok: (pr, 2)
        try:
            evs, emk, ecuts, pr2, rule, prec, _ = P.zip_side(coder, dict(seg="events", rule="file"), res, mk, [len(r) for r in res])
        finally:
            P.resolve = orig
        res, mk = list(evs), emk
    present = None
    if use_pairs:
        present = np.zeros(P.BASE + len(pr), bool); present[np.concatenate(res)] = True
    C.FRAC, C.MIN_GAIN = 1.0, 0.0
    st = {}
    out = C.run(coder, G, offs, keep, copies, res, mk, pr, prec, present, None, st)
    print(use_pairs, seed, {k: v for k, v in st.items() if k.startswith("dp_")})
    if not out["changed"]:
        return
    cp2, keep2 = out["copies"], out["keep"]
    A.dedup_mod.check_copies(cp2, len(G))
    assert out["cb"] == A.dedup_mod.encode_copies_cols(cp2) and C.encode_cols(copies) == A.dedup_mod.encode_copies_cols(copies)
    assert (A._keep_from(cp2, len(G)) == keep2).all()
    # decoder view: markers from the copy list, pair counts from the record
    mk_tok = A.markers(keep2, offs)
    if use_pairs:
        _, _, _, mkp = P.decode_record(out["prec"])
        mk_dec = P.unzip_mk(mk_tok, mkp)
    else:
        mk_dec = mk_tok
    p3 = out["parse"]
    for a, b in zip(mk_dec, p3.mk):
        assert np.array_equal(np.asarray(a), np.asarray(b))
    ev = [P.expand(e, pr) if use_pairs else np.asarray(e, np.int32) for e in p3.evs]
    R = np.concatenate(ev).astype(np.int32)
    assert (A.expand(R, cp2, len(G)) == G).all()
    # bodies: heads + one piece per segment, each equal to a fresh scoring of that segment
    heads = C._heads(coder, p3.evs, None)
    fresh, _, _ = C._score(coder, p3.segs, p3.segm)
    want = [bytearray(h) for h in heads]
    for i, pc in zip(p3.owner, fresh):
        want[i] += pc
    assert [bytes(w) for w in want] == out["bodies"]
    for s_, m_ in zip(p3.segs, p3.segm):
        assert len(s_) + len(m_) <= coder.segment and len(s_) > 0
    print("ok")


def test_copy_dp_cpu():
    for s in range(4):
        check(False, s)
        check(True, s)


if __name__ == "__main__":
    test_copy_dp_cpu()
