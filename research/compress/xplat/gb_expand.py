"""Copy expansion of the v15 GB archive (mirror of ilogs/gb_archive.py expand, main 9fec25c) for the Mac decoder: after
the residual segments of every input are decoded (iv2_unzip.decode_spec, unchanged), the whole archive's token stream G is
rebuilt from the residual tokens and the copy list (target i, source j < i, length L; targets in order), then split by the
stored per-input token counts. numpy only, no ilogs import. Only the expansion is mirrored: the GB header may still change.

    python xplat/gb_expand.py --test [--main <ilogs checkout>]     # random copy lists, equal to main's expand
"""
import os

import numpy as np


def expand(res, copies, total):
    """G int32 [total] from the residual tokens res and copies int64 [k, 3] (i, j, L)."""
    res = np.asarray(res, dtype=np.int32)
    out = np.empty(total, dtype=np.int32)
    o = p = 0
    for i, j, L in np.asarray(copies, dtype=np.int64).reshape(-1, 3).tolist():
        need = i - o
        if need < 0 or p + need > len(res) or not 0 <= j < i or i + L > total:
            raise ValueError("bad GB copy")
        out[o:i] = res[p:p + need]; p += need
        if j + L <= i:
            out[i:i + L] = out[j:j + L]
        else:                                    # the source overlaps the target: in steps of the distance
            d = i - j
            for q in range(0, L, d):
                n = min(d, L - q)
                out[i + q:i + q + n] = out[j + q:j + q + n]
        o = i + L
    if total - o != len(res) - p:
        raise ValueError("GB residual length mismatch")
    out[o:] = res[p:]
    return out


AMAGIC = b"ILGB"


def _varint(data, pos):
    v = sh = 0
    while True:
        b = data[pos]; pos += 1
        v |= (b & 0x7F) << sh; sh += 7
        if b < 0x80:
            return v, pos


def gains_deserialize(blob):
    """ilogs/finetune/archive_gains.py deserialize (blob version 1), without torch: b"IG" | 1 | layers | raw LZMA2 of, per name in
    l{i}.G1, G2, Gq, Gk (i < layers), Gf order: shift u8 (255 = all zero) | wide u8 (0 int8, 1 int16, 2 int32) | count u32 | values;
    delta = value << shift. -> {name: int32 array} of the nonzero tensors."""
    import lzma, struct
    assert blob[:2] == b"IG" and blob[2] == 1, "not an archive-gains blob (version 1)"
    L = blob[3]
    body = lzma.decompress(blob[4:], format=lzma.FORMAT_RAW, filters=[{"id": lzma.FILTER_LZMA2, "preset": 9 | lzma.PRESET_EXTREME}])
    names = [f"l{i}.{k}" for i in range(L) for k in ("G1", "G2", "Gq", "Gk")] + ["Gf"]
    out, o = {}, 0
    for n in names:
        sh = body[o]; o += 1
        if sh == 255:
            continue
        wide, cnt = body[o], struct.unpack_from("<I", body, o + 1)[0]; o += 5
        dt = np.dtype(("i1", "<i2", "<i4")[wide])
        out[n] = (np.frombuffer(body, dt, cnt, o).astype(np.int64) << sh).astype(np.int32); o += cnt * dt.itemsize
    assert o == len(body)
    return out


def apply_gains(m, deltas, sign=1, gmax=(1 << 15) - 1):
    """Add (sign 1) or remove (-1) per-archive norm-gain deltas in place on a loaded xplat model (iv3.IntV3M: int64 G1 / G2 / Gq /
    Gk per layer and Gf; the Metal engine reads these same tensors), as ilogs/gb_archive.py _set_gains on the H100."""
    import torch
    for n, d in deltas.items():
        d = torch.as_tensor(np.asarray(d, dtype=np.int64)) * sign
        if n == "Gf":
            t = m.Gf
        else:
            i, k = n[1:].split(".")
            t = m.layers[int(i)][k]
        assert tuple(t.shape) == tuple(d.shape), (n, tuple(t.shape), tuple(d.shape))
        t.add_(d.to(t.device, t.dtype))
        assert int(t.abs().max()) <= gmax, f"{n}: |G| > {gmax}"


def vocab_dec(raw, fl, V):
    """The vocabulary record after LZ (ilogs gb_archive._vocab_dec, main d3e3026): flag 16 clear: a bitmap; flag 16: increasing ids
    as varint gaps (id_k = id_(k-1) + g_k + 1 from -1), the present ids, or with flag 32 the removed ids. -> bool [V]."""
    if not fl & 16:
        return np.unpackbits(np.frombuffer(raw, dtype=np.uint8))[:V].astype(bool)
    ids, pos, prev = [], 0, -1
    while pos < len(raw):
        g, pos = _varint(raw, pos)
        prev += g + 1; ids.append(prev)
    m = np.zeros(V, dtype=bool); m[np.asarray(ids, dtype=np.int64)] = True
    return ~m if fl & 32 else m


def parse_gb(blob, D, V):
    """v15 GB archive, version 2 (ilogs/gb_archive.py): b"ILGB" | 2 | fp (8) | flags | [bit 0: varint len + LZMA bitmap of
    present ids] | [bit 1: varint marker id] | varint m_far | varint m_near | varint n | varint len(copies) | copies
    (D.encode_copies_cols, global token coordinates) | per input: varint token count | varint len | body (the coder's
    single-input container without its 12-byte magic and fingerprint, per-input dedup off).
    D: ilogs.dedup (decoder side: _unlz, decode_copies_cols, check_copies). -> dict(fp, present bool [V] or None, marker,
    counts, bodies, copies)."""
    if blob[:4] == AMAGIC and blob[4] == 7:             # v20 n-gram mixture wrapper (main gb_archive / ngram_mix.NMIX_VERSION)
        tid, pos = _varint(blob, 5)
        g = parse_gb(bytes(blob[:4]) + bytes(blob[pos:]), D, V)
        g["nmix"] = int(tid)
        return g
    if blob[:4] == AMAGIC and blob[4] == 5:
        return parse_gb5(blob, D, V)
    if blob[:4] == AMAGIC and len(blob) > 14 and blob[4] == 6:   # size tier (main gb_archive TIER_VERSION): version 5 at its own
        seg, p = _varint(blob, 14)                                # segment length, varint after the flags byte; "segment" tells
        g = parse_gb5(bytes(blob[:4]) + bytes([5]) + bytes(blob[5:14]) + bytes(blob[p:]), D, V, segment=int(seg))   # the decoder
        g["segment"] = int(seg)
        return g
    if blob[:4] != AMAGIC or blob[4] not in (2, 3):
        raise ValueError("not a version-2 / 3 / 5 / 6 / 7 GB archive")
    fp = bytes(blob[5:13])
    pos = 13
    fl = blob[pos]; pos += 1
    if fl & ~255:
        raise ValueError(f"unknown GB flags {fl}")
    if fl & 8 and not fl & 1:
        raise ValueError("packed vocabulary without a bitmap")
    present = marker = None
    if fl & 1:                                           # vocabulary record (ilogs gb_archive._vocab_dec)
        L, pos = _varint(blob, pos)
        present = vocab_dec(D._unlz(bytes(blob[pos:pos + L])), fl, V)
        pos += L
    if fl & 2:
        marker, pos = _varint(blob, pos)
    gains = None
    if fl & 4:                                           # v16 (version 3): per-archive norm-gain deltas
        L, pos = _varint(blob, pos)
        gains = {n: v for n, v in gains_deserialize(bytes(blob[pos:pos + L])).items() if np.any(v)}
        pos += L
    pairs = None
    if fl & 64:                                          # token pairs (ilogs/pairs.py record): kept raw, decoded by the caller
        L, pos = _varint(blob, pos)
        pairs = bytes(blob[pos:pos + L]); pos += L
    fside = None
    if fl & 128:                                         # typed-field side streams (ilogs/gb_fields.py), restored after detok
        L, pos = _varint(blob, pos)
        fside = bytes(blob[pos:pos + L]); pos += L
    vpack = bool(fl & 8)                                 # v17.5: packed vocabulary (head / CDF over the present ids only)
    m_far, pos = _varint(blob, pos)
    m_near, pos = _varint(blob, pos)
    n, pos = _varint(blob, pos)
    nb, pos = _varint(blob, pos)
    copies = D.decode_copies_cols(bytes(blob[pos:pos + nb])) if nb else np.zeros((0, 3), dtype=np.int64)
    pos += nb
    counts, bodies = [], []
    for _ in range(n):
        c, pos = _varint(blob, pos)
        L, pos = _varint(blob, pos)
        counts.append(c); bodies.append(bytes(blob[pos:pos + L])); pos += L
    if pos != len(blob):
        raise ValueError("trailing data in GB archive")
    D.check_copies(copies, sum(counts))
    return dict(fp=fp, present=present, marker=marker, gains=gains, vpack=vpack, pairs=pairs, fields=fside, m_far=m_far, m_near=m_near, counts=counts, bodies=bodies, copies=copies)


def parse_gb5(blob, D, V, segment=None):
    """Compact GB archive (version 5, ilogs-gpu-v19.8, ilogs/gb_compact.py): parsed by main's torch-free gb_compact.read into the
    same dict as parse_gb (bodies without the coder container's magic + fingerprint). Pairs come decoded: "pairs_decoded" =
    (pr, pseg, prule, mkp), and the caller skips pairs.decode_record. segment: the coder's segment (cuts are derived from it;
    default: the fingerprint's config is not parsed here, so the caller passes it via GB5_SEGMENT or the argument)."""
    from types import SimpleNamespace
    from ilogs import gb_compact, pairs as P
    seg = segment or int(os.environ.get("GB5_SEGMENT", "0"))
    if not seg:
        raise ValueError("version-5 GB archive: the coder segment is needed (GB5_SEGMENT)")
    fp = bytes(blob[5:13])
    R = gb_compact.read(SimpleNamespace(fp=fp, segment=seg, hoist=1, frame2=True), blob)
    fl = R["fl"]
    if fl & 4:
        raise ValueError("version-5 archive with gains: not ported")
    npairs = len(R["pr"]) if R["pr"] is not None else 0
    present = gb_compact.vocab_from_raw(R["vraw"], fl, P.BASE + npairs) if R["vraw"] is not None else None
    D.check_copies(R["copies"], sum(R["counts"]))
    return dict(fp=fp, present=present, marker=R["marker"], gains=None, vpack=bool(fl & 8),
                pairs=b"" if fl & 64 else None, pairs_decoded=(R["pr"], R["pseg"], R["prule"], R["mkp"]) if fl & 64 else None,
                fields=R["fside"], m_far=R["m_far"], m_near=R["m_near"], counts=R["counts"],
                bodies=[b[12:] for b in R["bodies"]], copies=R["copies"])


def keep_from(copies, total):
    """bool [total]: tokens not covered by a copy (ilogs/gb_archive.py _keep_from)."""
    d = np.zeros(total + 1, dtype=np.int64)
    copies = np.asarray(copies, dtype=np.int64).reshape(-1, 3)
    if len(copies):
        np.add.at(d, copies[:, 0], 1); np.add.at(d, copies[:, 0] + copies[:, 2], -1)
    return np.cumsum(d[:-1]) == 0


def markers(keep, offs):
    """Per input: residual indices of the first kept token after each removed span inside the input (the splice marker is
    fed before them). ilogs/gb_archive.py markers."""
    out = []
    for k in range(len(offs) - 1):
        kp = keep[offs[k]:offs[k + 1]]
        if not len(kp):
            out.append(np.zeros(0, dtype=np.int64)); continue
        after = np.zeros(len(kp), dtype=bool); after[1:] = kp[1:] & ~kp[:-1]
        out.append((np.cumsum(kp) - 1)[after].astype(np.int64))
    return out


def split(G, counts):
    """Per-input token lists from G and the stored per-input token counts."""
    offs = np.concatenate([[0], np.cumsum(np.asarray(counts, dtype=np.int64))])
    if offs[-1] != len(G):
        raise ValueError("GB token counts do not sum to the archive length")
    return [G[offs[k]:offs[k + 1]].tolist() for k in range(len(counts))]


def _random_case(rng, total):
    """A valid (res, copies, G) triple: random tokens, then copies (some overlapping) cut out of G."""
    G = rng.integers(0, 151669, total).astype(np.int32)
    copies, i = [], int(rng.integers(1, 64))
    while i < total - 1:
        L = int(rng.integers(1, 300))
        if i + L > total:
            break
        j = int(rng.integers(max(0, i - 5000), i))
        for q in range(L):                       # make G consistent with the copy (overlap included)
            G[i + q] = G[j + q]
        copies.append((i, j, L))
        i += L + int(rng.integers(0, 400))
    keep = np.ones(total, dtype=bool)
    for i, _, L in copies:
        keep[i:i + L] = False
    return G[keep], np.array(copies, dtype=np.int64).reshape(-1, 3), G


if __name__ == "__main__":
    import argparse, sys
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--main", default=None, help="ilogs checkout: also compare with its gb_archive.expand")
    a = ap.parse_args()
    if a.test:
        ref = None
        if a.main:
            sys.path.insert(0, a.main)
            from ilogs.gb_archive import expand as ref
        rng = np.random.default_rng(0)
        n = 0
        for total in [1, 2, 100, 5000, 200000, 1000000]:
            for _ in range(5):
                res, cp, G = _random_case(rng, total)
                out = expand(res, cp, total)
                assert np.array_equal(out, G), "expand != G"
                if ref is not None:
                    assert np.array_equal(ref(res, cp, total), out), "differs from main"
                n += 1
        if ref is not None:
            from ilogs import gb_archive as GA
            for total in [1000, 200000]:
                res, cp, G = _random_case(rng, total)
                offs = np.array([0, total // 3, total // 3, total], dtype=np.int64)
                k1, k2 = keep_from(cp, total), GA._keep_from(cp, total)
                assert np.array_equal(k1, k2)
                assert all(np.array_equal(x, y) for x, y in zip(markers(k1, offs), GA.markers(k2, offs)))
                n += 1
        counts = [3, 0, 7]
        assert split(np.arange(10, dtype=np.int32), counts) == [[0, 1, 2], [], [3, 4, 5, 6, 7, 8, 9]]
        print(f"GB_EXPAND_OK ({n} random cases{', equal to main' if ref else ''})")
