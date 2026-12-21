"""Inputs larger than one GB archive (user, 2026-12-12): split them into chunks of at most `chunk` bytes (default 10^9), each an
ordinary GB archive (gb_archive.compress_archive) with its own header, and concatenate the archives in one container.

Splitting. Inputs are taken in order and packed greedily into chunks of at most `chunk` UTF-8 bytes. An input that does not fit
in the space left is cut: at the last newline before the limit when there is one in the last 1% of the window (so lines stay
whole), else at the limit (on a character boundary). Every piece records whether it continues the previous input, so unzip
rejoins pieces by concatenation: exact for any text.

Layout: b"ILGM" | version 1 | varint n chunks | per chunk: varint n pieces | per piece one byte (1 = continues the previous input's
text, 0 = starts a new input) | varint len(archive) | archive (gb_archive's own layout, its own header and fingerprint).

    blob = compress_multi(coder, texts, **archive_kw); decompress_multi(coder, blob) == texts
Chunks are coded one after the other; a chunk's peak memory is one GB archive's.

Pipelined zip (pipe=True, or env ILOGS_MULTI_PIPE=1; default off; report 01c Sec. 3): chunk k+1's CPU prep (hoist, fields,
tokenize, copy parse, pairs, vocabulary record: gb_archive.compress_archive(prep_only=True)) runs in a forked worker process
while the GPU codes chunk k in this process (compress_archive(prepped=...)). Same bytes as the serial path; plain archives only
(no gains, scales or copy hints). Peak memory: two chunks' prep state.
"""
import os
import traceback

from ilogs.archive import gb as gb_archive
from ilogs.engine.vllm_coder import _read_varint, _varint

MMAGIC, MVERSION = b"ILGM", 1
GB = 10 ** 9


def _cut(t, room):
    """Character index to cut text t so that t[:i] has at most `room` UTF-8 bytes (0 when not even one character fits)."""
    b = t.encode("utf-8")
    if len(b) <= room:
        return len(t)
    j = room
    while j > 0 and (b[j] & 0xC0) == 0x80:  # back to a character start
        j -= 1
    nl = b.rfind(b"\n", max(0, j - max(room // 100, 1)), j)
    if nl >= 0:
        j = nl + 1
    return len(b[:j].decode("utf-8"))


def split(texts, chunk=GB):
    """[[(continues, piece), ...] per chunk]: texts packed in order into chunks of at most `chunk` UTF-8 bytes."""
    chunks, cur, used = [], [], 0
    for t in texts:
        cont = False
        while True:
            n = len(t.encode("utf-8"))
            if used + n <= chunk:
                cur.append((cont, t))
                used += n
                break
            if used and n <= chunk:  # fits whole in a fresh chunk: do not cut it
                chunks.append(cur)
                cur, used = [], 0
                continue
            i = _cut(t, chunk - used)
            if i == 0:
                if used:  # not one character fits in what is left: close the chunk
                    chunks.append(cur)
                    cur, used = [], 0
                    continue
                i = 1  # a fresh chunk smaller than one character (chunk < 4 bytes): take it anyway
            cur.append((cont, t[:i]))
            chunks.append(cur)
            cur, used, t, cont = [], 0, t[i:], True
            if not t:
                break
    if cur or not chunks:
        chunks.append(cur)
    return chunks


PIPE = os.environ.get("ILOGS_MULTI_PIPE", "0") == "1"


def _prep_start(coder, pieces, kw):
    """Fork a worker that runs chunk `pieces`' CPU prep (no CUDA) and sends the state back through a pipe."""
    import multiprocessing as mp
    ctx = mp.get_context("fork")
    r, w = ctx.Pipe(duplex=False)

    def target():
        try:
            w.send((True, gb_archive.compress_archive(coder, pieces, prep_only=True, **kw)))
        except BaseException:  # noqa: BLE001  re-raised in the parent
            w.send((False, traceback.format_exc()))
        w.close()

    p = ctx.Process(target=target, daemon=False)
    p.start()
    w.close()
    return p, r


def _prep_wait(job):
    p, r = job
    ok, res = r.recv()
    p.join()
    if not ok:
        raise RuntimeError("gb_multi prep worker failed:\n" + res)
    return res


def compress_multi(coder, texts, chunk=GB, pipe=None, **kw):
    """One container of GB archives, each over at most `chunk` bytes; kw goes to gb_archive.compress_archive.
    pipe (None = ILOGS_MULTI_PIPE): prep of the next chunk in a worker process while this one codes (same bytes)."""
    parts = split(texts, chunk)
    from ilogs.procs import can_fork
    pipe = (PIPE if pipe is None else pipe) and can_fork()  # daemonic process (Pool worker): no prep worker
    out = [MMAGIC, bytes([MVERSION]), _varint(len(parts))]
    stats = []
    job = None
    if pipe:
        job = _prep_start(coder, [p for _, p in parts[0]], kw)
    for i, c in enumerate(parts):
        if pipe:
            import time
            t = time.time()
            pre = _prep_wait(job)
            w = time.time() - t
            job = _prep_start(coder, [p for _, p in parts[i + 1]], kw) if i + 1 < len(parts) else None
            a = gb_archive.compress_archive(coder, None, prepped=pre, **kw)
            del pre
            coder.archive_stats["prep_wait_s"] = round(w, 2)
        else:
            a = gb_archive.compress_archive(coder, [p for _, p in c], **kw)
        stats.append(dict(getattr(coder, "archive_stats", None) or {}))
        out += [_varint(len(c)), bytes(int(k) for k, _ in c), _varint(len(a)), a]
    coder.multi_stats = stats
    return b"".join(out)


def decompress_multi(coder, blob):
    if blob[:4] != MMAGIC or blob[4] != MVERSION:
        raise ValueError("not a multi-GB ilogs container")
    n, pos = _read_varint(blob, 5)
    texts = []
    for _ in range(n):
        k, pos = _read_varint(blob, pos)
        flags = blob[pos:pos + k]
        pos += k
        L, pos = _read_varint(blob, pos)
        ys = gb_archive.decompress_archive(coder, blob[pos:pos + L])
        pos += L
        if len(ys) != k:
            raise ValueError("chunk piece count mismatch")
        for f, y in zip(flags, ys):
            if f and texts:
                texts[-1] += y
            else:
                texts.append(y)
    return texts
