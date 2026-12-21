"""Segment-cached tokenization for the GB archive zip (prep speed work, 2026-12-12; ILOGS_TOK_SEG=1, default off).

gb_archive.encode_np cuts each text into ~64 KB pieces at safe cuts (right after a newline followed by a non-space
character: Qwen's pre-tokenizer always splits there, VllmCoder._text_chunks) and tokenizes every piece in forked workers.
Here every safe cut is used, so a text is a sequence of short segments (about 190 characters on PairLogs), and
  1. speculate(hoisted texts) tokenizes the segments of the texts before field extraction in a background fork pool while
     gb_fields.extract runs (one serial core); the pool returns {segment key: ids}, key = (hash(segment), length);
  2. encode(texts after extraction) forks workers that inherit that cache: each segments its texts, takes the cached ids of
     unchanged segments (49% of PairLogs characters, nearly all of enwik8), tokenizes the rest once per worker
     (encode_batch_fast: no offsets, the same ids) and checks the text: the concatenated ids must decode (fast_detok) to the
     text's UTF-8 bytes, else ValueError (as encode_np's check). The check also rules out a hash collision in the cache.
Tokens of a text are the concatenation of its segments' tokens: the same ids as encode_np, which tokenizes pieces cut at a
subset of the same cuts (sha-identical archives, prep_prof digests).
"""
import os
import re

import numpy as np

from ilogs.tok import detok as fast_detok
from ilogs_research import tok_tiktoken

CUT = re.compile(r"\n(?=\S)")
PROCS = int(os.environ.get("ILOGS_TOK_SEG_PROCS", os.environ.get("ILOGS_TOK_PROC", "16")))
SPEC = os.environ.get("ILOGS_TOK_SPEC", "0") == "1"  # speculate on the hoisted texts while fields run (default off: it slowed the serial field extraction by more, 64 MB PairLogs prep 8.4-8.8 s vs 8.0-8.3 s without)
SPEC_PROCS = int(os.environ.get("ILOGS_TOK_SPEC_PROCS", "12"))  # leave cores to the serial field extraction meanwhile
_W = None  # (tokenizer, texts, cache) inherited by the forked workers


def segments(t):
    """t cut right after every newline that is followed by a non-space character."""
    out, a = [], 0
    for m in CUT.finditer(t):
        e = m.end()
        out.append(t[a:e]); a = e
    out.append(t[a:])
    return out


def _tokenize(fast, segs, tt=None):
    """int32 ids of each segment: HF encode_batch_fast, or the tiktoken Encoding tt (ILOGS_TOK_TIKTOKEN; the same ids)."""
    if tt is not None:
        return [np.array(tt.encode(s, allowed_special="all"), dtype=np.int32) for s in segs]
    return [np.array(e.ids, dtype=np.int32) for e in fast.encode_batch_fast(segs, add_special_tokens=False)]


def _check(fd, ids, t):
    try:
        return fd.decode_bytes(ids) == t.encode("utf-8")
    except UnicodeEncodeError:
        return False


def _spec(g):
    tok, texts, _ = _W
    fast = tok._tokenizer
    out = {}
    for i in g:
        new = {}
        for s in segments(texts[i]):
            k = (hash(s), len(s))
            if k not in out and k not in new:
                new[k] = s
        if new:
            for k, e in zip(new, _tokenize(fast, list(new.values()))):
                out[k] = e
    return out


def _enc(g):
    """(ids per text of group g, number of texts retokenized with HF after the tiktoken ids failed the byte check), or None."""
    tok, texts, cache = _W
    fast, fd = tok._tokenizer, fast_detok.get(tok)
    tt = tok_tiktoken.get(fast) if tok_tiktoken.ON else None
    local, res, nfb = {}, [], 0
    for i in g:
        t = texts[i]
        segs = segments(t)
        keys = [(hash(s), len(s)) for s in segs]
        miss = {}
        for k, s in zip(keys, segs):
            if k not in cache and k not in local and k not in miss:
                miss[k] = s
        if miss:
            for k, e in zip(miss, _tokenize(fast, list(miss.values()), tt)):
                local[k] = e
        ids = np.concatenate([cache[k] if k in cache else local[k] for k in keys]) if keys else np.zeros(0, np.int32)
        if not _check(fd, ids, t):
            if tt is None:
                return None
            ids = np.concatenate(_tokenize(fast, segs)) if segs else np.zeros(0, np.int32)  # this text from HF alone
            nfb += 1
            if not _check(fd, ids, t):
                return None
        res.append(ids)
    return res, nfb


def _groups(sizes, procs):
    n = sum(sizes)
    groups, cur, s = [], [], 0
    for i, z in enumerate(sizes):
        cur.append(i); s += z
        if s >= n / (4 * max(procs, 1)):
            groups.append(cur); cur, s = [], 0
    if cur:
        groups.append(cur)
    return groups


class _Serial:
    """the Pool calls tok_seg makes (map, map_async, close, join), run in this process with _W set (procs.can_fork() False:
    daemonic process, e.g. a multiprocessing.Pool worker). The same functions over the same groups: the same ids."""

    def __init__(self, w):
        self.w = w

    def map(self, fn, groups, chunksize=1):
        global _W
        _W = self.w
        try:
            return [fn(g) for g in groups]
        finally:
            _W = None

    def map_async(self, fn, groups, chunksize=1):
        res = self.map(fn, groups)
        return type("_Done", (), {"get": lambda self, timeout=None: res})()

    def close(self):
        pass

    def join(self):
        pass


def _pool(procs, tok, groups, texts, cache):
    global _W
    import multiprocessing as mp
    from ilogs.procs import can_fork
    if not can_fork():
        return _Serial((tok, texts, cache))
    _W = (tok, texts, cache)
    try:
        pool = mp.get_context("fork").Pool(min(procs, max(1, len(groups))))  # workers fork here and inherit _W
    finally:
        _W = None
    return pool


class SegTok:
    def __init__(self, tok):
        self.tok, self.cache, self._job = tok, {}, None
        if fast_detok.get(tok) is None:
            raise ValueError("tok_seg needs fast_detok")
        self.fallbacks = 0
        if tok_tiktoken.ON:
            tok_tiktoken.prebuild(tok._tokenizer)  # build the Encoding in a thread while the fields run (in a child)

    def speculate(self, texts):
        """start tokenizing the segments of texts in the background (merged into the cache by encode)."""
        texts = list(texts)
        groups = _groups([len(t) for t in texts], SPEC_PROCS)
        pool = _pool(SPEC_PROCS, self.tok, groups, texts, None)
        self._job = (pool, pool.map_async(_spec, groups, chunksize=1))

    def encode(self, texts):
        """[int32 array of each text's tokens]."""
        if self._job is not None:
            pool, r = self._job
            try:
                for d in r.get():
                    self.cache.update(d)
            finally:
                pool.close(); pool.join(); self._job = None
        texts = list(texts)
        if tok_tiktoken.ON:
            tok_tiktoken.get(self.tok._tokenizer)  # finish the build before the workers fork (they inherit it)
        groups = _groups([len(t) for t in texts], PROCS)
        pool = _pool(PROCS, self.tok, groups, texts, self.cache)
        try:
            res = pool.map(_enc, groups, chunksize=1)
        finally:
            pool.close(); pool.join()
        out = [None] * len(texts)
        self.fallbacks = 0
        for g, r in zip(groups, res):
            if r is None:
                raise ValueError("text does not survive tokenization")
            r, nfb = r
            self.fallbacks += nfb
            for i, e in zip(g, r):
                out[i] = e
        return out
