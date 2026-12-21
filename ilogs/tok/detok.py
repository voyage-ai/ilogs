"""Exact numpy detokenizer for byte-level BPE tokenizers (Qwen): ids -> text without tokenizers.decode_batch.

Every id maps to a fixed byte string: a vocabulary token through the GPT-2 byte <-> unicode table of the ByteLevel decoder,
an added token (special or not) to its content. decode(ids) gathers those bytes with numpy and decodes them as strict UTF-8.

Exactness against fast.decode_batch(.., skip_special_tokens=False) (ByteLevel decoder, no clean-up): HF decodes each run of
non-added tokens with from_utf8_lossy and inserts added tokens' content between runs. When the concatenation of all bytes is
valid UTF-8, every run is valid by itself (a run ending in a partial character is followed by an added token, which starts
with an ASCII or lead byte, or by the end: both invalid; a run starting with a continuation byte follows a complete
character: invalid), so lossy decoding changes nothing and the outputs are equal. Otherwise decode returns None and the
caller falls back to decode_batch (also for ids outside the table). ILOGS_FAST_DETOK=1 turns it on in the GB archive
(unzip detokenize, zip tokenize check); default off.
"""
import os

import numpy as np

ON = os.environ.get("ILOGS_FAST_DETOK", "1") == "1"


def _byte_decoder():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


class FastDetok:
    def __init__(self, fast):
        if type(fast.decoder).__name__ != "ByteLevel":
            raise ValueError("FastDetok needs a ByteLevel decoder")
        vocab = fast.get_vocab(with_added_tokens=True)
        added = {i: t.content for i, t in fast.get_added_tokens_decoder().items()}
        bd = _byte_decoder()
        # char -> byte as str.translate + latin-1 (one C pass a token; a per-char generator took ~0.9 s at 152K tokens):
        # a char outside the table becomes U+FFFF, which latin-1 refuses (the KeyError of a per-char lookup)
        tr = {c: 0xFFFF for c in range(256)}
        tr.update({ord(ch): b for ch, b in bd.items()})
        n = max(vocab.values()) + 1
        pieces, ok = [b""] * n, np.zeros(n + 1, dtype=bool)  # ok[n]: ids past the table map to the sentinel n (not ok)
        for s, i in vocab.items():
            if i in added:
                pieces[i] = added[i].encode("utf-8")
            else:
                try:
                    pieces[i] = s.translate(tr).encode("latin-1")
                except UnicodeEncodeError:
                    continue
            ok[i] = True
        self.n, self.ok = n, ok
        self.len = np.array([len(p) for p in pieces] + [0], dtype=np.int64)
        self.start = np.concatenate([[0], np.cumsum(self.len[:-1])]).astype(np.int64)
        self.blob = np.frombuffer(b"".join(pieces) or b"\0", dtype=np.uint8)

    def decode_bytes(self, ids):
        """bytes of ids (int array), or None if an id has no entry."""
        ids = np.asarray(ids, dtype=np.int64)
        if not len(ids):
            return b""
        ids = np.where((ids >= 0) & (ids < self.n), ids, self.n)
        if not self.ok[ids].all():
            return None
        L = self.len[ids]
        ends = np.cumsum(L)
        tot = int(ends[-1])
        idx = np.arange(tot, dtype=np.int64) + np.repeat(self.start[ids] - (ends - L), L)
        return self.blob[idx].tobytes()

    def decode(self, ids):
        """text of ids, equal to decode_batch's, or None (fall back to the tokenizer)."""
        b = self.decode_bytes(ids)
        if b is None:
            return None
        try:
            return b.decode("utf-8")
        except UnicodeDecodeError:
            return None


_CACHE = {}


def get(tok):
    """FastDetok for a transformers tokenizer (cached per tokenizer object), or None when it does not apply."""
    fast = getattr(tok, "_tokenizer", None)
    if fast is None or getattr(tok, "clean_up_tokenization_spaces", False):
        return None
    k = id(fast)
    if k not in _CACHE:
        try:
            _CACHE[k] = FastDetok(fast)
        except ValueError:
            _CACHE[k] = None
    return _CACHE[k]


def decode_many(tok, arrays):
    """[text of each int array], fast where possible, decode_batch for the rest (same strings)."""
    fd = get(tok)
    out = [fd.decode(a) for a in arrays] if fd is not None else [None] * len(arrays)
    miss = [k for k, s in enumerate(out) if s is None]
    if miss:
        fast = tok._tokenizer
        for k, s in zip(miss, fast.decode_batch([np.asarray(arrays[k]).tolist() for k in miss], skip_special_tokens=False)):
            out[k] = s
    return out
