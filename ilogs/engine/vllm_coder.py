"""Parallel-forward zip on GPU with vLLM: zip scores each segment in one prefill, unzip is ordinary token-by-token decoding.

Lossless only if prefill and decode give bit-identical logits. vLLM's batch-invariant mode (VLLM_BATCH_INVARIANT=1)
gives that for Qwen3 (report 01, Sec. 3.2), within one vLLM version, GPU type, model and engine config. So the engine
config is part of the format: `fingerprint()` hashes it into the header and unzip refuses a mismatch.

Format: text -> tokens (the model's tokenizer, no special tokens), cut into independent segments of at most `segment`
tokens. Segment k is coded under the model with prompt [start] + its own earlier tokens, so every segment can be zipped
and unzipped in parallel with the others (one vLLM batch).

  - Zip: one request per segment, prompt [start] + segment, max_tokens=1. A hook on the V2 model runner's
    prompt-logprob step (PromptLogprobsWorker.compute_prompt_logprobs, called every step) takes the hidden states of
    the request's rows, computes their logits with the model's own compute_logits, and arithmetic-codes row p with the
    weights exp(logit - max) for segment token p.
  - Unzip: one request per segment, prompt [start], max_tokens=len(segment), greedy. A V2 custom logits processor
    receives each step's raw logits row, forms the same weights, arithmetic-decodes the token and masks every other
    token to -inf, so greedy sampling emits it and the next step is conditioned on it.

CDF profile ("gpu-int", built on the GPU so only two bounds per token cross to the host): with V the logits width,
c = floor(exp(l - max l) * 2^24) as int64, P = cumsum(c) (integer, so exact in any order), C = P[V-1],
cdf[i + 1] = min(floor(double(P[i]) * B / double(C)), B) + 2 (i + 1), B = 2^30 - 2 V, cdf[0] = 0, cdf[V] = 2^30.
Every step is elementwise IEEE arithmetic or an exact integer sum, so each row's CDF depends only on its logits, not on
the batch shape. Zip passes [0, cdf[t], cdf[t+1], 2^30] to the range coder; unzip finds the symbol on the GPU with the
coder's own float64 scaling (scaled(b) = floor(b / 2^30 * width), range.c) against the decoder's (width, position).
Needs VLLM_ENABLE_V1_MULTIPROCESSING=0 and one GPU, so the engine and worker share this process and its registries.
"""

from ilogs import _research  # research options only (ilogs/_research.py)
import bisect, collections, json
import hashlib
import itertools
import math
import os
import time

import numpy as np
import torch

from ilogs.archive import dedup as dedup_mod
from ilogs.archive import hoist as hoist_mod
from ilogs.engine import fused_cdf
from ilogs.engine import gpu_draft
from ilogs.engine import gpu_range
from ilogs.engine import step_trace

from ilogs import _native
from ilogs.cpu._range import Decoder, Encoder

MAGIC = b"LPV1"
_ZIP = {}       # key -> _ZipStream
_UNZIP = {}     # key -> _UnzipStream
_REQKEY = {}    # runner request id -> zip key
_ROWS = 256     # rows per compute_logits call in the zip hook (bounds GPU memory)
_ZROWS = 1024   # zip_defer: rows per compute_logits call, over all streams of a step
_ZQ = []        # zip_defer: per step, ([2, rows] GPU bounds, [(stream, first token, rows)], pinned staging kept alive)
_keys = itertools.count()
PROFILE = os.environ.get("ILOGS_PROFILE") == "1"  # time the coder's own steps (adds a GPU sync per step)
PROF = collections.defaultdict(float)
DUMP_BITS = os.environ.get("ILOGS_DUMP_BITS")  # zip writes every token's code length (analysis of dedup / match-mix)
DEBUG = os.environ.get("ILOGS_DEBUG") == "1"  # zip records each token's bounds; unzip reports the first mismatch
_REF = {}  # with DEBUG: segment token tuple -> [(lo, hi)] from zip


def _tick(name=None, t0=None):
    """With ILOGS_PROFILE=1: sync the GPU, add the time since t0 to PROF[name], return the current time."""
    if not PROFILE:
        return 0.0
    torch.cuda.synchronize()
    t = time.perf_counter()
    if name is not None:
        PROF[name] += t - t0
    return t


TOTAL = 1 << 30


def cdf_rows(logits):
    """[rows, V] logits -> [rows, V + 1] int64 CDF (the gpu-int profile above), on the logits' device."""
    logits = logits.float()
    rows, V = logits.shape
    c = torch.floor(torch.exp(logits - logits.amax(-1, keepdim=True)) * float(1 << 24)).to(torch.int64)
    P = torch.cumsum(c, -1)
    B = TOTAL - 2 * V
    q = torch.floor(P.double() * float(B) / P[:, -1:].double()).clamp_(max=B).to(torch.int64)
    q += 2 * torch.arange(1, V + 1, device=logits.device)
    q[:, -1] = TOTAL
    return torch.cat([q.new_zeros(rows, 1), q], -1)


def _cumulative(logits):
    """[rows, V] logits -> P = cumsum(c) as int64 (the gpu-int profile's integer prefix sums)."""
    logits = logits.float()
    c = torch.floor(torch.exp(logits - logits.amax(-1, keepdim=True)) * float(1 << 24)).to(torch.int64)
    return torch.cumsum(c, -1)


def _cdf_at(P, j):
    """cdf[j] from P for j: [rows] or [rows, m] int64 in [0, V], with the same elementwise float64 steps as cdf_rows."""
    V = P.shape[1]
    B = TOTAL - 2 * V
    flat = j.dim() == 1
    j2 = j[:, None] if flat else j
    Pj = P.gather(1, (j2 - 1).clamp(0, V - 1))
    q = torch.floor(Pj.double() * float(B) / P[:, -1:].double()).clamp_(max=B).to(torch.int64) + 2 * j2
    q = torch.where(j2 == 0, torch.zeros_like(q), torch.where(j2 >= V, torch.full_like(q, TOTAL), q))
    return q[:, 0] if flat else q


def bounds_rows(logits, tokens):
    """(cdf[t], cdf[t + 1]) per row for tokens t ([rows] int64): the same values as cdf_rows without building the CDF."""
    P = _cumulative(logits)
    return _cdf_at(P, tokens), _cdf_at(P, tokens + 1)


def _scaled(b, width):
    return torch.floor(b.double() / float(TOTAL) * width)


_BLOCK = 512


def decode_rows(logits, width, position):
    """Symbol and its bounds per row, identical to search(cdf_rows(logits), width, position) = the last j with
    floor(cdf[j] / 2^30 * width) <= position. That test is monotone in j and holds at j = 0, so a two-level count finds
    it: over every _BLOCK-th j, then over the _BLOCK entries of the chosen block (about 20 GPU kernels, not 6 passes over
    the vocabulary)."""
    return decode_cumulative(_cumulative(logits), width, position)


def decode_cumulative(P, width, position):
    """decode_rows from the prefix sums P = _cumulative(logits)."""
    rows, V = P.shape
    width, position = width.double()[:, None], position.double()[:, None]
    dev = P.device
    coarse = torch.arange(0, V, _BLOCK, device=dev).expand(rows, -1)
    k = (_scaled(_cdf_at(P, coarse), width) <= position).sum(-1, keepdim=True) - 1
    fine = coarse.gather(1, k) + torch.arange(_BLOCK, device=dev)
    ok = (fine < V) & (_scaled(_cdf_at(P, fine.clamp(max=V)), width) <= position)
    tok = coarse.gather(1, k)[:, 0] + ok.sum(-1) - 1
    return tok, _cdf_at(P, tok), _cdf_at(P, tok + 1)


def search(cdf, width, position):
    """Symbol per row as range.c's process() finds it: entries with floor(cdf / 2^30 * width) <= position, minus 1."""
    s = torch.floor(cdf.double() / float(TOTAL) * width.double()[:, None])
    return (s <= position.double()[:, None]).sum(-1) - 1


# ilogs v2 options (process-wide, set by VllmCoder; none changes the compressed bytes):
#   zn2_zip:    zip bounds from exact block sums instead of a vocabulary-wide int64 cumsum, one native call per chunk
#   zn2_unzip:  the same block sums for the unzip search and the speculative verify bounds
#   host_batch: one native call for the decoders of a step (windows, then the intervals) instead of one per segment
#   drafter:    "py" (_NgramDrafter) or "c" (ilogs/native/draft.c)
#   skip_pad:   check only the real drafts of a request (padding rows go to the search waves)
#   sparse_mask: force a row by setting its token's logit to the float maximum instead of masking the row to -inf
# ilogs v3 options (same bytes):
#   fused_cdf:  block sums and in-block sums by Triton kernels reading the logits once (ilogs/engine/fused_cdf.py)
#   gpu_range:  unzip without speculation decodes, narrows and forces on the GPU (ilogs/engine/gpu_range.py): no host round trip
#   gpu_draft:  with gpu_range and speculation, the n-gram drafter runs on the GPU too (ilogs/engine/gpu_draft.py)
#   zip_defer:  zip computes every stream's rows of a step together and keeps the bounds on the GPU until generate() ends
_OPT = {}


def _weights(logits):
    """c = floor(exp(l - max l) * 2^24) as float32: integers in [0, 2^24] (the same expression as _cumulative)."""
    logits = logits.float()
    return torch.floor(torch.exp(logits - logits.amax(-1, keepdim=True)) * float(1 << 24))


def _q(Pm1, C, j, V):
    """cdf[j] from P[j - 1] (float64) and the total C, with the same float64 steps as _cdf_at (j = 0: 0; j >= V: 2^30)."""
    B = TOTAL - 2 * V
    v = torch.floor(Pm1 * float(B) / C).clamp_(max=B).to(torch.int64) + 2 * j
    return torch.where(j <= 0, torch.zeros_like(v), torch.where(j >= V, torch.full_like(v, TOTAL), v))


def _block_prefix(c):
    """c [rows, V] -> (cp [rows, nb, _BLOCK] zero-padded, Pc [rows, nb + 1] float64, Pc[:, b] = sum of c[:, :b * _BLOCK]).
    Each c is an integer <= 2^24 and V * 2^24 < 2^42, so every float64 partial sum is exact in any order: Pc equals the
    int64 prefix sums of _cumulative at the block edges."""
    rows, V = c.shape
    nb = -(-V // _BLOCK)
    cp = torch.nn.functional.pad(c, (0, nb * _BLOCK - V)).view(rows, nb, _BLOCK)
    Pb = torch.cumsum(cp.sum(-1, dtype=torch.float64), -1)
    return cp, torch.cat([Pb.new_zeros(rows, 1), Pb], -1)


_CHUNK = 256  # rows per block-sum call: bounds GPU temporaries (a few float32 [rows, V] tensors) to about 0.2 GB


def _chunked(fn, n, *args):
    """fn over rows in chunks of _CHUNK (every argument is row-indexed), results concatenated per output."""
    if n <= _CHUNK:
        return fn(*args)
    parts = [fn(*(a[i:i + _CHUNK] for a in args)) for i in range(0, n, _CHUNK)]
    return tuple(torch.cat(x) for x in zip(*parts))


def bounds_rows_block(logits, tokens):
    """bounds_rows without the vocabulary-wide cumsum: block sums, then a sum within the token's block. Bit-identical."""
    return _chunked(_bounds_rows_block, len(logits), logits, tokens)


def _bounds_rows_block(logits, tokens):
    if _OPT.get("fused_cdf") and fused_cdf.usable(logits):
        logits, mx, Pc = fused_cdf.block_prefix(logits)
        V = logits.shape[1]
        below, at = fused_cdf.token_partial(logits, mx, tokens)
        k = (tokens.clamp(0, V - 1) // _BLOCK)[:, None]
        lo = Pc.gather(1, k)[:, 0] + below
        C = Pc[:, -1]
        return _q(lo, C, tokens, V), _q(lo + at, C, tokens + 1, V)
    c = _weights(logits)
    V = c.shape[1]
    cp, Pc = _block_prefix(c)
    t = tokens.clamp(0, V - 1)
    k, off = (t // _BLOCK)[:, None], (t % _BLOCK)[:, None]
    blk = cp.gather(1, k[:, :, None].expand(-1, 1, _BLOCK))[:, 0]
    ar = torch.arange(_BLOCK, device=c.device)
    lo = Pc.gather(1, k)[:, 0] + torch.where(ar < off, blk, blk.new_zeros(())).sum(-1, dtype=torch.float64)
    hi = lo + blk.gather(1, off)[:, 0].double()
    C = Pc[:, -1]
    return _q(lo, C, tokens, V), _q(hi, C, tokens + 1, V)


def decode_rows_block(logits, width, position):
    """decode_rows from block sums: the coarse test at every _BLOCK-th j uses the block prefix sums, the fine test a
    cumsum over the chosen block only. Bit-identical to decode_rows."""
    return _chunked(_decode_rows_block, len(logits), logits, width, position)


def _decode_rows_block(logits, width, position):
    fused = _OPT.get("fused_cdf") and fused_cdf.usable(logits)
    if fused:
        logits, mx, Pc = fused_cdf.block_prefix(logits)
        rows, V = logits.shape
        nb = Pc.shape[1] - 1
    else:
        c = _weights(logits)
        rows, V = c.shape
        cp, Pc = _block_prefix(c)
        nb = cp.shape[1]
    C = Pc[:, -1:]
    w, p = width.double()[:, None], position.double()[:, None]
    sc = lambda b: torch.floor(b.double() / float(TOTAL) * w)  # noqa: E731
    dev = Pc.device
    jc = (torch.arange(nb, device=dev) * _BLOCK).expand(rows, -1)
    k = (sc(_q(Pc[:, :-1], C, jc, V)) <= p).sum(-1, keepdim=True) - 1
    base = Pc.gather(1, k)
    blk = fused_cdf.block_weights(logits, mx, k[:, 0]) if fused else cp.gather(1, k[:, :, None].expand(-1, 1, _BLOCK))[:, 0]
    inner = torch.cumsum(blk.double(), -1)
    jf = k * _BLOCK + torch.arange(_BLOCK, device=dev)
    Pf = base + torch.cat([inner.new_zeros(rows, 1), inner[:, :-1]], -1)
    ok = (jf < V) & (sc(_q(Pf, C, jf.clamp(max=V), V)) <= p)
    off = ok.sum(-1, keepdim=True) - 1
    tok = (k * _BLOCK + off)[:, 0]
    return tok, _q(Pf.gather(1, off), C, tok[:, None], V)[:, 0], _q(base + inner.gather(1, off), C, tok[:, None] + 1, V)[:, 0]


def _decode_fn():
    return decode_rows_block if _OPT.get("zn2_unzip") else decode_rows


def _accept_one(streams, tokens, lo, hi):
    """host_batch: every stream takes one decoded token with its bounds (one native call; raises on a disagreement)."""
    cnt = np.ones(len(streams), dtype=np.int32)
    _native.decoders_accept([st.decoder._state for st in streams], cnt, np.ascontiguousarray(lo, dtype=np.int64),
                            np.ascontiguousarray(hi, dtype=np.int64))
    if not cnt.all():
        raise RuntimeError("GPU CDF search disagrees with the range decoder")
    for st, tk in zip(streams, tokens):
        st.tokens.append(tk)


def _windows(streams, device):
    if _OPT.get("host_batch"):
        w = np.empty((len(streams), 2), dtype=np.float64)
        _native.decoders_window([st.decoder._state for st in streams], w)
        return torch.from_numpy(w).to(device)
    return torch.tensor([st.decoder.window() for st in streams], dtype=torch.float64).to(device)


def _bounds(lo, hi):
    return np.array([0, lo, hi, TOTAL], dtype=np.uint32)


class _ZipStream:
    def __init__(self, tokens, offset=0):
        """offset: uncoded context tokens between the start token and the segment in the prompt (the primer)."""
        self.tokens, self.encoder, self.done, self.offset = tokens, Encoder(), 0, offset
        self.tok_np = np.asarray(tokens, dtype=np.int64)

    def rows(self, pos0, logits):
        """logits[j] is the row at prompt position pos0 + j, which predicts tokens[pos0 + j]."""
        if pos0 != self.done:
            raise RuntimeError(f"zip rows out of order: got position {pos0}, expected {self.done}")
        n = min(len(logits), len(self.tokens) - pos0)
        t = _tick()
        tok = torch.tensor(self.tokens[pos0:pos0 + n], device=logits.device)
        if _OPT.get("zn2_zip"):
            lo, hi = bounds_rows_block(logits[:n], tok)
            b = torch.stack([lo, hi]).cpu().numpy()
            t = _tick("zip_cdf", t)
            if DEBUG:
                ref = torch.stack(bounds_rows(logits[:n], tok)).cpu().numpy()
                if not (ref == b).all():
                    raise RuntimeError("zn2 bounds differ from the cumsum bounds")
                self.bounds = getattr(self, "bounds", []) + list(zip(b[0].tolist(), b[1].tolist()))
            _native.encode_bounds(self.encoder._state, np.ascontiguousarray(b[0]), np.ascontiguousarray(b[1]))
            _tick("zip_host", t)
            self.done += n
            return
        lo, hi = bounds_rows(logits[:n], tok)
        lo, hi = lo.tolist(), hi.tolist()
        t = _tick("zip_cdf", t)
        if DEBUG:
            self.bounds = getattr(self, "bounds", []) + list(zip(lo, hi))
        for a, b in zip(lo, hi):
            self.encoder.encode(_bounds(a, b), 1)
        _tick("zip_host", t)
        self.done += n


class _UnzipStream:
    def __init__(self, data, padding, count):
        self.decoder, self.count, self.tokens = Decoder(data, padding), count, []
        self.data, self.padding = data, padding  # gpu-range reads the bits itself

    def step(self, token, lo, hi):
        ref = getattr(self, "ref", None)
        if ref is not None:
            j = len(self.tokens)
            if (token, lo, hi) != (ref[0][j], *ref[1][j]):
                raise RuntimeError(f"debug: first mismatch at step {j} of a segment with {self.ctx} context tokens: "
                                   f"unzip token {token} bounds {(lo, hi)}, zip token {ref[0][j]} bounds {ref[1][j]}")
        if self.decoder.decode(_bounds(lo, hi)) != 1:
            raise RuntimeError("GPU CDF search disagrees with the range decoder")
        self.tokens.append(token)


def _install_zip_hook():
    from vllm.v1.worker.gpu.sample import prompt_logprob as pl
    W = pl.PromptLogprobsWorker
    if getattr(W, "_ilogs", False):
        return
    add, remove, compute = W.add_request, W.remove_request, W.compute_prompt_logprobs

    def add_request(self, req_id, req_idx, sampling_params):
        key = (sampling_params.extra_args or {}).get("ilogs_zip")
        if key is not None:
            _REQKEY[req_id] = key
        return add(self, req_id, req_idx, sampling_params)

    def remove_request(self, req_id):
        _REQKEY.pop(req_id, None)
        return remove(self, req_id)

    def compute_prompt_logprobs(self, logits_fn, hidden_states, input_batch, *args, **kwargs):
        if _REQKEY:
            step_trace.step("zip", len(input_batch.req_ids), hidden_states.shape[0])
        if _REQKEY and _OPT.get("zip_defer") and not DEBUG:
            _zip_rows_deferred(logits_fn, hidden_states, input_batch)
        elif _REQKEY:
            q = input_batch.query_start_loc_np
            start = input_batch.num_computed_prefill_tokens_np
            for i, req_id in enumerate(input_batch.req_ids):
                key = _REQKEY.get(req_id)
                if key is None:
                    continue
                stream, a, b = _ZIP[key], int(q[i]), int(q[i + 1])
                pos0 = int(start[i]) - stream.offset  # segment token predicted by row a (prompt row p predicts token p + 1)
                lo, hi = a + max(0, -pos0), min(b, a + len(stream.tokens) - pos0)
                for s in range(lo, hi, _ROWS):
                    e = min(hi, s + _ROWS)
                    t = _tick()
                    lg = logits_fn(hidden_states[s:e])
                    _tick("zip_logits", t)
                    stream.rows(pos0 + s - a, lg)
        return compute(self, logits_fn, hidden_states, input_batch, *args, **kwargs)

    W.add_request, W.remove_request, W.compute_prompt_logprobs = add_request, remove_request, compute_prompt_logprobs
    W._ilogs = True


def _zip_rows_deferred(logits_fn, hidden_states, input_batch):
    """zip_defer (v3): the step's zip rows of every stream in one pass, in chunks of _ZROWS rows (batch-invariant
    logits do not depend on which rows share a call), with the row indices and target tokens sent from pinned memory
    without blocking and the bounds left on the GPU (_ZQ). compress_tokens_many encodes them after generate(), with
    one copy to the host, so no zip step waits for the GPU."""
    q = input_batch.query_start_loc_np
    start = input_batch.num_computed_prefill_tokens_np
    rows, toks, meta = [], [], []
    for i, req_id in enumerate(input_batch.req_ids):
        key = _REQKEY.get(req_id)
        if key is None:
            continue
        stream, a, b = _ZIP[key], int(q[i]), int(q[i + 1])
        pos0 = int(start[i]) - stream.offset
        lo, hi = a + max(0, -pos0), min(b, a + len(stream.tokens) - pos0)
        if hi <= lo:
            continue
        p = pos0 + lo - a
        if p != stream.done:
            raise RuntimeError(f"zip rows out of order: got position {p}, expected {stream.done}")
        rows.append(np.arange(lo, hi, dtype=np.int64)); toks.append(stream.tok_np[p:hi - lo + p])
        meta.append((stream, p, hi - lo)); stream.done += hi - lo
    if not rows:
        return
    t = _tick()
    dev = hidden_states.device
    hr = torch.from_numpy(np.concatenate(rows)).pin_memory(); ht = torch.from_numpy(np.concatenate(toks)).pin_memory()
    R, T = hr.to(dev, non_blocking=True), ht.to(dev, non_blocking=True)
    out = []
    for s in range(0, len(R), _ZROWS):
        lg = logits_fn(hidden_states[R[s:s + _ZROWS]])
        out.append(torch.stack(bounds_rows_block(lg, T[s:s + _ZROWS])))
    _ZQ.append((torch.cat(out, 1) if len(out) > 1 else out[0], meta, (hr, ht)))
    _tick("zip_defer", t)


def _dump_bits(streams):
    """ILOGS_DUMP_BITS=dir: one npz per compress call: tok (int32), bits (float32, log2(2^30 / interval width)), input
    and seg (int32) per token, in input and segment order (zip_defer only). Name: ILOGS_TRACE_TAG plus a call counter."""
    tok, bits, inp, seg = [], [], [], []
    for k, (i, st) in enumerate(streams):
        w = np.concatenate(getattr(st, "dump", [np.zeros(0)])).astype(np.float64)
        tok.append(st.tok_np.astype(np.int32)); bits.append((30 - np.log2(np.maximum(w, 1))).astype(np.float32))
        inp.append(np.full(len(w), i, np.int32)); seg.append(np.full(len(w), k, np.int32))
    os.makedirs(DUMP_BITS, exist_ok=True)
    _dump_bits.n = getattr(_dump_bits, "n", 0) + 1
    np.savez_compressed(os.path.join(DUMP_BITS, f"{os.environ.get('ILOGS_TRACE_TAG', 'run')}_{_dump_bits.n}.npz"),
                        tok=np.concatenate(tok), bits=np.concatenate(bits), input=np.concatenate(inp), seg=np.concatenate(seg))


def _zip_flush():
    """zip_defer: encode every queued step's bounds, in step order (each stream's rows arrive in order)."""
    if not _ZQ:
        return
    B = torch.cat([b for b, _, _ in _ZQ], 1).cpu().numpy()
    off = 0
    for _, meta, _ in _ZQ:
        for stream, p, n in meta:
            _native.encode_bounds(stream.encoder._state, np.ascontiguousarray(B[0, off:off + n]),
                                  np.ascontiguousarray(B[1, off:off + n]))
            if DUMP_BITS:
                stream.dump = getattr(stream, "dump", []) + [B[1, off:off + n] - B[0, off:off + n]]
            off += n
    _ZQ.clear()


# Speculative unzip (spec=k): vLLM's draft_model speculator verifies k drafted tokens per segment in one forward, but its
# propose() is replaced by _NgramDrafter, which copies the continuation of the longest earlier n-gram match from the
# decoded tokens (scope "batch": every segment's; "local": the segment's own). The draft model (SPEC_STUB, a tiny random
# model with the same vocabulary) is loaded only because vLLM requires one; it never runs. Drafts change only how many
# positions one forward verifies, never the decoded tokens, so they are not part of the format.
SPEC_STUB = "/data20/chandan.singh/models/qwen3-spec-stub"
_SLOT_STREAM = {}  # runner request slot -> _UnzipStream (kept by the unzip processor)
_SPEC = {"drafter": None}
_MASK, _B = (1 << 64) - 1, 1_000_003


class _NgramDrafter:
    ORDERS = (32, 16, 8, 4, 2, 1)  # spec_sim.py: 1% fewer tokens per round than 10 orders, 40% less indexing

    def __init__(self, k, scope="batch"):
        self.k, self.scope, self.state = k, scope, {}
        self.shared = {n: {} for n in self.ORDERS}
        self.pw = [pow(_B, n, 1 << 64) for n in range(max(self.ORDERS) + 1)]
        self.proposed = self.rounds = 0

    def _st(self, st):
        s = self.state.get(id(st))
        if s is None:
            s = self.state[id(st)] = [[0], 0, {n: {} for n in self.ORDERS}, st]  # prefix hashes, positions indexed, local table, stream (kept alive)
        return s

    def draft(self, st):
        """Index the stream's new tokens, then the continuation (up to k) after the longest earlier match of its last tokens."""
        H, done, loc, _ = s = self._st(st)
        toks = st.tokens
        for x in toks[len(H) - 1:]:
            H.append((H[-1] * _B + x + 1) & _MASK)
        tab = loc if self.scope == "local" else self.shared
        pw = self.pw
        for n in self.ORDERS:  # the window ending at q is followed by token q
            t, p = tab[n], pw[n]
            for q in range(max(done, n), len(toks)):
                t[(H[q] - H[q - n] * p) & _MASK] = (st, q)
        s[1] = i = len(toks)
        for n in self.ORDERS:
            if n <= i:
                hit = tab[n].get((H[i] - H[i - n] * pw[n]) & _MASK)
                if hit is not None:
                    src, q = hit
                    d = src.tokens[q:q + self.k]
                    if d:
                        self.rounds += 1; self.proposed += len(d)
                        return d
        self.rounds += 1
        return []


class _CDrafter:
    """_NgramDrafter in C (ilogs/native/draft.c): the same hash, orders and longest-match rule; one native call per step
    appends every request's new tokens, then drafts for each (the Python drafter interleaves the two per request)."""

    def __init__(self, k, pad):
        """pad: the id that fills rows without a real draft (the start token, which unzip never decodes, so a padded row
        never matches by chance and costs no extra search wave)."""
        self.k, self.pad, self.cap = k, pad, _native.drafter_new(k, np.array(_NgramDrafter.ORDERS, dtype=np.int32))
        self.sid, self.pushed = {}, {}

    def step(self, streams):
        """streams: [_UnzipStream] -> (drafts int64 [n, k] padded with valid ids, number of real drafts int32 [n])."""
        n = len(streams)
        sids = np.empty(n, dtype=np.int32); offs = np.zeros(n + 1, dtype=np.int64); new = []
        for r, st in enumerate(streams):
            i = self.sid.setdefault(id(st), len(self.sid))
            sids[r] = i
            done = self.pushed.get(i, 0)
            new.append(st.tokens[done:]); self.pushed[i] = len(st.tokens)
            offs[r + 1] = offs[r] + len(st.tokens) - done
        toks = np.fromiter((x for t in new for x in t), dtype=np.int32, count=int(offs[-1]))
        out = np.empty((n, self.k), dtype=np.int64); nreal = np.empty(n, dtype=np.int32)
        _native.drafter_step(self.cap, sids, toks, offs, out, nreal)
        out[np.arange(self.k)[None, :] >= nreal[:, None]] = self.pad
        return out, nreal

    @property
    def rounds(self):
        return _native.drafter_stats(self.cap)[0]

    @property
    def proposed(self):
        return _native.drafter_stats(self.cap)[1]


_GPU = {"g": None, "d": None, "gslot": None}
# gpu-head (v6 experiment, research/compress/ilogs_research/gpu_head.py): the learned draft head of the trunk, batched per request slot. "m": the model
# whose compute_logits ran last (the target: the spec stub never runs), "hid": that call's final-norm hidden states (one per
# logits row), "h": the GpuHead (made on first use, kept across batches; slot max_num_seqs is a scratch slot for masked writes)
_HEAD = {"m": None, "hid": None, "h": None}
_STEPS = {"plain": 0, "spec": 0, "head_ok": 0, "head_nohid": 0, "head_mismatch": 0, "shapes": None}  # host counters per unzip


def _install_head_hook():
    from vllm.model_executor.models import qwen3
    C = qwen3.Qwen3ForCausalLM
    if getattr(C, "_ilogs_head", False):
        return
    cl = C.compute_logits

    def compute_logits(self, hidden_states, *a, **kw):
        _HEAD["m"], _HEAD["hid"] = self, hidden_states
        return cl(self, hidden_states, *a, **kw)

    C.compute_logits, C._ilogs_head = compute_logits, True


def _head():
    """The GpuHead (None without draft_head), made from the target model's tied embedding on first use."""
    if not _OPT.get("draft_head") or _HEAD["m"] is None:
        return None
    if _HEAD["h"] is None:
        GpuHead = _research.load('gpu_head').GpuHead
        _HEAD["h"] = GpuHead(_OPT["draft_head"], _HEAD["m"].model.embed_tokens.weight, slots=_OPT["head_slots"] + 1,
                             W=_OPT["head_w"])
    return _HEAD["h"]


def _head_step(R, slot_row, lp, ok_row, nb_row, nv_row, forced):
    """Feed one step's verified positions to the head, without a host sync. Row r of a request (local position lp, the
    request's nb decoded tokens before the step, nv verified this step) holds hidden h_{nb+lp} and forced token
    x_{nb+lp+1}; rows lp < nv are verified. Memory entry g = nb + lp - 1 (g >= 0) takes h_g (the previous row's hidden, or
    the slot's last hidden for lp = 0), x_{g+1} (the previous row's token, or the slot's last token) and x_{g+2} = this row's
    token; the last verified row becomes the slot's last state. Other rows write to the scratch slot."""
    H, hid = _head(), _HEAD["hid"]
    _HEAD["hid"] = None
    if H is None or hid is None or hid.shape[0] != R:
        _STEPS["head_nohid" if hid is None else "head_mismatch"] += 1
        if hid is not None and _STEPS["shapes"] is None:
            _STEPS["shapes"] = (tuple(hid.shape), R)
        return
    _STEPS["head_ok"] += 1
    trash = H.S - 1
    sl = slot_row.long()
    v = ok_row & (lp < nv_row)
    g = nb_row + lp - 1
    e = v & (g >= 0)
    hp = torch.roll(hid, 1, 0)
    hp = torch.where((lp == 0)[:, None], H.hlast[sl].to(hp.dtype), hp)
    x1 = torch.where(lp == 0, H.xlast[sl], torch.roll(forced, 1, 0).long())
    H.add(torch.where(e, sl, trash), torch.where(e, g, torch.zeros_like(g)), hp, x1, forced.long())
    last = v & (lp == nv_row - 1)
    H.set_last(torch.where(last, sl, trash), hid, forced.long(), nb_row + nv_row)


def _head_draft(slots, s, out, k):
    """Hybrid drafts: the n-gram draft when its matched order is at least head_t, else the head's chain (padded after
    its escape), else the n-gram draft (the head escaped at depth 1)."""
    H = _head()
    order = torch.empty(len(s), dtype=torch.int64, device=s.device)
    _GPU["d"].draft(s, out, order=order)
    if H is None:
        return
    dr, nok, _ = H.propose(torch.where(s >= 0, slots.long(), torch.full_like(s, -1)), k)
    j = torch.arange(k, device=s.device)
    hd = torch.where(j[None] < nok[:, None], dr, torch.full_like(dr, _OPT["head_pad"]))
    use = (order < _OPT["head_t"]) & (nok > 0)
    out.copy_(torch.where(use[:, None], hd, out.long()).to(out.dtype))  # gpu-range: the batch's GpuRange (and GpuDrafter, request slot -> stream)
_NREAL = {}  # skip_pad: request slot -> (stream, its token count at propose time, real drafts)


def _install_spec_hook():
    from vllm.v1.worker.gpu.spec_decode.draft_model import speculator as sp
    C = sp.PlainDraftModelSpeculator
    if getattr(C, "_ilogs", False):
        return

    def propose(self, input_batch, *args, dummy_run=False, **kwargs):
        n, k = input_batch.num_reqs, self.num_speculative_steps
        out = self.draft_tokens[:n]
        if dummy_run:
            return out.zero_()
        if _GPU["d"] is not None and _GPU["gslot"] is not None:  # gpu-draft: no host step
            if _OPT.get("draft_head"):  # gpu-head: hybrid of the n-gram drafter and the learned head
                _head_draft(input_batch.idx_mapping[:n], _GPU["gslot"][input_batch.idx_mapping[:n]], out, k)
            else:
                _GPU["d"].draft(_GPU["gslot"][input_batch.idx_mapping[:n]], out)
            return out
        if _SPEC["drafter"] is None:
            return out.zero_()
        t0 = _tick()
        arr = np.zeros((n, k), dtype=np.int64)
        if isinstance(_SPEC["drafter"], _CDrafter):
            rows = [(r, int(slot), _SLOT_STREAM.get(int(slot))) for r, slot in enumerate(input_batch.idx_mapping_np)]
            rows = [(r, slot, st) for r, slot, st in rows if st is not None]
            if rows:
                d, nreal = _SPEC["drafter"].step([st for _, _, st in rows])
                idx = np.array([r for r, _, _ in rows])
                arr[idx] = d[:, :k]
                for (r, slot, st), m in zip(rows, nreal.tolist()):
                    _NREAL[slot] = (st, len(st.tokens), min(m, k))
            out.copy_(torch.from_numpy(arr).to(out.dtype))
            _tick("spec_draft", t0)
            return out
        for r, slot in enumerate(input_batch.idx_mapping_np):
            st = _SLOT_STREAM.get(int(slot))
            if st is None or not st.tokens:
                continue
            d = _SPEC["drafter"].draft(st)[:k]
            arr[r, :len(d)] = d
            arr[r, len(d):] = d[-1] if d else st.tokens[-1]  # always valid ids (they are fed as inputs)
        out.copy_(torch.from_numpy(arr).to(out.dtype))
        _tick("spec_draft", t0)
        return out

    C.propose, C._ilogs = propose, True


def _force_processor():
    from vllm.v1.worker.gpu.sample.logits_processor.interface import LogitsProcessor

    class ArithmeticDecodeProcessor(LogitsProcessor):
        """Decodes each step's token from the arithmetic code and forces it (all other logits -inf)."""

        def __init__(self, vllm_config, req_states):
            self.slots = {}
            self.prefill_len = req_states.prefill_len.np  # host copy, per request slot
            # gpu-range: request slot -> stream index of _GPU["g"] (-1: none), edited on the host, sent when it changed
            self.gslot = np.full(len(self.prefill_len), -1, dtype=np.int64)
            self.gslot_gpu, self.gdirty, self.gkeep = None, True, []

        def add_request(self, req_idx, sampling_params):
            key = (sampling_params.extra_args or {}).get("ilogs_unzip")
            if key is None:
                self.slots.pop(req_idx, None); _SLOT_STREAM.pop(req_idx, None)
                if self.gslot[req_idx] != -1:
                    self.gslot[req_idx] = -1; self.gdirty = True
                return False
            self.slots[req_idx] = _SLOT_STREAM[req_idx] = _UNZIP[key]
            if _HEAD["h"] is not None:
                _HEAD["h"].reset(req_idx)  # gpu-head: a new stream in this slot
            self.gslot[req_idx] = getattr(_UNZIP[key], "gi", -1); self.gdirty = True
            return True

        def _sync_gslot(self, dev):
            if self.gdirty:  # pinned staging copy, kept alive for a few steps (adds happen only at admission)
                h = torch.from_numpy(self.gslot.copy()).pin_memory()
                if self.gslot_gpu is None:
                    self.gslot_gpu = torch.empty(len(h), dtype=torch.int64, device=dev)
                self.gslot_gpu.copy_(h, non_blocking=True); self.gkeep = self.gkeep[-7:] + [h]; self.gdirty = False
            _GPU["gslot"] = self.gslot_gpu

        def _live(self, ctx, dev):
            """Per request: an unzip request past its prefill (the host test of apply, exact on the host arrays; the GPU
            copy of prefill_len can lag for a request admitted this step), sent from pinned memory without blocking."""
            im = ctx.idx_mapping_np
            h = torch.from_numpy((self.gslot[im] >= 0) & (ctx.seq_lens_upper_bound_np[:len(im)] >= self.prefill_len[im])).pin_memory()
            self.gkeep = self.gkeep[-7:] + [h]
            return h.to(dev, non_blocking=True)

        def apply_spec_gpu(self, logits, ctx, g):
            """gpu-range with speculation: the verify step of apply_spec on the GPU. Draft j of a request is the input of
            its row j + 1. One pass gives every row's draft interval, g.accept takes each request's drafts in order while
            the code value lies inside (the exact decode test, so a draft is taken iff decoding the row would give it),
            one search decodes each request's first untaken row (a mismatch or the bonus row), and every row of the
            request is forced: taken rows to their drafts, the decoded row to its token, later rows to 0 (rejected).
            One host copy per step remains: the host drafter needs the decoded tokens for its next proposal."""
            t0 = _tick()
            _STEPS["spec"] += 1
            dev = logits.device
            self._sync_gslot(dev)
            em, lp, inp = ctx.expanded_idx_mapping, ctx.expanded_local_pos, ctx.input_ids
            R, Q, V = logits.shape[0], len(ctx.idx_mapping_np), logits.shape[1]
            r = torch.arange(R, device=dev)
            s_row = self.gslot_gpu[em]
            hasd = torch.zeros(R, dtype=torch.bool, device=dev)
            hasd[:-1] = (em[1:] == em[:-1]) & (lp[1:] == lp[:-1] + 1)
            d = torch.zeros_like(inp); d[:-1] = inp[1:]
            # a draft row of a step that starts in the prefill holds the placeholder -1 (vLLM's rejection sampler):
            # no draft there (the host path's interval for -1 is [0, 0), which never accepts)
            hasd &= (s_row >= 0) & (d >= 0)
            first = lp == 0
            req = torch.cumsum(first, 0) - 1  # row -> its request
            start = torch.zeros(Q + 1, dtype=torch.int64, device=dev).scatter_(0, torch.where(first, req, torch.full_like(req, Q)), r)[:Q]
            s_req = s_row[start]
            sc = s_req.clamp(min=0)
            ok = self._live(ctx, dev) & (s_req >= 0) & (g.n[sc] < g.count[sc])
            blo, bhi = bounds_rows_block(logits, d.clamp(0, V - 1))
            nb = g.n[sc].clone()  # each stream's decoded tokens before this step
            acc = g.accept(start, sc, ok, hasd, blo, bhi)
            t = _tick("spec_bounds", t0)
            ok2 = ok & (g.n[sc] < g.count[sc])
            w, p = g.window(sc)
            tokens, lo, hi = decode_rows_block(logits[start + acc], w, p)
            g.narrow(sc, ok2, lo, hi)
            a_row = acc[req]
            forced = torch.where(lp < a_row, d, torch.where(lp == a_row, tokens[req], torch.zeros_like(d)))
            cur = logits[r, forced]
            logits[r, forced] = torch.where(ok[req], torch.full_like(cur, torch.finfo(logits.dtype).max), cur)
            t = _tick("spec_waves", t)
            g.record(s_row, nb[req] + lp, forced, ok[req] & (lp < a_row + ok2[req].long()))  # taken drafts + decoded token
            if _OPT.get("draft_head"):
                _head_step(R, em, lp, ok[req], nb[req], (acc + ok2.long())[req], forced)
            if _GPU["d"] is not None:  # gpu-draft: no host copy
                if PROFILE:
                    PROF["unzip_steps"] += 1; PROF["spec_wave_count"] += 1
                return logits
            # the host drafter's view: each stream's taken drafts and decoded token
            h = torch.cat([start, acc, ok2.long(), ok.long(), s_req, forced]).cpu().numpy()
            hs, ha, hk2, hk, hq, hf = h[:Q], h[Q:2 * Q], h[2 * Q:3 * Q], h[3 * Q:4 * Q], h[4 * Q:5 * Q], h[5 * Q:]
            for q in np.flatnonzero(hk):
                st = g.streams[hq[q]]
                st.tokens.extend(hf[hs[q]:hs[q] + ha[q] + int(hk2[q])].tolist())
            _tick("spec_accept", t)
            if PROFILE:
                PROF["unzip_steps"] += 1; PROF["spec_wave_count"] += 1
            return logits

        def apply_gpu(self, logits, ctx, g):
            """gpu-range: decode, narrow and force every row on the GPU; nothing here waits for the GPU. Rows of other
            requests, rows still in chunked prefill (pos + 1 < prefill_len) and finished streams are left untouched."""
            t0 = _tick()
            _STEPS["plain"] += 1
            self._sync_gslot(logits.device)
            im = ctx.idx_mapping
            s = self.gslot_gpu[im]
            sc = s.clamp(min=0)
            ok = self._live(ctx, logits.device) & (s >= 0) & (g.n[sc] < g.count[sc])
            w, p = g.window(sc)
            tokens, lo, hi = decode_rows_block(logits, w, p)
            nb = g.n[sc].clone()
            g.narrow(sc, ok, lo, hi)
            g.record(sc, nb, tokens, ok)  # the forced-token log (checked against vLLM's output; gpu-draft reads it)
            if _OPT.get("draft_head"):
                _head_step(len(tokens), im, torch.zeros_like(nb), ok, nb, ok.long(), tokens)
            if g.spec and _GPU["d"] is None:  # a step where every request has one row (no drafts) under speculation: the drafter needs the tokens
                h = torch.cat([ok.long(), sc, tokens]).cpu().numpy(); Q = len(tokens)
                for q in np.flatnonzero(h[:Q]):
                    g.streams[h[Q + q]].tokens.append(int(h[2 * Q + q]))
            r = torch.arange(logits.shape[0], device=logits.device)
            cur = logits[r, tokens]
            logits[r, tokens] = torch.where(ok, torch.full_like(cur, torch.finfo(logits.dtype).max), cur)
            _tick("unzip_gpu", t0)
            if PROFILE:
                PROF["unzip_steps"] += 1
            return logits

        def apply(self, logits, ctx):
            # A request still in chunked prefill (prompt longer than this step's share of the token budget) gets a logits
            # row whose sample is discarded: skip it, or the decoder would advance on it (seq_len < prefill_len).
            # A stream that already holds all its tokens is skipped too: with speculation, vLLM can schedule a request once
            # more after its last token (a step with no draft rows comes here, not to apply_spec), and decoding there
            # would read a token past the segment (job 2656093: 4,097 decoded tokens for a 4,096-token segment).
            step_trace.step("unzip", len(ctx.idx_mapping_np), logits.shape[0])
            g = _GPU["g"]
            if g is not None:
                return self.apply_gpu(logits, ctx, g) if logits.shape[0] == len(ctx.idx_mapping_np) else \
                    self.apply_spec_gpu(logits, ctx, g)
            seq = ctx.seq_lens_upper_bound_np
            rows = [(r, self.slots[int(s)]) for r, s in enumerate(ctx.idx_mapping_np)
                    if int(s) in self.slots and seq[r] >= self.prefill_len[int(s)]
                    and len(self.slots[int(s)].tokens) < self.slots[int(s)].count]
            if not rows:
                return logits
            if logits.shape[0] != len(ctx.idx_mapping_np):
                return self.apply_spec(logits, ctx, {r for r, _ in rows})
            t0 = _tick()
            idx = torch.tensor([r for r, _ in rows], device=logits.device)
            win = _windows([st for _, st in rows], logits.device)
            t = _tick("unzip_window", t0)
            tokens, lo, hi = _decode_fn()(logits[idx], win[:, 0], win[:, 1])
            if _OPT.get("host_batch") and not DEBUG:
                h = torch.stack([tokens, lo, hi]).cpu().numpy()
                t = _tick("unzip_search", t)
                _accept_one([st for _, st in rows], h[0].tolist(), h[1], h[2])
            else:
                tl, ll, hl = tokens.tolist(), lo.tolist(), hi.tolist()
                t = _tick("unzip_search", t)
                for (_, st), tk, a, b in zip(rows, tl, ll, hl):
                    st.step(tk, a, b)
            t = _tick("unzip_host", t)
            if _OPT.get("sparse_mask"):
                logits[idx, tokens] = torch.finfo(logits.dtype).max
            else:
                logits[idx] = float("-inf")
                logits[idx, tokens] = 0.0
            _tick("unzip_mask", t)
            if PROFILE:
                PROF["unzip_steps"] += 1; PROF["unzip_rows"] += len(rows)
            return logits

        def apply_spec(self, logits, ctx, live):
            """Speculative verify step: request b owns rows [r0, r0 + m) (row j fed draft j - 1). Decode in waves: wave j
            decodes row j of every request whose drafts 0..j-1 all equal its decoded tokens, then keeps it only if the
            token equals draft j. Those rows are exactly the ones greedy acceptance keeps (the accepted drafts and the one
            bonus / correction row), so the decoder advances only on them. Every row of an unzip request is forced to its
            decoded token (undecoded rows, after a mismatch, to token 0: they are rejected anyway)."""
            t0 = _tick()
            em = ctx.expanded_idx_mapping.cpu().numpy(); lp = ctx.expanded_local_pos.cpu().numpy()
            inp = ctx.input_ids.cpu().numpy()
            starts = np.flatnonzero(lp == 0)
            ends = np.append(starts[1:], len(lp))
            req = []  # (stream, first row, rows) for unzip requests past prefill
            for b, (r0, r1) in enumerate(zip(starts, ends)):
                if b in live:
                    req.append((self.slots[int(em[r0])], int(r0), int(r1 - r0)))
            forced = np.zeros(len(lp), dtype=np.int64)
            uz = np.zeros(len(lp), dtype=bool)
            for st, r0, m in req:
                uz[r0:r0 + m] = True
            t = _tick("spec_layout", t0)
            if not req:
                return logits
            # 1) GPU: prefix sums and the draft token's interval for every row that has a draft (row j of a request is
            # checked against draft j = the input of row j + 1). Gating rows by the draft's logit (only drafts near the
            # row maximum) was slower: correct n-gram drafts of tokens the model finds unlikely (copied ids) are common,
            # and each one then costs an extra search wave (results/vllm_spec_profile/v3_argmax_gate, v4_gap_gate)
            dev = logits.device
            if _OPT.get("skip_pad"):  # only the real drafts (known from propose) and never past the segment's end
                chk = []
                for st, r0, m in req:
                    e = _NREAL.get(int(em[r0]))
                    nr = e[2] if e is not None and e[0] is st and e[1] == len(st.tokens) else m - 1
                    chk.append(max(0, min(m - 1, nr, st.count - len(st.tokens))))
            elif _OPT.get("host_batch"):
                chk = [max(0, min(m - 1, st.count - len(st.tokens))) for st, _, m in req]
            else:
                chk = [m - 1 for _, _, m in req]
            crow = np.array([r0 + j for (st, r0, m), L in zip(req, chk) for j in range(L)], dtype=np.int64)
            blo = bhi = np.zeros(0, dtype=np.int64)
            if len(crow):
                dt = torch.from_numpy(inp[crow + 1]).to(dev)
                if _OPT.get("zn2_unzip"):
                    b = torch.stack(bounds_rows_block(logits[torch.from_numpy(crow).to(dev)], dt)).cpu().numpy()
                    blo, bhi = b[0], b[1]
                else:
                    P = _cumulative(logits[torch.from_numpy(crow).to(dev)])
                    blo, bhi = _cdf_at(P, dt).cpu().numpy(), _cdf_at(P, dt + 1).cpu().numpy()
            t = _tick("spec_bounds", t)
            # 2) host: accept drafts while the code value falls in the draft token's interval (the same float64 test as
            # decode_rows; the range decoder re-checks every step and raises if they ever disagree)
            pending = []  # (stream, first row, rows, row to decode)
            c = 0
            if _OPT.get("host_batch") and not DEBUG:  # one native call: each decoder takes its drafts while they fit
                cnt = np.array(chk, dtype=np.int32)
                _native.decoders_accept([st.decoder._state for st, _, _ in req], cnt, np.ascontiguousarray(blo, dtype=np.int64),
                                        np.ascontiguousarray(bhi, dtype=np.int64))
                for (st, r0, m), j in zip(req, cnt.tolist()):
                    if j:
                        acc = inp[r0 + 1:r0 + 1 + j]
                        st.tokens.extend(acc.tolist()); forced[r0:r0 + j] = acc
                    if len(st.tokens) < st.count:
                        pending.append((st, r0, m, j))
                chk = []  # done: skip the per-request loop below
            for (st, r0, m), L in zip(req, chk):
                j = 0
                while j < L and len(st.tokens) < st.count:
                    w, q = st.decoder.window(); lo, hi = int(blo[c + j]), int(bhi[c + j])
                    if not (math.floor(lo / TOTAL * w) <= q < math.floor(hi / TOTAL * w)):
                        break
                    st.step(int(inp[r0 + j + 1]), lo, hi); forced[r0 + j] = inp[r0 + j + 1]; j += 1
                c += L
                if len(st.tokens) < st.count:
                    pending.append((st, r0, m, j))
            t = _tick("spec_accept", t)
            # 3) one batched search for each request's first unaccepted row (mismatch or bonus row); repeat only if
            # the decoded token equals the next draft anyway (the host test said no), which keeps rows and greedy
            # acceptance in step
            waves = 0
            while pending:
                idx = torch.tensor([r0 + j for _, r0, _, j in pending], device=dev)
                win = _windows([st for st, _, _, _ in pending], dev)
                tokens, lo, hi = _decode_fn()(logits[idx], win[:, 0], win[:, 1])
                nxt = []
                h = torch.stack([tokens, lo, hi]).cpu().numpy()
                if _OPT.get("host_batch") and not DEBUG:
                    _accept_one([st for st, _, _, _ in pending], h[0].tolist(), h[1], h[2])
                for (st, r0, m, j), tk, a, bb in zip(pending, h[0].tolist(), h[1].tolist(), h[2].tolist()):
                    if not (_OPT.get("host_batch") and not DEBUG):
                        st.step(tk, a, bb)
                    forced[r0 + j] = tk
                    if j + 1 < m and tk == inp[r0 + j + 1] and len(st.tokens) < st.count:
                        nxt.append((st, r0, m, j + 1))
                pending = nxt; waves += 1
            t = _tick("spec_waves", t)
            rows_all = torch.from_numpy(np.flatnonzero(uz)).to(logits.device)
            if _OPT.get("sparse_mask"):  # greedy verification reads only each row's argmax
                logits[rows_all, torch.from_numpy(forced[uz]).to(logits.device)] = torch.finfo(logits.dtype).max
            else:
                logits[rows_all] = float("-inf")
                logits[rows_all, torch.from_numpy(forced[uz]).to(logits.device)] = 0.0
            _tick("unzip_mask", t)
            if PROFILE:
                PROF["unzip_steps"] += 1; PROF["spec_wave_count"] += waves; PROF["unzip_rows"] += int(uz.sum())
            return logits

    return ArithmeticDecodeProcessor


def _varint(v):
    out = bytearray()
    while True:
        b, v = v & 0x7F, v >> 7
        out.append(b | (0x80 if v else 0))
        if not v:
            return bytes(out)


def _read_varint(data, pos):
    v = shift = 0
    while True:
        b = data[pos]; pos += 1
        v |= (b & 0x7F) << shift; shift += 7
        if not b & 0x80:
            return v, pos


def _n3_greedy(cl, lens, segment, tau):
    """Greedy eq-rounds cuts for one integer threshold tau: per text, a new segment starts when the marked tokens since
    the last cut exceed tau or the segment reaches `segment` tokens. cl: per text, the cumulative marks as a list."""
    out = []
    for c, n in zip(cl, lens):
        b, a = [0], 0
        while a < n:
            e = bisect.bisect_right(c, c[a] + tau) - 1
            a = max(a + 1, min(e, a + segment, n))
            b.append(a)
        out.append(b)
    return out


def _n3_greedy_search(cs, lens, segment, target):
    """The cuts of the smallest integer tau that gives at most `target` segments. The marks are integers, so greedy(tau)
    equals greedy(floor(tau)) and this matches a bisection over real tau (fast-cuts, report 01b)."""
    cl = [c.tolist() for c in cs]
    lo, hi = -1, int(max(c[-1] for c in cl)) + 1  # count(hi) <= target always (one segment per `segment` tokens at most)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if sum(len(b) - 1 for b in _n3_greedy(cl, lens, segment, mid)) <= target:
            hi = mid
        else:
            lo = mid
    return _n3_greedy(cl, lens, segment, hi)


class VllmCoder:
    """compress_many / decompress_many code a list of texts in one vLLM batch each (all segments of all texts)."""

    def __init__(self, model, segment=8192, budget=8192, gpu_memory_utilization=0.7, prime=0, spec=0, spec_scope="batch",
                 zn2_zip=False, zn2_unzip=False, host_batch=False, drafter="py", skip_pad=False, sparse_mask=False,
                 n3=0.0, n3_k=8, fused_cdf=False, gpu_range=False, zip_defer=False, gpu_draft=False, dedup=0, dedup_near=None, dedup_min=0.05, dedup_window=0, hoist=0, dedup_cols=False, frame2=False, spec_chunk=0, attn_sink=0,
                 draft_head=None, head_w=1024, head_t=8, runtime=None, **engine_kwargs):
        """prime=K: the first K tokens of each text are their own segment, and every later segment of that text has them
        as uncoded context in its prompt ([start] + primer + segment). Unzip then runs in two batches: every primer, then
        every other segment. K = 0: independent segments with only the start token as context. spec=k: unzip verifies k
        n-gram drafted tokens per segment and step (_NgramDrafter, scope 'batch' or 'local'); not part of the format.
        v2 options (see _OPT; same bytes): zn2_zip, zn2_unzip, host_batch, drafter ("py" or "c"), skip_pad, sparse_mask;
        v3: fused_cdf (with zn2_zip / zn2_unzip: Triton block sums, ilogs/engine/fused_cdf.py).
        n3 = f > 0: zip places segment boundaries (at most `segment` tokens each, about (1 + f) times as many segments) so
        that every segment needs about the same simulated speculative-unzip rounds with k = n3_k (N3); the boundaries are
        stored as segment token counts, so any decoder of this config reads them. runtime: extra vLLM engine options that
        are not hashed into the format (e.g. compilation_config), each to be checked for identical bytes first.
        dedup = M > 0 (v4, ilogs/archive/dedup.py): before segmentation, every repeat of at least M tokens (dedup_near, default M,
        when its source is in the residual segment the copy would start in) becomes a copy stored after the text's token
        count; segments are cut from the residual tokens, and unzip expands the copies after decoding them. dedup="auto"
        (ilogs-gpu-v4): M = 24 for segments of at most 2,048 tokens, else M = 32 with dedup_near = 128 (report 01b). An input
        keeps all its tokens when dedup would remove less than dedup_min of them (zip only: not part of the format)."""
        os.environ.setdefault("VLLM_BATCH_INVARIANT", "1")
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        from vllm import LLM, SamplingParams
        if spec_chunk:  # v5: vLLM splits a speculative step's logits into chunks of 2^30 bytes (1,766 rows of Qwen3), and
            # each chunk calls the logits processor; a larger chunk runs the coder once per step (same bytes; report 01b)
            import vllm.v1.worker.gpu.spec_decode.rejection_sampler as _rs
            _rs.MAX_CHUNK_BYTES = int(spec_chunk)
        if attn_sink:  # sink experiment: sliding-window layers also attend to the first attn_sink positions (Triton backend)
            _sink = _research.load('attn_sink')
            _sink.install(attn_sink)
        import vllm
        self.SamplingParams = SamplingParams
        _install_zip_hook()
        self.segment, self.budget, self.prime, self.spec, self.spec_scope = segment, budget, prime, spec, spec_scope
        _OPT.clear(); _OPT.update(zn2_zip=zn2_zip, zn2_unzip=zn2_unzip, host_batch=host_batch, drafter=drafter,
                                  skip_pad=skip_pad, sparse_mask=sparse_mask, fused_cdf=fused_cdf, gpu_range=gpu_range,
                                  zip_defer=zip_defer, gpu_draft=gpu_draft)
        if draft_head:  # gpu-head (v6 experiment): learned draft head + n-gram hybrid; drafts only, not in the format
            if not (spec and gpu_range and gpu_draft):
                raise ValueError("draft_head needs spec, gpu_range and gpu_draft")
            _install_head_hook()
            _OPT.update(draft_head=draft_head, head_w=min(int(head_w), segment + prime + 2), head_t=int(head_t),
                        head_slots=int(engine_kwargs.get("max_num_seqs", 1024)))
            _HEAD["h"] = None
        self.n3, self.n3_k, self.n3_stats = n3, n3_k, None
        spec_kw = {}
        if spec:
            _install_spec_hook()
            spec_kw = dict(speculative_config={"method": "draft_model", "model": SPEC_STUB, "num_speculative_tokens": spec})
        self.llm = LLM(model=model, enable_prefix_caching=False, max_model_len=segment + prime + 2, max_num_batched_tokens=budget,
                       gpu_memory_utilization=gpu_memory_utilization, seed=0, logits_processors=[_force_processor()],
                       **engine_kwargs, **spec_kw, **(runtime or {}))
        self.tok = self.llm.get_tokenizer()
        self.start = self.tok.convert_tokens_to_ids("<|endoftext|>")
        if not isinstance(self.start, int) or self.start < 0:
            self.start = self.tok.eos_token_id
        _OPT["head_pad"] = self.start  # gpu-head: rows after a head chain's escape (never decoded, so never accepted)
        self.config = dict(model=os.path.basename(os.path.normpath(model)), vllm=vllm.__version__,
                           gpu=torch.cuda.get_device_name(0), segment=segment, budget=budget,
                           batch_invariant=os.environ.get("VLLM_BATCH_INVARIANT"), start=self.start, **engine_kwargs)
        if attn_sink:
            self.config["attn_sink"] = int(attn_sink)
        if prime:
            self.config["prime"] = prime  # absent when 0, so files written before the option keep their fingerprint
        if dedup == "auto":
            dedup, dedup_near = (24, 24) if segment <= 2048 else (32, 128)
        if dedup:
            dedup = int(dedup); dedup_near = int(dedup_near or dedup)
            if not 1 <= dedup <= dedup_near:
                raise ValueError("dedup needs 1 <= dedup <= dedup_near")
        self.dedup, self.dedup_near, self.dedup_min = dedup, dedup_near, dedup_min
        self.dedup_window = int(dedup_window)  # zip only: a near source must also be within this many residual tokens (sliding window)
        if dedup:
            self.config["dedup"] = (dedup, dedup_near)
        self.dedup_cols, self.frame2 = bool(dedup and dedup_cols), bool(frame2)
        if self.dedup_cols:
            self.config["copies"] = "cols"  # v5: columnar copy streams (ilogs.archive.dedup.encode_copies_cols)
        if self.frame2:
            self.config["frame"] = 2  # v5: uniform segments store the residual token count once, not a count per segment
        self.hoist, self._hflags = int(hoist), None
        if hoist:
            self.config["hoist"] = 1  # one flag byte per input after the token count; the threshold is zip-only
        self.fp = hashlib.sha256(repr(sorted(self.config.items())).encode()).digest()[:8]

    # tokens <-> text
    def encode_text(self, text):
        ids = self.tok.encode(text, add_special_tokens=False)
        if self.tok.decode(ids, clean_up_tokenization_spaces=False) != text:
            raise ValueError("text does not survive tokenization")
        return ids

    @staticmethod
    def _text_chunks(s, n):
        """Cut s into about n pieces right after a newline that is followed by a non-space character: Qwen's pre-tokenizer
        always splits there, so tokenizing the pieces gives the same tokens as tokenizing s (checked on enwik8, code, logs;
        any tokenization that decodes back to the text is valid anyway, the decoder never re-tokenizes)."""
        L, cuts = len(s), [0]
        for k in range(1, n):
            p = s.find("\n", max(k * L // n, cuts[-1]))
            while p != -1 and p + 1 < L and s[p + 1].isspace():
                p = s.find("\n", p + 1)
            if p == -1 or p + 1 >= L:
                break
            cuts.append(p + 1)
        cuts.append(L)
        return [s[i:j] for i, j in zip(cuts, cuts[1:])]

    @staticmethod
    def _tok_roundtrips(fast, flat, enc):
        """True iff decode(encode(piece)) == piece for every piece. For a tokenizer whose only lossy step is an NFC normalizer
        (byte-level BPE pre-tokenizer and decoder: Qwen) that is exactly "every piece is NFC", which unicodedata checks in C
        (0.1-0.3 s per 64 MB vs 2.5 s to decode; agreed with the decode check on all 2,005 test pieces, one failing on both).
        Default off (ILOGS_TOK_CHECK=nfc to use it): no measurable zip gain in 2 interleaved pairs (job 2669936), and the decode check
        is the stronger guarantee. Otherwise, or for any other tokenizer: the full decode check."""
        import unicodedata
        nz = type(fast.normalizer).__name__ if fast.normalizer is not None else "None"
        if (os.environ.get("ILOGS_TOK_CHECK", "decode") == "nfc" and nz == "NFC" and type(fast.pre_tokenizer).__name__ == "ByteLevel"
                and type(fast.decoder).__name__ == "ByteLevel"):
            return all(unicodedata.is_normalized("NFC", q) for q in flat)
        return fast.decode_batch(enc, skip_special_tokens=False) == flat

    def encode_texts(self, texts, chunk_chars=1 << 16):
        """encode_text for many texts at once on all cores (v13): ~64 KB pieces in one encode_batch / decode_batch."""
        fast = getattr(self.tok, "_tokenizer", None)
        if fast is None or self.tok.decode([], clean_up_tokenization_spaces=False) != "":
            return [self.encode_text(t) for t in texts]
        parts = [self._text_chunks(t, max(1, len(t) // chunk_chars)) for t in texts]
        flat = [c for p in parts for c in p]
        enc = [e.ids for e in fast.encode_batch(flat, add_special_tokens=False)]
        if not self._tok_roundtrips(fast, flat, enc):
            raise ValueError("text does not survive tokenization")
        out, k = [], 0
        for p in parts:
            out.append(list(itertools.chain.from_iterable(enc[k:k + len(p)]))); k += len(p)
        return out

    def _segments(self, tokens):
        """[(context, segment)]: the primer (if any) with no context, then segments of the rest with the primer as context."""
        head, rest = tokens[:self.prime], tokens[self.prime:]
        out = [([], head)] if head else []
        return out + [(head, rest[s:s + self.segment]) for s in range(0, len(rest), self.segment)]

    def _n3_cuts(self, token_lists):
        """N3: per text, segment boundaries [0, ..., len] with about equal simulated unzip rounds (ilogs/native/draft.c
        simulate, lockstep over all segments of the batch). Start from uniform `segment`-token cuts; mark the first token of
        every simulated round; choose one threshold tau for all texts by binary search so that greedy cuts (a new segment
        when its marked tokens reach tau or its length reaches `segment`) give about (1 + n3) times as many segments; keep
        whichever of uniform and the new cuts has fewer steps (the slowest segment's rounds)."""
        orders = np.array(_NgramDrafter.ORDERS, dtype=np.int32)
        lens = [len(t) for t in token_lists]
        allt = np.fromiter((x for t in token_lists for x in t), dtype=np.int32, count=sum(lens))
        offs = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)

        def sim(cuts):
            starts = np.array([offs[i] + a for i, c in enumerate(cuts) for a in c[:-1]] + [offs[-1]], dtype=np.int64)
            r = np.zeros(len(starts) - 1, dtype=np.int32); m = np.zeros(len(allt), dtype=np.uint8)
            return _native.simulate(allt, starts, self.n3_k, orders, r, m), m

        uni = [list(range(0, n, self.segment)) + [n] for n in lens]
        s0, marks = sim(uni)
        target = round(sum(len(c) - 1 for c in uni) * (1 + self.n3))
        cs = [np.concatenate([[0], np.cumsum(marks[offs[i]:offs[i + 1]], dtype=np.int64)]) for i in range(len(lens))]

        cand = _n3_greedy_search(cs, lens, self.segment, target)
        s1, _ = sim(cand)
        self.n3_stats = dict(uniform_steps=int(s0), n3_steps=int(s1), uniform_segments=sum(len(c) - 1 for c in uni),
                             n3_segments=sum(len(c) - 1 for c in cand), used=bool(s1 < s0))
        return cand if s1 < s0 else uni

    def compress_tokens_many(self, token_lists):
        from vllm.inputs import TokensPrompt
        prompts, params, owners = [], [], []
        heads = [MAGIC + self.fp + _varint(len(t)) for t in token_lists]
        if self.hoist:
            flags = self._hflags or [False] * len(token_lists)
            heads = [h + bytes([int(f)]) for h, f in zip(heads, flags)]
            self._hflags = None
        if self.dedup:
            dd = [dedup_mod.dedup(t, self.segment, self.dedup, self.dedup_near, self.dedup_window) for t in token_lists]
            # an input where dedup removes few tokens (prose: enwik8 2%) loses a little ratio, so it keeps every token (no
            # copies: the same format, nothing to expand)
            dd = [(r, c) if len(r) <= (1 - self.dedup_min) * len(t) else (np.asarray(t, dtype=np.int32), c[:0])
                  for (r, c), t in zip(dd, token_lists)]
            blobs = [(dedup_mod.encode_copies_cols if self.dedup_cols else dedup_mod.encode_copies)(c) for _, c in dd]
            heads = [h + _varint(len(b)) + b for h, b in zip(heads, blobs)]
            token_lists = [r.tolist() for r, _ in dd]
            self.dedup_stats = dict(tokens_kept=sum(len(r) for r, _ in dd), copies=sum(len(c) for _, c in dd),
                                    copy_bytes=sum(len(b) for b in blobs))
        self.seg_counts = [0] * len(token_lists)
        cuts = self._n3_cuts(token_lists) if self.n3 and not self.prime else None
        uniform = self.frame2 and cuts is None and not self.prime
        if self.frame2:  # one flag: segment counts implied by the residual token count (uniform cuts) or stored
            heads = [h + (_varint(len(t) + 1) if uniform else b"\x00") for h, t in zip(heads, token_lists)]
        for i, tokens in enumerate(token_lists):
            parts = self._segments(tokens) if cuts is None else [([], tokens[a:b]) for a, b in zip(cuts[i][:-1], cuts[i][1:])]
            for k, (ctx, seg) in enumerate(parts):
                key = next(_keys)
                _ZIP[key] = _ZipStream(seg, len(ctx))
                _ZIP[key].compressed_key = (i, k)
                self.seg_counts[i] += 1
                prompts.append(TokensPrompt(prompt_token_ids=[self.start] + ctx + seg))
                params.append(self.SamplingParams(max_tokens=1, temperature=0.0, detokenize=False,
                                                  extra_args={"ilogs_zip": key}))
                owners.append((i, key))
        _ZQ.clear()
        if prompts:
            step_trace.begin("zip")
            self.llm.generate(prompts, params, use_tqdm=False)
            step_trace.end("zip")
        t = _tick()
        _zip_flush()
        _tick("zip_flush", t)
        out = [bytearray(h) for h in heads]
        if DUMP_BITS:
            _dump_bits([(i, _ZIP[key]) for i, key in owners])
        for i, key in owners:
            st = _ZIP.pop(key)
            if DEBUG:
                _REF[st.compressed_key] = (st.tokens, st.bounds)
            if st.done != len(st.tokens):
                raise RuntimeError(f"zip hook saw {st.done} of {len(st.tokens)} rows")
            data, padding = st.encoder.finish()
            out[i] += (b"" if uniform else _varint(len(st.tokens))) + _varint(8 * len(data) + padding) + data
        return [bytes(b) for b in out]

    def decompress_tokens_many(self, blobs):
        segs, counts, copies, hflags = [], [], [], []  # segs[i] = [(n, data, padding)] per text; copies: dedup; hflags: hoist
        self._hflags_dec = hflags
        for data in blobs:
            if data[:4] != MAGIC or data[4:12] != self.fp:
                raise ValueError("written by another model, vLLM version, GPU type or engine config")
            total, pos = _read_varint(data, 12)
            counts.append(total)
            if self.hoist:
                hflags.append(data[pos] == 1); pos += 1
            if self.dedup:
                nb, pos = _read_varint(data, pos)
                if pos + nb > len(data):
                    raise ValueError("truncated dedup copies")
                c = (dedup_mod.decode_copies_cols if self.dedup_cols else dedup_mod.decode_copies)(bytes(data[pos:pos + nb])); pos += nb
                dedup_mod.check_copies(c, total)  # before the GPU decode: a damaged copy list fails fast
                copies.append(c)
            segs.append([])
            ns = None
            if self.frame2:
                r, pos = _read_varint(data, pos)
                if r:  # uniform segments of the residual tokens: the counts are implied
                    ns = [min(self.segment, r - 1 - s) for s in range(0, r - 1, self.segment)]
            while pos < len(data):
                if ns is not None:
                    if len(segs[-1]) >= len(ns):
                        raise ValueError("trailing data")
                    n = ns[len(segs[-1])]
                else:
                    n, pos = _read_varint(data, pos)
                bits, pos = _read_varint(data, pos)
                nbytes, padding = bits // 8, bits % 8
                segs[-1].append((n, bytes(data[pos:pos + nbytes]), padding))
                pos += nbytes
        result = [[] for _ in blobs]
        if self.prime:  # batch 1: every primer, decoded with only the start token as context
            heads = self._decode([(i, [], s[0], (i, 0)) for i, s in enumerate(segs) if s])
            for i, t in heads.items():
                result[i] += t[0]
            rest = [(i, list(result[i]), x, (i, k + 1)) for i, s in enumerate(segs) for k, x in enumerate(s[1:])]
        else:
            rest = [(i, [], x, (i, k)) for i, s in enumerate(segs) for k, x in enumerate(s)]
        for i, ts in self._decode(rest).items():
            if ts and isinstance(ts[0], np.ndarray):  # EngineCoder._np_log (GB archive): one array per text
                result[i] = np.concatenate([np.asarray(result[i], dtype=ts[0].dtype)] + ts)
                continue
            for t in ts:
                result[i] += t
        if self.dedup:
            result = [dedup_mod.expand(r, c, total=n) for r, c, n in zip(result, copies, counts)]
        for r, c in zip(result, counts):
            if len(r) != c:
                raise ValueError("token count mismatch")
        return result

    def _decode(self, jobs):
        """jobs: [(text index, context tokens, (n, data, padding))] -> {text index: [segment tokens, in job order]}, one batch."""
        from vllm.inputs import TokensPrompt
        prompts, params, owners = [], [], []
        for i, ctx, (n, data, padding), *dbg in jobs:
            key = next(_keys)
            _UNZIP[key] = _UnzipStream(data, padding, n)
            if DEBUG and dbg and dbg[0] in _REF:
                _UNZIP[key].ref, _UNZIP[key].ctx = _REF[dbg[0]], len(ctx)
            prompts.append(TokensPrompt(prompt_token_ids=[self.start] + list(ctx)))
            # temperature 0 (greedy, no logprobs) is required: sparse_mask forces a row only through its argmax
            params.append(self.SamplingParams(max_tokens=n, temperature=0.0, ignore_eos=True, detokenize=False,
                                              skip_special_tokens=False, extra_args={"ilogs_unzip": key}))
            owners.append((i, key))
        _NREAL.clear()
        g = None
        if _OPT.get("gpu_range") and not DEBUG and owners:
            sts = [_UNZIP[key] for _, key in owners]
            for gi, st in enumerate(sts):
                st.gi = gi
            g = gpu_range.GpuRange([(st.data, st.padding, st.count) for st in sts], "cuda")
            g.streams, g.spec = sts, bool(self.spec)
            if self.spec and _OPT.get("gpu_draft"):
                _GPU["d"] = gpu_draft.GpuDrafter(g, self.spec, _NgramDrafter.ORDERS, self.start)
        _GPU["g"] = g
        _SPEC["drafter"] = (None if not self.spec else _CDrafter(self.spec, self.start) if _OPT.get("drafter") == "c"
                            else _NgramDrafter(self.spec, self.spec_scope))
        try:
            step_trace.begin("unzip")
            for k_ in _STEPS:
                _STEPS[k_] = None if k_ == "shapes" else 0
            outs = self.llm.generate(prompts, params, use_tqdm=False) if prompts else []
            if g is not None:
                print("ilogs unzip steps", json.dumps(_STEPS), flush=True)
            step_trace.end("unzip")
        finally:
            _GPU["g"] = _GPU["d"] = None
        if g is not None:
            g.check()
            logged = g.logged()  # every stream's forced tokens, from the GPU log
            for (_, key), o in zip(owners, outs):
                st = _UNZIP[key]
                if self.spec and not _OPT.get("gpu_draft") and st.tokens != logged[st.gi]:
                    raise RuntimeError("gpu-range: the host drafter's tokens differ from the GPU log")
                st.tokens = logged[st.gi]  # compared with vLLM's output below
        if _SPEC["drafter"] is not None:
            self.spec_stats = dict(rounds=_SPEC["drafter"].rounds, proposed=_SPEC["drafter"].proposed)
        _SPEC["drafter"] = None
        out = {}
        for (i, key), o in zip(owners, outs):
            st = _UNZIP.pop(key)
            got = list(o.outputs[0].token_ids)
            if got != st.tokens or len(st.tokens) != st.count:
                bad = next((j for j, (x, y) in enumerate(zip(got, st.tokens)) if x != y), min(len(got), len(st.tokens)))
                raise RuntimeError(f"vLLM did not emit the forced tokens: segment of {st.count} tokens, vLLM emitted {len(got)}, "
                                   f"decoder has {len(st.tokens)}, first difference at {bad} (vLLM {got[bad:bad + 4]}, "
                                   f"decoder {st.tokens[bad:bad + 4]}), finish {o.outputs[0].finish_reason}")
            out.setdefault(i, []).append(st.tokens)
        return out

    def compress_many(self, texts):
        if self.hoist:  # v5: JSON lines text -> skeleton + decoded long strings (ilogs/archive/hoist.py); flag per input
            hs = [hoist_mod.hoist(t, self.hoist) for t in texts]
            texts = [o for o, _ in hs]
            self.hoist_stats = dict(hoisted=sum(f for _, f in hs), inputs=len(hs))
            ids = self.encode_texts(texts)
            self._hflags = [f for _, f in hs]
            self.hoist_stats["tokens"] = sum(map(len, ids))
            return self.compress_tokens_many(ids)
        return self.compress_tokens_many(self.encode_texts(texts))

    def decompress_many(self, blobs):
        toks = self.decompress_tokens_many(blobs)
        fast = getattr(self.tok, "_tokenizer", None)
        out = fast.decode_batch(toks, skip_special_tokens=False) if fast is not None and not getattr(self.tok, "clean_up_tokenization_spaces", False) \
            else [self.tok.decode(t, clean_up_tokenization_spaces=False) for t in toks]
        if self.hoist:
            out = [hoist_mod.unhoist(t) if f else t for t, f in zip(out, self._hflags_dec)]
        return out
