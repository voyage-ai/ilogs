"""Integer logits -> integer CDF (ilogs-int-v1) for the range coder in xplat/xcoder.py (no float anywhere).

  d_i = min(max l - l_i, 17407)                     (logits int, Q.10)
  c_i = EXP[d_i] = floor(2^24 e^(-d_i / 1024))      (table tab.exp_cdf of the model file; 0 from d ~ 16.6)
  P_i = c_0 + ... + c_i (int64), C = P_{V-1}        (2^24 <= C < 2^42)
  k = max(0, bitlen(C) - 32), Ps = P >> k, Cs = C >> k            (Cs < 2^32, Ps * B < 2^62)
  cdf[0] = 0, cdf[i + 1] = floor(Ps_i * B / Cs) + 2 (i + 1),  B = 2^30 - 2 V   =>  cdf[V] = 2^30, every token >= 2 counts
"""
import torch

try:
    from . import intops as O
except ImportError:
    import intops as O

TOTAL = 1 << 30
I64 = torch.int64


def cumulative(logits, tab):
    l = logits.to(I64)
    d = (l.amax(-1, keepdim=True) - l).clamp(max=tab.shape[0] - 1)
    return torch.cumsum(tab[d], -1)


def _norm(P):
    C = P[:, -1:]
    k = (O.bitlen(C) - 32).clamp(min=0)
    return k, C >> k


def _q(Pj, j, k, Cs, V, generic):
    """cdf[j] from Pj = P[j - 1] (any value where j == 0)."""
    B = TOTAL - 2 * V
    q = O.idiv((Pj >> k) * B, Cs, generic) + 2 * j
    return torch.where(j <= 0, torch.zeros_like(q), q)


def cdf_rows(logits, tab, generic=None):
    """int64 [rows, V + 1]."""
    P = cumulative(logits, tab)
    V = P.shape[1]
    k, Cs = _norm(P)
    j = torch.arange(1, V + 1, device=P.device)[None]
    return torch.cat([torch.zeros_like(P[:, :1]), _q(P, j, k, Cs, V, generic)], 1)


def bounds_rows(logits, tokens, tab, generic=None):
    """(lo, hi) int64 [rows]: cdf[token], cdf[token + 1]."""
    k = O.kernels(logits.device)
    if k is not None:
        return k.cdf_bounds(logits, tab, tokens)        # Metal / C++ kernel, same integers
    P = cumulative(logits, tab)
    V = P.shape[1]
    k, Cs = _norm(P)
    t = tokens.to(I64)[:, None]
    lo = _q(P.gather(1, (t - 1).clamp(min=0)), t, k, Cs, V, generic)
    hi = _q(P.gather(1, t), t + 1, k, Cs, V, generic)
    return lo[:, 0], hi[:, 0]


def py_cdf(logits, tab):
    """Pure-Python reference for one row (lists of ints)."""
    V, mx = len(logits), max(logits)
    c = [tab[min(mx - l, len(tab) - 1)] for l in logits]
    P, a = [], 0
    for v in c:
        a += v
        P.append(a)
    k = max(0, P[-1].bit_length() - 32)
    Cs, B = P[-1] >> k, TOTAL - 2 * V
    return [0] + [((P[i] >> k) * B) // Cs + 2 * (i + 1) for i in range(V)]
