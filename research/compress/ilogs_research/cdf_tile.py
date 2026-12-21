"""Tile-octave CDF (format "tile710", report 01c phase 8): the int-v3 CDF with each tile of 128 logit columns referenced to
its own maximum, so a head epilogue can sum a tile's counts before the row maximum is known. Pure torch (CPU or GPU), the
reference the kernels are checked against (engine_intv2_coder._counts, engine_intv3._ihead8 FOLD + _tbnd).

For a row of logits l[0 .. V) (int, absent ids at -2^30) and tab = exp_cdf (floor(2^24 e^(-d / 1024)), d = 0 .. NT - 1):
  tile t   = columns [128 t, 128 t + 128) (the last one may be short)
  r_t      = ceil(max_{j in t} l_j / 710) * 710               the tile's reference (710 steps: about one octave of tab)
  R        = max_t r_t = ceil(max_j l_j / 710) * 710
  g_t      = min((R - r_t) / 710, 32)
  c_j      = tab[min(r_t - l_j, NT - 1)]                      counts against the tile's own reference
  p_t(j)   = sum of c_i over the tile's columns i < j         prefix inside the tile
  w_j      = (p_t(j + 1) >> g_t) - (p_t(j) >> g_t)            the token's count
The counts w replace the old exp_cdf[min(max l - l_j, NT - 1)]; everything after them (prefix sums, _quant, _q, the floor of 2
per token) is unchanged. All operations are integer adds, table reads, floor divisions and shifts (the same on every device)."""
import torch

T, O, GMAX = 128, 710, 32


def weights(lg, tab):
    """counts w [R, V] (int64) of int logits lg [R, V] under the tile-octave CDF; tab: exp_cdf (1-D int tensor)."""
    l = lg.to(torch.int64)
    R, V = l.shape
    nt = -(-V // T)
    lp = torch.nn.functional.pad(l, (0, nt * T - V), value=-(1 << 30)).view(R, nt, T)
    ok = torch.nn.functional.pad(torch.ones_like(l, dtype=torch.bool), (0, nt * T - V), value=False).view(R, nt, T)
    rt = -torch.div(-lp.amax(-1), O, rounding_mode="floor") * O
    g = torch.div(rt.amax(-1, keepdim=True) - rt, O, rounding_mode="floor").clamp(max=GMAX)
    c = torch.where(ok, tab.to(torch.int64)[(rt[:, :, None] - lp).clamp(max=tab.numel() - 1)], 0)
    pre = torch.cumsum(c, -1)
    w = (pre >> g[:, :, None]) - ((pre - c) >> g[:, :, None])
    return w.view(R, nt * T)[:, :V]
