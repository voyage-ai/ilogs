"""How added merges change tokens vs draft misses (rounds) on PairLogsLong: a merged token is a miss if any of its parts was."""
import json, numpy as np
from pathlib import Path
O = Path("data/agent_logs/results/spec/out")
A = np.load(O / "arrays_pairlogs_long2.npz"); grp = np.load(O / "grp_pairlogs_long2.npy")
N = len(A["tok"]); assert grp.max() < N
p_ok = A["pilot"][:, 1] > 0.5; bits = -A["pilot"][:, 0] / np.log(2)
gid = np.zeros(N, np.int64); gid[grp] = 1; gid = np.cumsum(gid) - 1   # original position -> merged token index
G = len(grp)
miss_g = np.zeros(G, bool); np.logical_or.at(miss_g, gid, ~p_ok)
size = np.bincount(gid, minlength=G)
res = dict(tokens_before=N, tokens_after=G, token_ratio=G / N, misses_before=int((~p_ok).sum()), misses_after=int(miss_g.sum()),
           miss_ratio=float(miss_g.sum() / (~p_ok).sum()),
           removed_tokens_p_top1_rate=float(p_ok[np.setdiff1d(np.arange(N), grp)].mean()),
           removed_tokens_share_of_bits=float(bits[np.setdiff1d(np.arange(N), grp)].sum() / bits.sum()),
           mean_merged_len=float(size[size > 1].mean()), max_merged_len=int(size.max()))
print(json.dumps(res, indent=1)); (O / "bpe_rounds.json").write_text(json.dumps(res, indent=1))
