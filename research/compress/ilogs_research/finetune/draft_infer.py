"""Inference for the general draft head of draft_head.py (report 02 Sec. 6.11) on a Hugging Face Qwen3 trunk.

Self-contained: plain PyTorch, no FlexAttention / FA4 / compile, so it runs wherever the trunk runs (HF transformers; for vLLM,
take the trunk's final normed hidden states from the model runner). Same parameter names as draft_head.DraftHead, so head.pt
loads directly.

Semantics (exactly the training / evaluation condition of draft_head.py). Verified tokens x_0..x_n, trunk final-norm hidden
states h_0..h_{n-1} (h_i is what predicted x_{i+1}; x_n is the token the coder just decoded from h_{n-1}). A chain starts at
p = n - 1: s = W_in RMSNorm(h_p); for j = 1..D it adds the embedding of x_{p+j} (x_n first, then its own drafts), reads
the memory of entries g <= p - 1 (key from (h_g, x_{g+1}), value from (h_g, x_{g+1}, x_{g+2}); 4 of 8 heads with an ALiBi
bias slope * (p - g)), runs 2 MLP blocks and scores 32,768 frequent tokens plus an escape row. Greedy argmax gives draft
x_{n+j}; drafting stops at the escape row (the true token is outside the fast vocabulary), so at most D drafts.
The coder then verifies the drafts in one forward; drafts never change the coded bits, only the speed.

    from ilogs_research.finetune.draft_infer import Drafter
    dr = Drafter("/data20/.../draft_head_lm001/head.pt", trunk_model.model.embed_tokens.weight)  # HF Qwen3ForCausalLM
    dr.reset()
    dr.extend(h_new, ids)       # after each verify: final-norm hidden of the newly verified positions, all verified ids so far
    drafts = dr.propose(D=8)    # list of token ids x_{n+1}.. (may be shorter than D)

Determinism: fp32 by default; same inputs give the same drafts on the same device. Self-test (GPU, compares with the training
code and measures greedy accepted length on real text): python -m ilogs_research.finetune.draft_infer --head HEAD_PT [--trunk DIR]
"""
import argparse, json, math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

NH, DH = 8, 64
SLOPES = [0.0, 0.0, 0.0, 0.0, 2 ** -4, 2 ** -7, 2 ** -10, 2 ** -13]


class _Head(nn.Module):
    """draft_head.DraftHead's parameters (same names), single-chain step functions."""

    def __init__(self, d, w, ff, nb, layers=1):
        super().__init__()
        self.nh, self.ne, self.nq = nn.RMSNorm(d), nn.RMSNorm(d), nn.RMSNorm(w)
        self.inp, self.emb = nn.Linear(d, w), nn.Linear(d, w, bias=False)
        self.mk, self.mv = nn.Linear(2 * d, NH * DH, bias=False), nn.Linear(3 * d, NH * DH, bias=False)
        self.q, self.o = nn.Linear(w, NH * DH, bias=False), nn.Linear(NH * DH, w, bias=False)
        self.blocks = nn.ModuleList(nn.Sequential(nn.RMSNorm(w), nn.Linear(w, ff), nn.SiLU(), nn.Linear(ff, w)) for _ in range(nb))
        self.out, self.no = nn.Linear(w, d), nn.RMSNorm(d)
        self.xl = nn.ModuleList()  # layers > 1 (draft_head.DraftHead xl.*): own query / output / blocks, the same memory
        for _ in range(layers - 1):
            m = nn.Module()
            m.nq, m.q, m.o = nn.RMSNorm(w), nn.Linear(w, NH * DH, bias=False), nn.Linear(NH * DH, w, bias=False)
            m.blocks = nn.ModuleList(nn.Sequential(nn.RMSNorm(w), nn.Linear(w, ff), nn.SiLU(), nn.Linear(ff, w)) for _ in range(nb))
            self.xl.append(m)


class Drafter:
    def __init__(self, head_pt, embed, device=None, dtype=torch.float32):
        st = torch.load(head_pt, map_location="cpu", weights_only=False)
        a = st["args"]
        self.dev = torch.device(device) if device else embed.device
        self.dtype = dtype
        self.E = embed.detach().to(self.dev, dtype)  # [V, d] tied embedding of the trunk
        d = self.E.shape[1]
        self.head = _Head(d, a["width"], a["ff"], a["blocks"], a.get("layers", 1)).to(self.dev, dtype).eval()
        self.head.load_state_dict(st["head"])
        self.keep = st["keep"].to(self.dev)  # fast vocabulary: head row i -> token id keep[i]; row K = escape
        self.K = len(self.keep)
        self.Wh = torch.cat([self.E[self.keep], st["esc"].to(self.dev, dtype)[None]])  # [K + 1, d]
        self.slopes = torch.tensor(SLOPES, device=self.dev, dtype=dtype)
        self.depth_trained = a["depth"]
        self.window = a.get("mem_window", 0) or 0  # memory reads only entries g >= p - window (0 = all)
        self.reset()

    def reset(self):
        self.h = torch.zeros(0, self.E.shape[1], device=self.dev, dtype=self.dtype)  # verified hidden states h_0..h_{n-1}
        self.ids = []  # verified tokens x_0..x_n
        self.k = torch.zeros(NH, 0, DH, device=self.dev, dtype=self.dtype)
        self.v = torch.zeros(NH, 0, DH, device=self.dev, dtype=self.dtype)

    @torch.no_grad()
    def extend(self, h_new, ids):
        """h_new [m, d]: final-norm trunk hidden of the newly verified positions (appended to h_0..); ids: all verified token ids
        x_0..x_n (len(ids) must be len(h) + 1 after the append). Adds the memory entries whose x_{g+2} is now known."""
        self.h = torch.cat([self.h, h_new.to(self.dev, self.dtype)])
        self.ids = list(ids)
        n = len(self.h)
        assert len(self.ids) == n + 1, "need x_0..x_n with h_0..h_{n-1}"
        g0, g1 = self.k.shape[1], n - 1  # entries g = g0 .. n-2 (x_{g+2} <= x_n known)
        if g1 > g0:
            hm = self.head.nh(self.h[g0:g1])
            x = torch.tensor(self.ids[g0 + 1:g1 + 2], device=self.dev)
            e1, e2 = self.head.ne(self.E[x[:-1]]), self.head.ne(self.E[x[1:]])
            self.k = torch.cat([self.k, self.head.mk(torch.cat([hm, e1], -1)).view(-1, NH, DH).transpose(0, 1)], 1)
            self.v = torch.cat([self.v, self.head.mv(torch.cat([hm, e1, e2], -1)).view(-1, NH, DH).transpose(0, 1)], 1)

    @torch.no_grad()
    def propose(self, D=8, return_conf=False):
        """Greedy drafts x_{n+1}..x_{n+D} (stops early at the escape row). D beyond the trained depth works but is untested."""
        H = self.head
        n = len(self.h)
        if n == 0:
            return []
        p = n - 1
        s = H.inp(H.nh(self.h[p]))
        g0 = max(0, p - self.window) if self.window else 0
        k, v = self.k[:, g0:], self.v[:, g0:]
        g = torch.arange(g0, g0 + k.shape[1], device=self.dev, dtype=self.dtype)
        bias = -self.slopes[:, None] * (p - g)[None]  # [NH, G]
        x, out, conf = self.ids[n], [], []
        for _ in range(D):
            s = s + H.emb(H.ne(self.E[x]))
            if k.shape[1]:
                q = H.q(H.nq(s)).view(NH, 1, DH)
                att = (q @ k.transpose(1, 2))[:, 0] / math.sqrt(DH) + bias  # [NH, G]
                a = (att.softmax(-1)[:, None] @ v)[:, 0].reshape(NH * DH)
                s = s + H.o(a)
            for blk in H.blocks:
                s = s + blk(s)
            for m in H.xl:
                if k.shape[1]:
                    q = m.q(m.nq(s)).view(NH, 1, DH)
                    att = (q @ k.transpose(1, 2))[:, 0] / math.sqrt(DH) + bias
                    s = s + m.o((att.softmax(-1)[:, None] @ v)[:, 0].reshape(NH * DH))
                for blk in m.blocks:
                    s = s + blk(s)
            lg = H.no(H.out(s)) @ self.Wh.T
            i = int(lg.argmax())
            if i == self.K:
                break
            x = int(self.keep[i]); out.append(x)
            conf.append(float(lg.softmax(-1)[i]))
        return (out, conf) if return_conf else out


def _selftest():
    """1) teacher-forced features equal draft_head.DraftHead's (flex) on one segment; 2) greedy accepted length on real text."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", required=True)
    ap.add_argument("--trunk", default=None, help="HF dir (default: the trunk recorded in head.pt)")
    ap.add_argument("--file", default="/data20/chandan.singh/data/pairlogs/sessions/entire-97a8457ea218b225.jsonl")
    ap.add_argument("--tokens", type=int, default=4096)
    ap.add_argument("--D", type=int, default=8)
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from ilogs_research.minify import minify_exact
    st = torch.load(a.head, map_location="cpu", weights_only=False)
    trunk_dir = a.trunk or st["trunk"]
    tok = AutoTokenizer.from_pretrained(trunk_dir)
    m = AutoModelForCausalLM.from_pretrained(trunk_dir, dtype=torch.bfloat16).cuda().eval()
    raw, _ = minify_exact(Path(a.file).read_bytes())
    ids = tok(raw.decode("utf-8", "ignore"), add_special_tokens=False)["input_ids"][:a.tokens]
    T = len(ids)
    with torch.no_grad():
        h = m.model(torch.tensor([ids], device="cuda")).last_hidden_state[0]  # [T, d] final-norm, bf16
    dr = Drafter(a.head, m.model.embed_tokens.weight, device="cuda")
    # 1) teacher-forced agreement with the training code at depth 1..D
    from ilogs_research.finetune import draft_head as DHm
    ref = DHm.DraftHead(h.shape[1], st["args"]["width"], st["args"]["ff"], st["args"]["blocks"], layers=st["args"].get("layers", 1)).cuda().eval()
    ref.load_state_dict(st["head"])
    D = a.D
    P = T - D - 1
    idt = torch.tensor([ids], device="cuda")
    doc = torch.zeros(1, T, dtype=torch.int32, device="cuda")
    qpos = torch.arange(P, device="cuda")[None]
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        f = ref(h[None], m.model.embed_tokens.weight, idt, qpos, DHm.memory_mask(doc, qpos, dr.window), D)[:, 0]  # [D, P, d]
    tf_ref = (f.float() @ dr.Wh.T).argmax(-1)  # [D, P]
    vm = torch.full((dr.E.shape[0],), dr.K, dtype=torch.long, device="cuda"); vm[dr.keep] = torch.arange(dr.K, device="cuda")
    y = torch.stack([vm[idt[0, qpos[0] + j + 1]] for j in range(1, D + 1)])
    top1_ref = ((tf_ref == y) & (y < dr.K)).float().mean(1)
    # same chains with Drafter (teacher-forced: feed the true tokens), on a sample of starts
    agree, n_chk = 0, 0
    starts = list(range(64, P, max(1, P // 200)))
    hf = h.float()
    for p in starts:
        dr.reset(); dr.extend(hf[:p + 1], ids[:p + 2])
        s = dr.head.inp(dr.head.nh(dr.h[p]))
        x = ids[p + 1]
        for j in range(D):
            H = dr.head
            s = s + H.emb(H.ne(dr.E[x]))
            g0 = max(0, p - dr.window) if dr.window else 0
            kk, vv = dr.k[:, g0:], dr.v[:, g0:]
            g = torch.arange(g0, g0 + kk.shape[1], device="cuda", dtype=dr.dtype)
            q = H.q(H.nq(s)).view(NH, 1, DH)
            att = (q @ kk.transpose(1, 2))[:, 0] / math.sqrt(DH) - dr.slopes[:, None] * (p - g)[None]
            s = s + H.o((att.softmax(-1)[:, None] @ vv)[:, 0].reshape(NH * DH))
            for blk in H.blocks:
                s = s + blk(s)
            for m_ in H.xl:
                q = m_.q(m_.nq(s)).view(NH, 1, DH)
                att = (q @ kk.transpose(1, 2))[:, 0] / math.sqrt(DH) - dr.slopes[:, None] * (p - g)[None]
                s = s + m_.o((att.softmax(-1)[:, None] @ vv)[:, 0].reshape(NH * DH))
                for blk in m_.blocks:
                    s = s + blk(s)
            i = int((H.no(H.out(s)) @ dr.Wh.T).argmax())
            agree += int(i == int(tf_ref[j, p])); n_chk += 1
            x = ids[p + j + 2]
    # 2) greedy accepted length of real drafting (drafts fed back), every position as a chain start
    acc, nch = 0, 0
    for p in range(64, T - D - 1, 7):
        dr.reset(); dr.extend(hf[:p + 1], ids[:p + 2])
        dft = dr.propose(D)
        k = 0
        while k < len(dft) and dft[k] == ids[p + 2 + k]:
            k += 1
        acc += k; nch += 1
    print(json.dumps(dict(head=a.head, trunk=trunk_dir, tokens=T, teacher_forced_top1_ref=[round(float(x), 4) for x in top1_ref],
                          argmax_agreement_with_training_code=round(agree / max(1, n_chk), 4), checked=n_chk,
                          greedy_accept_len=round(acc / max(1, nch), 3), chains=nch)))


if __name__ == "__main__":
    _selftest()
