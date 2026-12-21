"""il02-sink (2026-12-12, ilogs-main): learned constant KV prefix (qwen3.KVPrefix, config ilogs_kv_prefix) to cut the cold-start
loss of 4K-event segments. This script checks the training path and writes the start dirs of the prefix arms.

check   1 GPU, seconds. (a) kernels.fa4_window_lse + qwen3.prefix_merge against a dense reference (softmax over the unit's
        visible keys, kernels.window_visible, plus the n prefix keys at RoPE position 0) on random bf16 inputs, two units, a
        53-key window and a per-KV-head window split: forward max error and the gradients of q, k, v and the prefix k / v
        (the lse gradient path: FA4 backward with dlse). (b) kvw16_B with a zero prefix (k = v = 0) on one random packed row,
        QAT on: forward and backward run end to end, relative change of the final hidden state (the dilution) and the
        prefix gradients are nonzero. -> results/kv_prefix/check.json
init    Start dirs $R/kvp_P<n>_start for n in --n (default 16 8): kvw16_B/merged's files (model.safetensors symlinked) plus
        config ilogs_kv_prefix {n, gain, position 0} and ilogs_kv_prefix.safetensors. Init (small random values): per layer and KV
        head, keys ~ N(0, (0.1 rms(k_norm.weight))^2) (a key after k_norm has about that rms times 10), values 0. The keys then
        score near 0, far below the sinks, so the prefix starts as a small dilution of the attention; gradients reach both.
fit     After init: data-mean init (option 1 of the brief) and the unhealed cost of both inits on training units; writes the
        cheaper one into the start dirs (cmd_fit). -> results/kv_prefix/fit.json
Run: .venv/bin/python data/benchmarks/kv_prefix_init.py check | init [--n 16 8] | fit
"""
import argparse, json, os, shutil, sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
R = Path("/data20/chandan.singh/runs/lp03_ft")
V19 = R / "kvw16_B/merged"
OUT = ROOT / "data/benchmarks/results/kv_prefix"


def dense_ref(q, k, v, kp, vp, units, window, head_win, scale):
    """Reference: per unit, scores over the visible keys (window_visible per KV head) and the prefix, one softmax."""
    from ilogs_research.finetune.kernels import window_visible
    N, Hq, D = q.shape
    Hk = k.shape[1]
    g = Hq // Hk
    out = torch.zeros(N, Hq, D, dtype=torch.float32, device=q.device)
    a0 = 0
    for n in units:
        p = torch.arange(n, device=q.device)
        for h in range(Hq):
            kh = h // g
            w = head_win.get(kh, window)
            vis = window_visible(p[:, None], p[None, :], w)
            s = (q[a0:a0 + n, h].float() @ k[a0:a0 + n, kh].float().t()) * scale
            s = s.masked_fill(~vis, float("-inf"))
            sp = (q[a0:a0 + n, h].float() @ kp[:, kh].float().t()) * scale
            pr = torch.softmax(torch.cat([s, sp], 1), 1)
            out[a0:a0 + n, h] = pr[:, :n] @ v[a0:a0 + n, kh].float() + pr[:, n:] @ vp[:, kh].float()
        a0 += n
    return out


def cmd_check(a):
    from ilogs_research.finetune import qwen3 as Q
    from ilogs_research.finetune.kernels import fa4_window_lse
    torch.manual_seed(0)
    dev = torch.device("cuda")
    res = {}
    units, Hq, Hk, D, n = [300, 200], 16, 8, 128, 16
    N = sum(units)
    cu = torch.tensor([0, units[0], N], dtype=torch.int32, device=dev)
    scale = D ** -0.5
    for name, window, head_win in (("w53", 53, {}), ("w117_heads245", 117, {0: 245, 1: 245, 2: 245, 4: 245})):
        q = (torch.randn(N, Hq, D, device=dev) * 2).bfloat16().requires_grad_()
        k = (torch.randn(N, Hk, D, device=dev) * 2).bfloat16().requires_grad_()
        v = torch.randn(N, Hk, D, device=dev).bfloat16().requires_grad_()
        kp = (torch.randn(n, Hk, D, device=dev) * 2).requires_grad_()
        vp = torch.randn(n, Hk, D, device=dev).requires_grad_()
        go = torch.randn(N, Hq, D, device=dev)
        if head_win:
            o, lse = Q.head_window_attn(q, k, v, cu, max(units), scale, window, head_win, with_lse=True)
        else:
            o, lse = fa4_window_lse(q, k, v, cu, max(units), scale, window)
        out = Q.prefix_merge(q, o, lse, kp.bfloat16(), vp.bfloat16(), scale)
        (out.float() * go).sum().backward()
        g1 = [t.grad.float().clone() for t in (q, k, v, kp, vp)]
        for t in (q, k, v, kp, vp):
            t.grad = None
        ref = dense_ref(q, k, v, kp.bfloat16(), vp.bfloat16(), units, window, head_win, scale)
        (ref * go).sum().backward()
        g2 = [t.grad.float() for t in (q, k, v, kp, vp)]
        rel = {nm: float((x - y).norm() / y.norm().clamp(min=1e-12)) for nm, x, y in zip(("dq", "dk", "dv", "dkp", "dvp"), g1, g2)}
        res[name] = dict(fwd_max_abs=float((out.float() - ref).abs().max()), fwd_ref_max=float(ref.abs().max()), grad_rel_err=rel)
        print(name, res[name], flush=True)
    res["ok"] = all(r["fwd_max_abs"] < 0.05 and max(r["grad_rel_err"].values()) < 0.02 for r in res.values() if isinstance(r, dict))
    # (b) end to end on kvw16_B: prefix model forward + backward runs, QAT spec on
    cfg = json.loads((V19 / "config.json").read_text())
    Q.set_qat(",".join(f"{k}={v}" for k, v in cfg["ilogs_qat"].items()))
    m = Q.load(str(V19), 0, 0, dev, attn="fa4")
    Q.MAX_UNIT = 8193
    T = 4096
    ids = torch.randint(0, 150000, (1, T), device=dev); pos = torch.arange(T, device=dev)[None] % 2048
    doc = (torch.arange(T, device=dev)[None] // 2048).to(torch.int32)
    with torch.no_grad():
        h0 = m.hidden(ids, pos, m.make_mask(doc, T, pos)).float()
    Q.set_kv_prefix(m, 16)  # zero keys and values: every prefix key scores 0, so the output moves by the dilution only
    h1 = m.hidden(ids, pos, m.make_mask(doc, T, pos))
    h1.float().pow(2).mean().backward()
    gk = sum(float(l.kv_prefix.k.grad.abs().sum()) for l in m.layers)
    gv = sum(float(l.kv_prefix.v.grad.abs().sum()) for l in m.layers)
    res["model"] = dict(rel_change_zero_prefix=float((h1.detach().float() - h0).norm() / h0.norm()), grad_k_abs_sum=gk, grad_v_abs_sum=gv,
                        config=m.config.get("ilogs_kv_prefix"))
    print("model", res["model"], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "check.json").write_text(json.dumps(res, indent=1) + "\n")


def cmd_init(a):
    from safetensors import safe_open
    from safetensors.torch import save_file
    from ilogs_research.finetune.qwen3 import KVPrefix
    cfg = json.loads((V19 / "config.json").read_text())
    L, hd = cfg["num_hidden_layers"], cfg["head_dim"]
    kvh = cfg.get("ilogs_kv_heads") or [cfg["num_key_value_heads"]] * L
    with safe_open(str(V19 / "model.safetensors"), "pt") as f:
        kn = [f.get_tensor(f"model.layers.{i}.self_attn.k_norm.weight").float() for i in range(L)]
    for n in a.n:
        d = R / f"kvp_P{n}_start"
        d.mkdir(parents=True, exist_ok=True)
        for f in V19.iterdir():
            if f.name in ("model.safetensors",):
                if not (d / f.name).exists():
                    os.symlink(f, d / f.name)
            elif f.is_file() and not f.name.endswith(".safetensors") and f.name != "config.json":
                shutil.copy(f, d / f.name)
        g = torch.Generator().manual_seed(1000 + n)
        sd = {}
        for i in range(L):
            sk = 0.1 * float(kn[i].pow(2).mean().sqrt())
            sd[f"model.layers.{i}.self_attn.kv_prefix.k"] = torch.randn(n, kvh[i], hd, generator=g) * sk
            sd[f"model.layers.{i}.self_attn.kv_prefix.v"] = torch.zeros(n, kvh[i], hd)
        save_file(sd, str(d / "ilogs_kv_prefix.safetensors"), metadata={"format": "pt", "init": "keys N(0, (0.1 rms k_norm)^2), values 0"})
        c2 = dict(cfg, ilogs_kv_prefix=dict(n=n, gain=KVPrefix.GAIN, position=0))
        (d / "config.json").write_text(json.dumps(c2, indent=2))
        for f in d.iterdir():
            if f.is_file() and not f.is_symlink():
                os.chmod(f, 0o644)
        print("wrote", d, flush=True)


def train_units(k, seed=0):
    """k training units of v19's heal data cache (seed_code.CACHE), spliced as in training (splice B), packed with p4096_a1bg,
    first 4,096 events, [EOS] first: list of int64 arrays."""
    import pickle
    import numpy as np
    from ilogs_research.finetune import pairs as PP
    from ilogs_research.finetune.splice import row_tokens
    from ilogs_research.finetune.train import FileCorpus
    sys.path.insert(0, str(ROOT / "data/benchmarks"))
    import seed_code as SC
    c = pickle.loads(Path(SC.CACHE).read_bytes())
    corpus, units = FileCorpus(c["files"], c["counts"]), c["units"]
    rng = np.random.default_rng(seed)
    pick = rng.choice(np.flatnonzero(units[:, 2] >= 2048), 4 * k, replace=False)
    grid = PP.PairDict(SC.QD.DICT)
    spl = dict(mode="B", rate=1.0, seed=50, ctx=8192, m_far=64)
    out = []
    for ui in pick:
        t2 = row_tokens(corpus, units, [int(ui)], spl)[0][0]
        ev, _ = grid.pack(np.asarray(t2, np.int64))
        if len(ev) >= 1024:
            out.append(ev[:4096])
        if len(out) == k:
            break
    return out


def cmd_fit(a):
    """Init by data means (instruction option 1) and the unhealed cost of each init. Means: per layer, the layer's own key after
    k_norm (no RoPE = the key at position 0) and value (after QAT) at in-unit positions 0 .. n - 1, averaged over --fit-units
    training units; entry j = the mean at position j. Cost: bits of --score-units other training units (first 4,096 events)
    with no prefix, with the zero / small-random init (init), and with the data-mean init. Writes the chosen init (--pick) into
    the start dirs. -> results/kv_prefix/fit.json"""
    import numpy as np
    from safetensors.torch import save_file
    from ilogs_research.finetune import qwen3 as Q
    import seed_code as SC  # noqa: F401 (train_units put it on the path)
    units = train_units(a.fit_units + a.score_units)
    fit_u, score_u = units[:a.fit_units], units[a.fit_units:]
    model, tok, pd, spec, cfg, _ = SC.QD.load_model(type("A", (), dict(model=str(V19), qat=None, master=None))())
    eos = tok.eos_token_id
    nmax = max(a.n)
    L = len(model.layers)
    sk = [torch.zeros(nmax, l.nkv, l.hd, device="cuda", dtype=torch.float64) for l in model.layers]
    sv = [torch.zeros_like(x) for x in sk]
    for layer in model.layers:
        layer.capture = {}
    cnt = 0
    T = SC.T_ROW
    for i in range(0, len(fit_u), 7):  # 7 units of <= 4,097 tokens per 32K row
        grp = [np.concatenate([[eos], e]) for e in fit_u[i:i + 7]]
        ids = np.full(T, eos, np.int64); pos = np.zeros(T, np.int64); doc = np.zeros(T, np.int32)
        o, offs = 0, []
        for kk, u in enumerate(grp):
            ids[o:o + len(u)] = u; pos[o:o + len(u)] = np.arange(len(u)); doc[o:o + len(u)] = kk; offs.append(o); o += len(u)
        doc[o:] = len(grp); pos[o:] = np.arange(T - o)
        with torch.no_grad():
            ids_t, pos_t, doc_t = (torch.from_numpy(x)[None].cuda() for x in (ids, pos, doc))
            model.hidden(ids_t, pos_t, model.make_mask(doc_t, T, pos_t))
            for li, layer in enumerate(model.layers):
                for o_ in offs:
                    sk[li] += layer.capture["k"][o_:o_ + nmax].double(); sv[li] += layer.capture["v"][o_:o_ + nmax].double()
        cnt += len(offs)
    for layer in model.layers:
        layer.capture = None
    mk = [(x / cnt).float() for x in sk]; mv = [(x / cnt).float() for x in sv]

    def score():
        b, _ = SC.fwd(model, [np.concatenate([[eos], e]) for e in score_u], [np.ones(len(e), bool) for e in score_u])
        return float(sum(x.sum() for x in b))
    res = dict(fit_units=cnt, score_units=len(score_u), score_events=int(sum(len(e) for e in score_u)), qat=spec)
    res["bits_none"] = score()
    for n in a.n:
        Q.set_kv_prefix(model, n)
        from safetensors import safe_open
        with safe_open(str(R / f"kvp_P{n}_start/ilogs_kv_prefix.safetensors"), "pt") as f:
            rnd = {k: f.get_tensor(k) for k in f.keys()}
        inits = {"random": [(rnd[f"model.layers.{i}.self_attn.kv_prefix.k"].cuda(), rnd[f"model.layers.{i}.self_attn.kv_prefix.v"].cuda()) for i in range(L)],
                 "mean": [(mk[i][:n], mv[i][:n]) for i in range(L)]}
        for nm, vals in inits.items():
            with torch.no_grad():
                for layer, (kk, vv) in zip(model.layers, vals):
                    layer.kv_prefix.k.copy_(kk / Q.KVPrefix.GAIN); layer.kv_prefix.v.copy_(vv / Q.KVPrefix.GAIN)
            b = score()
            res[f"P{n}_{nm}"] = dict(bits=b, pct_vs_none=round(100 * (b / res["bits_none"] - 1), 3))
            print(n, nm, res[f"P{n}_{nm}"], flush=True)
        for layer in model.layers:
            layer.kv_prefix = None
        model.config.pop("ilogs_kv_prefix", None)
        pick = a.pick if a.pick != "best" else min(inits, key=lambda x: res[f"P{n}_{x}"]["bits"])
        res[f"P{n}_pick"] = pick
        if pick == "mean":
            sd = {}
            for i in range(L):
                sd[f"model.layers.{i}.self_attn.kv_prefix.k"] = mk[i][:n].cpu().contiguous()
                sd[f"model.layers.{i}.self_attn.kv_prefix.v"] = mv[i][:n].cpu().contiguous()
            save_file(sd, str(R / f"kvp_P{n}_start/ilogs_kv_prefix.safetensors"),
                      metadata={"format": "pt", "init": f"data means of k (k_norm, no RoPE) and v (QAT) at positions 0..{n - 1}, {cnt} training units"})
            os.chmod(R / f"kvp_P{n}_start/ilogs_kv_prefix.safetensors", 0o644)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "fit.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res), flush=True)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("check")
    p = sp.add_parser("init"); p.add_argument("--n", type=int, nargs="+", default=[16, 8])
    p = sp.add_parser("fit"); p.add_argument("--n", type=int, nargs="+", default=[16, 8])
    p.add_argument("--fit-units", type=int, default=112); p.add_argument("--score-units", type=int, default=48)
    p.add_argument("--pick", default="best", choices=["best", "mean", "random"])
    a = ap.parse_args()
    dict(check=cmd_check, init=cmd_init, fit=cmd_fit)[a.cmd](a)


if __name__ == "__main__":
    main()
