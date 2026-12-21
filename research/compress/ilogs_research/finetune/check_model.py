"""Parity of research/compress/ilogs_research/finetune/qwen3.py with transformers' Qwen3ForCausalLM (report 02 Sec. 4): two benchmark texts are
cut into [EOS]+segment units, packed into one row (positions restart per unit, attention masked per unit), and the
packed model's NLL per token is compared with HF run on each unit separately (sdpa, bf16), for both attention paths
(flex, varlen, FA4, and FA4 with FP8 base matmuls; plus LoRA gradients of FA4 and FP8 against varlen). Also: the fused CE gradient against autograd through full logits, and merge_and_save() of a random LoRA
against the LoRA model (NLL per token).
Run on one GPU: python -m ilogs_research.finetune.check_model
"""
import glob, json, os, tempfile

import numpy as np
import torch
import torch.nn.functional as F

from ilogs_research.finetune import data as D
from ilogs_research.finetune.qwen3 import fused_ce, load, merge_and_save
from ilogs_research.finetune.train import MODEL, REPO


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(MODEL)
    texts = [open(f, encoding="utf-8").read() for f in sorted(glob.glob(str(REPO / "data/swe_chat/sample/*.jsonl")))[:2]]
    segs = [np.asarray(tok(t, add_special_tokens=False)["input_ids"][:3000], np.uint32) for t in texts]
    T = 8192
    units = np.array([[0, i, len(s)] for i, s in enumerate(segs)], np.int64)
    corpus = type("C", (), {"tokens": lambda self, f, o, n: segs[o][:n]})()
    ids, pos, doc, lab = (torch.from_numpy(x)[None].to(dev) for x in D.make_row(corpus, units, [0, 1], T, tok.eos_token_id))
    doc = doc.int()
    n_lab = (lab >= 0).sum().item()
    res = {}
    with torch.no_grad():
        hf = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(dev).eval()
        tot = 0
        for s in segs:
            x = torch.tensor([[tok.eos_token_id] + s.tolist()], device=dev)
            tot += F.cross_entropy(hf(x).logits[0, :-1].float(), x[0, 1:], reduction="sum").item()
        res["nll_hf"] = tot / n_lab
        del hf
        if os.environ.get("LP_FA4") == "1":  # varlen through FA4 (after the HF reference, which stays on stock SDPA)
            from torch.nn.attention import activate_flash_attention_impl
            activate_flash_attention_impl("FA4")
        for attn in ("flex", "varlen", "fa4", "fa4_fp8"):
            m = load(MODEL, r=8, alpha=8, device=dev, attn=attn.split("_")[0])
            if attn.endswith("fp8"):
                m.enable_fp8()
            h = m.hidden(ids, pos, m.make_mask(doc, T))
            res[f"nll_{attn}"] = fused_ce(h, m.embed, lab, 2048).item() / n_lab
            res[f"nll_rel_diff_{attn}"] = abs(res[f"nll_{attn}"] - res["nll_hf"]) / res["nll_hf"]
        # gradients of the LoRA parameters (random B so they are non-zero): fa4 and fa4_fp8 against varlen
        grads = {}
        import ilogs_research.finetune.qwen3 as Q
        for attn in ("varlen", "varlen_again", "flex", "fa4", "fa4_fp8", "fa4_fp8fwd", "fa4_fp8bwd", "varlen_autograd"):
            Q.LORA_EPILOGUE = attn != "varlen_autograd"  # varlen_autograd: LoRA through plain autograd (no addmm epilogues)
            torch.manual_seed(0)
            m = load(MODEL, r=8, alpha=8, device=dev, attn=attn.split("_")[0])
            for p in m.lora_parameters():
                if p.dim() == 2 and p.shape[1] == 8:
                    torch.nn.init.normal_(p, 0, 0.01)
            if "fp8" in attn:
                m.enable_fp8({"fp8": "all", "fp8fwd": "fwd", "fp8bwd": "bwd"}[attn.split("_")[1]])
            with torch.enable_grad():
                (fused_ce(m.hidden(ids, pos, m.make_mask(doc, T)), m.embed, lab, 2048) / n_lab).backward()
            grads[attn] = torch.cat([p.grad.flatten().float() for p in m.lora_parameters()])
        Q.LORA_EPILOGUE = True
        for attn in ("varlen_again", "flex", "fa4", "fa4_fp8", "fa4_fp8fwd", "fa4_fp8bwd", "varlen_autograd"):  # varlen_again: run-to-run noise floor
            res[f"lora_grad_rel_err_{attn}"] = ((grads[attn] - grads["varlen"]).norm() / grads["varlen"].norm()).item()
        res["lora_grad_rel_err_fa4_vs_flex"] = ((grads["fa4"] - grads["flex"]).norm() / grads["flex"].norm()).item()
    # fused CE gradient vs autograd through full logits
    hh = torch.randn(4096, m.config["hidden_size"], device=dev, dtype=torch.bfloat16, requires_grad=True)
    y = torch.randint(0, m.config["vocab_size"], (4096,), device=dev); y[::7] = -100
    fused_ce(hh, m.embed, y, 1024).backward(); g1 = hh.grad.clone(); hh.grad = None
    F.cross_entropy((hh @ m.embed.t()).float(), y, ignore_index=-100, reduction="sum").backward()
    res["ce_grad_rel_err"] = ((g1.float() - hh.grad.float()).norm() / hh.grad.float().norm()).item()
    # merge: random LoRA; NLL of the merged checkpoint (loaded with r=0) vs the LoRA model
    with torch.no_grad():
        for p in m.lora_parameters():
            p.normal_(0, 0.01)
        l1 = fused_ce(m.hidden(ids, pos, m.make_mask(doc, T)), m.embed, lab, 2048).item() / n_lab
        with tempfile.TemporaryDirectory(dir="/data20/chandan.singh/cache") as d:
            merge_and_save(m, MODEL, d)
            m2 = load(d, r=0, device=dev, attn="varlen")
            l2 = fused_ce(m2.hidden(ids, pos, m2.make_mask(doc, T)), m2.embed, lab, 2048).item() / n_lab
        res["nll_lora"], res["nll_merged"] = l1, l2
        res["merge_nll_rel_diff"] = abs(l1 - l2) / l1
    res["ok"] = (max(res["nll_rel_diff_flex"], res["nll_rel_diff_varlen"], res["nll_rel_diff_fa4"]) < 3e-3 and res["ce_grad_rel_err"] < 2e-2
                 and res["merge_nll_rel_diff"] < 3e-3)
    print("CHECK", json.dumps(res))


if __name__ == "__main__":
    main()
