"""Model-free simulation of the induction lookup protocol: forwards and estimated
time for drafter variants. Cost model (GPT-2, measured): 8.8 ms for a
1-token forward, 13.5 ms for 2..16 tokens, 20.6 ms for 17..32."""
import sys
from transformers import AutoTokenizer
from ilogs.cpu.induction_lookup import Drafter

def cost(rows):
    return 8.8 if rows == 1 else 13.5 if rows <= 16 else 20.6

def simulate(tokens, make):
    d = make(); t = 0.0; forwards = 0
    while len(d.tokens) < len(tokens):
        done = len(d.tokens)
        draft = d.draft(len(tokens) - done - 1)
        rows = 1 + len(draft); forwards += 1; t += cost(rows)
        for row in range(rows):
            tok = tokens[done + row]
            d.append(tok)
            if row == 0:
                d.record(bool(draft) and tok == draft[0])
            if row >= len(draft) or tok != draft[row] or len(d.tokens) == len(tokens):
                break
    return forwards, t / 1e3

if __name__ == "__main__":
    import importlib
    variants = importlib.import_module(sys.argv[1]).VARIANTS if len(sys.argv) > 1 else {"current K=16": lambda: Drafter(15)}
    for model in ["gpt2", "HuggingFaceTB/SmolLM2-135M"]:
        tok = AutoTokenizer.from_pretrained(model)
        for f in ["Apache_2k.log", "HDFS_2k.log", "Linux_2k.log", "OpenSSH_2k.log"]:
            ids = tok.encode(open("data/sample_texts/" + f).read()[:8000])
            res = " | ".join(f"{name}: {fw} fwd {s:.1f}s" for name, mk in variants.items() for fw, s in [simulate(ids, mk)])
            print(model.split("/")[-1], f, len(ids), res, flush=True)
