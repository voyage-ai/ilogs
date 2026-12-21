"""Where does induction lookup coding spend its time? cProfile over one encode."""
import cProfile, pstats, sys, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from ilogs import ArithmeticCoder

torch.set_num_threads(4)
name = sys.argv[1] if len(sys.argv) > 1 else "gpt2"
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).eval()
tok = AutoTokenizer.from_pretrained(name)
coder = ArithmeticCoder(model, tok, induction_lookup=16)
text = open("data/sample_texts/Apache_2k.log").read()[:8000]
coder.compress(text[:500])  # warm up
pr = cProfile.Profile(); t = time.perf_counter(); pr.enable()
coder.compress(text)
pr.disable(); print(f"total {time.perf_counter() - t:.2f}s")
st = pstats.Stats(pr); st.sort_stats("tottime").print_stats(14)
