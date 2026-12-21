"""Check Tuner.score (v16.2 slice check) against the guard study's int_bits: untuned and tuned bits must match exactly."""
import cProfile  # noqa: F401  (data/agent_logs has a profile.py)
import glob, sys, time  # noqa: E401
sys.path.insert(0, "/data/chandan.singh/misc/ilogs/research/compress/data/agent_logs/results/v16_gains/guard")
import v16_guard_eval as G  # noqa: E402
from ilogs_research.finetune import archive_gains as AG  # noqa: E402
fs = sorted(glob.glob("/data20/chandan.singh/data/heldout_engine/syslog/*elastic*.txt"))[:6]
texts = [open(f, errors="replace").read() for f in fs]
tn = AG.Tuner(G.INT)
d, _ = tn.tune(texts, sample_bytes=2_000_000, epochs=1, lr=4e-3)
st, b, _ = AG.stream_of_texts(tn.tok, texts, G.S)
segs = AG.segments(st, G.S)
for name, dd in (("untuned", None), ("tuned", d)):
    t = time.time(); a = tn.score(texts, dd, S=G.S, tmp_dir="/data20/chandan.singh/runs/v16_gains"); ts = time.time() - t
    p = "/data20/chandan.singh/runs/v16_gains/test_score.safetensors"
    AG.save_int(AG.apply(tn.tensors, dd) if dd else tn.tensors, AG.load_int(G.INT)[1], p)
    ref = G.score(p, {"x": segs}, tn.eos)["x"]
    print(name, "bytes", b, "score", a, "ref", ref, "equal", a == ref, f"{ts:.2f}s")
    assert a == ref
print("ok")
