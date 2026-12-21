"""v15: the int-v4 K4 path (research/compress/ilogs_research/finetune/intv4_k4_draft.py, unchanged) on an int-v3 build of the healed model.
PYTHONPATH=<repo> python -P v15_int.py vector <model.safetensors> <out.json>   test vector: the token rows of int_v3_full_test_vector.json
    (short, long) and the draft's split row (16,384 tokens, split_tokens on the full vector's long row), CPU and CUDA; the same rows under
    plain int-v3 (K8 global keys) on the same file for "differs_from_int_v3"
PYTHONPATH=<repo> python -P v15_int.py eval <model.safetensors> <src merged dir> <out.json>   intv3_ref's reference check with the K4 class
PYTHONPATH=<repo> python -P v15_int.py eval8 <model.safetensors> <src merged dir> <out.json>  the same with plain int-v3 (K8) vs the QAT forward without g=k4"""
import cProfile, json, sys
import torch
from ilogs_research.finetune import intv3_tools as R3; from ilogs_research.finetune import intv4_k4_draft as K
from ilogs.engine.intv2_ref import file_sha256, sha

cmd, model = sys.argv[1:3]
if cmd == "eval8":  # the same reference check on plain int-v3 (int8 global keys, the H100 path); the float side under the spec without g=k4
    from ilogs_research.finetune import qwen3 as Q
    _set = Q.set_qat
    Q.set_qat = lambda s: _set(",".join(x for x in s.split(",") if x != "g=k4") if s else s)
    R3.evaluate(type("A", (), dict(model=model, src=sys.argv[3], out=sys.argv[4], qat=None, sets="data/agent_logs/results/heldout_sets_ml.json", docs=3, segs=2)))
elif cmd == "eval":
    R3.IntV3 = K.IntV4K4  # evaluate() builds its integer model from this name
    R3.evaluate(type("A", (), dict(model=model, src=sys.argv[3], out=sys.argv[4], qat=None, sets="data/agent_logs/results/heldout_sets_ml.json", docs=3, segs=2)))
else:
    out = sys.argv[3]
    base = "data/agent_logs/results/v11/int_v3_full_test_vector.json"
    v3 = json.load(open(base))
    rows = dict(short=v3["short"]["tokens"], long=v3["long"]["tokens"], split=[K.split_tokens(v3, 16384)])
    raw = dict(short=(1, 0, 5, 0), long=(14, 0, 1500, 3), split=(14, 0, 16383, 7))
    m0 = K.IntV4K4(model, "cpu")
    vec = dict(model=model, model_sha256=file_sha256(model), format="ilogs-int-v4-k4 DRAFT (int-v3 file + K4 global keys, intv4_k4_draft.py)",
               token_rows=base + " (short, long); split = intv4_k4_draft.split_tokens(that file, n=16384, seed=15)",
               global_layers=[i for i, w in enumerate(m0.win) if w is None], F=K.F, group=K.GROUP, SH=[int(p["SH"]) for p in m0.layers],
               shk=[int(p["shk"]) for p in m0.layers],
               note="hashes as intv4_k4_draft.one_vector: embedding / residual_after_layers / logits (int32, Q.10) / bounds / k4_cache_sha256[layer] / "
                    "raw_record (the 200-byte record of one (layer, row, position, KV head)); split also has logits_per_2048_rows",
               **{n: dict(tokens=t, tokens_sha256=sha(torch.tensor(t))) for n, t in rows.items()})
    del m0
    keys = ("embedding", "residual_after_layers", "logits", "bounds", "k4_cache_sha256", "raw_record")
    for d in ("cuda", "cpu"):
        m = K.IntV4K4(model, d)
        for n, t in rows.items():
            vec[n][d] = K.one_vector(m, t, raw=raw[n])
            if n == "split":
                x = m.forward(torch.tensor(t, device=m.dev))
                lg = m.logits(x.reshape(-1, 1024))
                assert sha(lg, "<i4") == vec[n][d]["logits"]
                vec[n][d]["logits_per_2048_rows"] = [sha(lg[i:i + 2048], "<i4") for i in range(0, lg.shape[0], 2048)]
                del x, lg
            print(n, d, vec[n][d]["logits"][:16], flush=True)
            json.dump(vec, open(out, "w"), indent=1)
        del m
    vec["devices_agree"] = all(vec[n]["cuda"][k] == vec[n]["cpu"][k] for n in rows for k in keys) and vec["split"]["cuda"]["logits_per_2048_rows"] == vec["split"]["cpu"]["logits_per_2048_rows"]
    print("devices agree:", vec["devices_agree"], flush=True)
    m = R3.IntV3(model, "cuda")
    vec["differs_from_int_v3"] = {}
    for n, t in rows.items():
        per = []
        x = m.forward(torch.tensor(t, device=m.dev), per)
        vec["differs_from_int_v3"][n] = dict(logits=sha(m.logits(x.reshape(-1, 1024)), "<i4") != vec[n]["cuda"]["logits"],
                                             first_layer_differing=next((i for i, (a, b) in enumerate(zip(per, vec[n]["cuda"]["residual_after_layers"])) if a != b), None))
    print(vec["differs_from_int_v3"], flush=True)
    json.dump(vec, open(out, "w"), indent=1)
