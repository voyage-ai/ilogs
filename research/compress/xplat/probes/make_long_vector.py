"""Test vector with a long real row: the model's own vector with its "long" set replaced by --T tokens of a real text
(first token 151643, the archive start token), bounds from the CPU reference iv3.py (the spec port). Metal rows mode
(iv2_metal.py <model> <vector> rows) then decodes that row through every window wrap up to position T.

    python xplat/probes/make_long_vector.py --model <int-v3 file> --vector <its vector> --text <file> --tokenizer <tokenizer.json>
        --T 8192 --out <vector>
"""
import argparse, json, os, sys, time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import iv3  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--vector", required=True)
    ap.add_argument("--text", required=True); ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--T", type=int, default=8192); ap.add_argument("--skip", type=int, default=0, help="text bytes to skip")
    ap.add_argument("--rows", type=int, default=1, help="long rows of T tokens each (consecutive text): with 2 slots in rows mode "
                    "the third row reuses a slot whose rings have wrapped")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(a.tokenizer)
    full = tk.encode(open(a.text, encoding="utf-8", errors="replace").read()[a.skip:a.skip + 8 * a.T * a.rows]).ids
    rows = [[151643] + full[i * (a.T - 1):(i + 1) * (a.T - 1)] for i in range(a.rows)]
    assert all(len(r) == a.T for r in rows), [len(r) for r in rows]
    m = iv3.IntV3M(a.model, "cpu")
    t0 = time.time()
    out = iv3.one_vector(m, rows)
    print(f"CPU reference over {a.T} tokens: {time.time() - t0:.1f} s", flush=True)
    V = json.load(open(a.vector))
    V["long"] = dict(tokens=rows, cpu=out, note=f"real text {os.path.basename(a.text)} from byte {a.skip}, {a.rows} x {a.T} tokens "
                     "(xplat/probes/make_long_vector.py)")
    json.dump(V, open(a.out, "w"))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
