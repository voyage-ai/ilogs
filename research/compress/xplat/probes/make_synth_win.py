"""Synthetic per-layer-window int-v3 file (a test model for lo8_512-style files, not one that compresses well): the int-v3
file --src with meta "windows" (W per layer, 0 = global; the key intv3_ref.py build writes from config ilogs_windows) where
the lowest --n windowed layers get window --w and the rest keep the file's window.

    python xplat/probes/make_synth_win.py --src <model.safetensors> --out <dir>/model.safetensors [--n 8 --w 512]
"""
import argparse, hashlib, json, os

from safetensors import safe_open
from safetensors.torch import save_file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=8); ap.add_argument("--w", type=int, default=512)
    a = ap.parse_args()
    with safe_open(a.src, "pt") as f:
        md = dict(f.metadata()); meta = json.loads(md["ilogs"]); t = {k: f.get_tensor(k) for k in f.keys()}
    w = meta["window"]; L = meta["layers"]
    wl = sorted(w["windowed_layers"])
    ws = [(a.w if i in wl[:a.n] else w["window"]) if i in wl else 0 for i in range(L)]
    meta["windows"] = ws; meta["window_sinks"] = w["sinks"]
    md["ilogs"] = json.dumps(meta)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    save_file(t, a.out, metadata=md)
    print("windows", ws, "sha256", hashlib.sha256(open(a.out, "rb").read()).hexdigest())


if __name__ == "__main__":
    main()
