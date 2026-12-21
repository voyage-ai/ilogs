"""Check that a platform's fp32 matmul is exact on integer matrices whose row L2 norms multiply to <= 2^24
(Fable's C2 bound): every backend available here against an int64 reference. Usage: python gemm_exact_check.py"""
import numpy as np

rng = np.random.default_rng(0)


def mats(M, K, N, bound=2 ** 24, kind="rand"):
    """X [M, K], W [N, K] integer-valued fp32 with ||x_i|| * ||w_j|| <= bound."""
    W = rng.standard_normal((N, K))
    if kind == "heavy":  # few large entries
        W *= rng.random((N, K)) ** 8
    W = np.round(W / np.linalg.norm(W, axis=1, keepdims=True) * (2 ** 12 - np.sqrt(K)))
    X = rng.standard_normal((M, K))
    X[: min(M, N)] = W[: min(M, N)]  # rows parallel to weight rows: partial sums near the bound
    X = np.round(X / np.linalg.norm(X, axis=1, keepdims=True) * (bound / 2 ** 12 - np.sqrt(K)))
    assert (np.linalg.norm(X, axis=1)[:, None] * np.linalg.norm(W, axis=1)[None] <= bound).all()
    return X.astype(np.float32), W.astype(np.float32)


def ref(X, W):
    return X.astype(np.int64) @ W.astype(np.int64).T


def backends():
    out = {"numpy": lambda X, W: X @ W.T}
    try:
        import torch
        torch.backends.cuda.matmul.allow_tf32 = False
        out["torch-cpu"] = lambda X, W: (torch.from_numpy(X) @ torch.from_numpy(W).T).numpy()
        if torch.cuda.is_available():
            out["torch-cuda"] = lambda X, W: (torch.from_numpy(X).cuda() @ torch.from_numpy(W).cuda().T).cpu().numpy()
        if torch.backends.mps.is_available():
            out["torch-mps"] = lambda X, W: (torch.from_numpy(X).to("mps") @ torch.from_numpy(W).to("mps").T).cpu().numpy()
    except ImportError:
        pass
    try:
        import mlx.core as mx
        def f(X, W, dev):
            with mx.stream(dev):
                y = mx.array(X) @ mx.array(W).T
                mx.eval(y)
            return np.array(y)
        out["mlx-gpu"] = lambda X, W: f(X, W, mx.gpu)
        out["mlx-cpu"] = lambda X, W: f(X, W, mx.cpu)
    except ImportError:
        pass
    return out


SHAPES = [(1, 1024, 3072), (7, 1024, 2048), (512, 1024, 3072), (64, 3072, 1024), (300, 1024, 4096), (2048, 3072, 1024)]


def run(only=None):
    """{backend: {mismatches, outputs, control_2_27_mismatches}} for every backend available (or those in only)."""
    global rng
    res = {}
    for name, fn in backends().items():
        if only and name not in only:
            continue
        rng = np.random.default_rng(0)  # same matrices for every backend
        bad = tot = 0
        for (M, K, N) in SHAPES:
            for kind in ("rand", "heavy"):
                X, W = mats(M, K, N, kind=kind)
                R = ref(X, W)
                Y = fn(X, W)
                bad += int((Y.astype(np.int64) != R).sum() + (Y != np.round(Y)).sum()); tot += R.size
        # control: 8x over the bound must break somewhere, or the test is too weak
        X, W = mats(512, 3072, 1024, bound=2 ** 27); R = ref(X, W); Y = fn(X, W)
        ctrl = int((Y.astype(np.int64) != R).sum())
        print(f"{name:11s} mismatches {bad} of {tot} at the 2^24 bound; control at 2^27: {ctrl} mismatches", flush=True)
        res[name] = dict(mismatches=bad, outputs=tot, control_2_27_mismatches=ctrl)
    return res


if __name__ == "__main__":
    import json, sys
    r = run()
    if "--json" in sys.argv:
        json.dump(r, open(sys.argv[sys.argv.index("--json") + 1], "w"), indent=1)
