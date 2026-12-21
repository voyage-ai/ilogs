"""attn_sink (report 01b sink experiment): sliding-window attention that also always attends to the first S positions
(attention sinks, as ilogs-cpu-v1's shift_sink), for vLLM 0.31's Triton attention backend (TRITON_ATTN).

vLLM's sliding window drops the first tokens of a long segment, and report 01 showed that a window without sinks loses
about a third of the ratio on CPU (enwik8 9.17 -> 6.17) while 4 sinks keep it (9.16). vLLM has a prefix + window mask
(R-SWA), but its Triton path then reads every KV tile (no pruning), so it would not be faster. install(S) patches, in this
process (VllmCoder runs vLLM with VLLM_ENABLE_V1_MULTIPROCESSING=0):

1. the Triton sliding-window mask: key k is visible to query q when q - k < W or k < S (causal as before), in both the
   score mask and the V-row zeroing;
2. the tile loop of kernel_unified_attention: when the window's first tile is past tile 0, tile 0 is visited first, then
   the window's tiles (the 2D kernel; batch invariance always selects it). Tiles are aligned to absolute positions, so
   prefill (zip) and decode (unzip) see the same unmasked keys per row;
3. the sliding-window KV manager: the first ceil(S / block_size) blocks of a request are never freed, and the admission
   cap per request counts them.

Patched modules are written to a temporary directory and loaded in place of the originals (Triton needs the source on
disk). Call install(S) before vLLM imports the Triton backend (before LLM()); the model must be run with a sliding window
(hf_overrides sliding_window and layer_types) and attention_config {"backend": "TRITON_ATTN"}.
"""
import importlib.util
import math
import sys
import tempfile

_H = "vllm.v1.attention.ops.triton_attention_helpers"
_U = "vllm.v1.attention.ops.triton_unified_attention"
_installed = None


def _sub(src, old, new, name):
    if src.count(old) != 1:
        raise RuntimeError(f"attn_sink: {name}: expected one match, found {src.count(old)} (vLLM version changed?)")
    return src.replace(old, new)


def _load(name, src, d):
    path = f"{d}/{name.rsplit('.', 1)[1]}.py"
    with open(path, "w") as f:
        f.write(src)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    old = sys.modules.get(name)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    if old is not None:  # point modules that imported names from the original at the patched objects
        for m in list(sys.modules.values()):
            if m is None or m is mod or not getattr(m, "__name__", "").startswith("vllm"):
                continue
            for k, v in list(vars(m).items()):
                if getattr(old, k, None) is v and hasattr(mod, k) and callable(v):
                    setattr(m, k, getattr(mod, k))
    return mod


def install(sink=4):
    """Patch vLLM (once per process) so sliding-window layers also attend to positions < sink."""
    global _installed
    sink = int(sink)
    if _installed is not None:
        if _installed != sink:
            raise RuntimeError(f"attn_sink already installed with sink={_installed}")
        return
    if not 1 <= sink <= 16:  # tile 0 must hold every sink position (TILE_SIZE >= 16)
        raise ValueError("sink must be 1..16")
    d = tempfile.mkdtemp(prefix="ilogs_sink_")
    hspec, uspec = importlib.util.find_spec(_H), importlib.util.find_spec(_U)
    hsrc, usrc = open(hspec.origin).read(), open(uspec.origin).read()
    hsrc = _sub(hsrc, "        else:\n            seq_mask = seq_mask & sw_left\n",
                f"        else:\n            seq_mask = seq_mask & (sw_left | (seq_offset[None, :] < {sink}))\n", "mask")
    _load(_H, hsrc, d)
    usrc = _sub(usrc, "    for j in range(loop_lo, loop_hi):\n        seq_offset = j * TILE_SIZE + offs_t\n",
                "    if SLIDING_WINDOW > 0:\n"
                "        sink_extra = tl.where(loop_lo > 0, 1, 0)\n"
                "    else:\n"
                "        sink_extra = loop_lo * 0\n"
                "    for jj in range(loop_lo - sink_extra, loop_hi):\n"
                "        j = tl.where(jj < loop_lo, 0, jj)\n"
                "        seq_offset = j * TILE_SIZE + offs_t\n", "loop")
    usrc = _sub(usrc, "            elif USE_CAUSAL:\n                sw_mask_v = dist < SLIDING_WINDOW\n",
                f"            elif USE_CAUSAL:\n                sw_mask_v = (dist < SLIDING_WINDOW) | (seq_offset[:, None] < {sink})\n",
                "v mask")
    _load(_U, usrc, d)

    from vllm.v1.core import single_type_kv_cache_manager as M
    from vllm.v1 import kv_cache_interface as K
    rm = M.SingleTypeKVCacheManager._remove_blocks_in_range
    adm = K.SlidingWindowSpec.max_admission_blocks_per_request

    def _remove(self, request_id, first_block, last_block):
        return rm(self, request_id, max(first_block, math.ceil(sink / self.block_size)), last_block)

    def _admission(self, max_in_flight_tokens, max_model_len):
        return min(adm(self, max_in_flight_tokens, max_model_len) + math.ceil(sink / self.block_size),
                   math.ceil(max_model_len / self.block_size) + 1)

    M.SlidingWindowManager._remove_blocks_in_range = _remove
    K.SlidingWindowSpec.max_admission_blocks_per_request = _admission
    _installed = sink
