"""Named ilogs coder versions, so experiments compare against a fixed reference and report rows can be labelled by name.

A version pins everything that changes the compressed bytes or the speed: model, precision, coder settings. Add a new
version (ilogs-gpu-v2, ...) instead of editing an old one, so earlier results stay comparable.

    from ilogs_research.versions import VERSIONS, build
    coder = build("ilogs-cpu-v1")
"""

# Every v1 version first applies ilogs_research.minify.minify_exact: JSONL inputs are minified when unminify restores them exactly (one
# flag bit tells unzip to unminify); other inputs are coded as they are.
VERSIONS = {
    # SmolLM2-135M in fp32 on CPU, one input at a time: one-forward zip, cache shift instead of rebuilds, first 4 tokens kept
    # as an attention sink, 8,192-token window (report 01 Sec. 1.7; result config "cpu_v1" of data/benchmarks/long_bench.py)
    "ilogs-cpu-v1": dict(kind="cpu", model="HuggingFaceTB/SmolLM2-135M", precision="fp32",
                         codec=dict(window=8192, parallel_zip=True, shift=True, sink=4), minify=True, bench_config="cpu_v1"),
    # Qwen3-0.6B-Base, weights and activations quantized to FP8 by vLLM at load, vLLM 0.31.0 batch-invariant, independent
    # segments of 8,192 tokens in one batch, no speculative unzip (report 01 Table 1 reference GPU row)
    "ilogs-gpu-v1": dict(kind="gpu", model="Qwen/Qwen3-0.6B-Base", quantization="fp8", vllm="0.31.0",
                         coder=dict(segment=8192, budget=16384, max_num_seqs=1024, prime=0, spec=0), minify=True,
                         bench_tag="Qwen3-0.6B-Base@fp8", bench_segment=8192, bench_flags="--minify"),
    # ilogs-gpu-v1 plus faster unzip and zip (report 01b Sec. 7: ideas N1, N2, N3 and ZN2; not ZN1). Same bytes as v1 when
    # n3 = 0 (v1 decodes them and v2 decodes v1's); hyperparameters: segment length and n3, the extra fraction of segments
    # that zip spends on equal simulated unzip rounds (0.25: faster unzip of long segments for a lower ratio).
    "ilogs-gpu-v2": dict(kind="gpu", model="Qwen/Qwen3-0.6B-Base", quantization="fp8", vllm="0.31.0",
                         coder=dict(segment=8192, budget=16384, max_num_seqs=1024, prime=0, spec=8, drafter="c", skip_pad=True,
                                    zn2_zip=True, zn2_unzip=True, host_batch=True, sparse_mask=True, n3=0.25,
                                    gpu_memory_utilization=0.92,
                                    runtime={"compilation_config": {"max_cudagraph_capture_size": 2304}}),
                         minify=True, bench_tag="Qwen3-0.6B-Base@fp8", bench_segment=8192),
    # ilogs-gpu-v2 with the same bytes, faster on the same GPU (report 01b): fused-cdf (Triton CDF kernels), zip-defer (zip
    # bounds of all streams per step, kept on the GPU), gpu-range (the range decoder on the GPU) and gpu-draft (the n-gram
    # drafter on the GPU), so no zip or unzip step waits for the host; fast-cuts (eq-rounds cuts in 0.1 s) is always on.
    "ilogs-gpu-v3": dict(kind="gpu", model="Qwen/Qwen3-0.6B-Base", quantization="fp8", vllm="0.31.0",
                         coder=dict(segment=8192, budget=16384, max_num_seqs=1024, prime=0, spec=8, drafter="c", skip_pad=True,
                                    zn2_zip=True, zn2_unzip=True, host_batch=True, sparse_mask=True, n3=0.25,
                                    fused_cdf=True, zip_defer=True, gpu_range=True, gpu_draft=True,
                                    gpu_memory_utilization=0.92,
                                    runtime={"compilation_config": {"max_cudagraph_capture_size": 2304}}),
                         minify=True, bench_tag="Qwen3-0.6B-Base@fp8", bench_segment=8192),
    # ilogs-gpu-v3 plus dedup (report 01b): every long repeat (M = 24 tokens at segments of at most 2,048 tokens, else 32,
    # or 128 when its source is already in the segment's context) becomes a copy (gap, distance, length; LZMA2) and is
    # removed before segmentation, so the LLM codes fewer tokens. Not the same bytes as v3; no change to the model.
    "ilogs-gpu-v4": dict(kind="gpu", model="Qwen/Qwen3-0.6B-Base", quantization="fp8", vllm="0.31.0",
                         coder=dict(segment=8192, budget=16384, max_num_seqs=1024, prime=0, spec=8, drafter="c", skip_pad=True,
                                    zn2_zip=True, zn2_unzip=True, host_batch=True, sparse_mask=True, n3=0.25,
                                    fused_cdf=True, zip_defer=True, gpu_range=True, gpu_draft=True, dedup="auto",
                                    gpu_memory_utilization=0.92,
                                    runtime={"compilation_config": {"max_cudagraph_capture_size": 2304}}),
                         minify=True, bench_tag="Qwen3-0.6B-Base@fp8", bench_segment=8192),
    # ilogs-gpu-v4 plus (report 01b): hoist (JSON lines text: long string values move after the structure, decoded, so
    # escapes are not coded; ilogs/archive/hoist.py, T = 64 characters; other text is unchanged), columnar copies (gap, distance
    # and length streams coded apart) and frame2 (lighter segment framing), and spec_chunk (vLLM's rejection sampler
    # keeps a speculative step's logits in one chunk, so the coder runs once per step; same bytes, needs gpu memory
    # 0.85 for the extra logits copy). No change to the model.
    "ilogs-gpu-v5": dict(kind="gpu", model="Qwen/Qwen3-0.6B-Base", quantization="fp8", vllm="0.31.0",
                         coder=dict(segment=8192, budget=16384, max_num_seqs=1024, prime=0, spec=8, drafter="c", skip_pad=True,
                                    zn2_zip=True, zn2_unzip=True, host_batch=True, sparse_mask=True, n3=0.25,
                                    fused_cdf=True, zip_defer=True, gpu_range=True, gpu_draft=True, dedup="auto",
                                    hoist=64, dedup_cols=True, frame2=True, spec_chunk=2 ** 33,
                                    gpu_memory_utilization=0.85,
                                    runtime={"compilation_config": {"max_cudagraph_capture_size": 2304}}),
                         minify=True, bench_tag="Qwen3-0.6B-Base@fp8", bench_segment=8192),
    # ilogs-gpu-v5 with the model replaced by ilogs-lm-0.01 (report 01b Sec. 8): a 12-layer prune of Qwen3-0.6B-Base
    # fine-tuned on agent logs plus FineWeb-Edu and healed with distillation (finetune session; kept layers in its
    # config.json), FP8 at load as before. Plain unzip is 1.8-2.1x faster than v5 at 2,048-16,384 tokens; the ratio is
    # lower (PairLogsLong -4 to -10%, enwik8 -15%). Dedup thresholds move to M = 48, near = 192 (better than "auto" with
    # this model: PairLogsLong +3-4%); hoist, columnar copies, frame2 and speculative unzip (spec 8, n-gram drafter)
    # stay. n3 pays more here than with v5 (unzip is host-bound: vLLM's scheduler is about 42% of host time), so
    # n3 = 0.5 is the default; hyperparameters: segment (at most 8,192, the model's training length) and n3. The draft
    # head (research/compress/ilogs_research/gpu_head.py, coder option draft_head) is not part of v6: it cuts rounds 1.25x but costs about 3 ms per
    # round.
    "ilogs-gpu-v6": dict(kind="gpu", model="/data20/chandan.singh/models/ilogs-lm-0.01", quantization="fp8", vllm="0.31.0",
                         coder=dict(segment=8192, budget=16384, max_num_seqs=1024, prime=0, spec=8, drafter="c", skip_pad=True,
                                    zn2_zip=True, zn2_unzip=True, host_batch=True, sparse_mask=True, n3=0.5,
                                    fused_cdf=True, zip_defer=True, gpu_range=True, gpu_draft=True, dedup=48, dedup_near=192,
                                    hoist=64, dedup_cols=True, frame2=True, spec_chunk=2 ** 33,
                                    gpu_memory_utilization=0.85,
                                    runtime={"compilation_config": {"max_cudagraph_capture_size": 2304}}),
                         minify=True, bench_tag="ilogs-lm-0.01@fp8", bench_segment=8192),
    # ilogs-gpu-v6 with ilogs-lm-0.02 (14 layers, same recipe as 0.01; finetune job 2661480). Full benchmark against v5
    # in the same jobs: results/v6_full (report 01b Sec. 8); ilogs-gpu-v8 runs this model without vLLM.
    "ilogs-gpu-v7": dict(kind="gpu", model="/data20/chandan.singh/models/ilogs-lm-0.02", quantization="fp8", vllm="0.31.0",
                         coder=dict(segment=8192, budget=16384, max_num_seqs=1024, prime=0, spec=8, drafter="c", skip_pad=True,
                                    zn2_zip=True, zn2_unzip=True, host_batch=True, sparse_mask=True, n3=0.5,
                                    fused_cdf=True, zip_defer=True, gpu_range=True, gpu_draft=True, dedup=48, dedup_near=192,
                                    hoist=64, dedup_cols=True, frame2=True, spec_chunk=2 ** 33,
                                    gpu_memory_utilization=0.85,
                                    runtime={"compilation_config": {"max_cudagraph_capture_size": 2304}}),
                         minify=True, bench_tag="ilogs-lm-0.02@fp8", bench_segment=8192),
    # ilogs-gpu-v7's model and coder settings without vLLM (report 01b Sec. 9): ilogs/engine/qwen3.py runs ilogs-lm-0.02 with its
    # own Triton kernels (bf16 weights, fixed tiles, so zip, plain unzip and speculative verify compute the same bits), an
    # FP8 KV cache, fused norms and split-K GEMMs, and ilogs/engine/coder.py runs each unzip step as one CUDA graph. Full
    # 1 MB benchmark against v7 in the same jobs (results/v8_full): the same ratio within 0.1%, unzip 1.58x to 2.24x faster
    # without speculation and up to 2.9x with spec3 + n3 0.5; zip 0.63x to 1.17x as fast (slower at long segments); about
    # 2 s to start instead of vLLM's 40 s. Not the bytes of v7 (FP8 KV cache, bf16 weights). Hyperparameters: segment (at
    # most 8,192), spec (n-gram drafts per step: 0, 2 or 3; speed only, the bytes do not change; 2 is fastest at 2,048
    # tokens, 3 at 8,192) and n3 (0.5 by default as in v6 and v7; 0 keeps the full ratio).
    "ilogs-gpu-v8": dict(kind="engine", model="/data20/chandan.singh/models/ilogs-lm-0.02",
                         coder=dict(segment=8192, spec=3, n3=0.5, kv="fp8", fuse=True, split_gemm=True, kv_gb=55.0,
                                    dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                         minify=True, bench_tag="ilogs-lm-0.02@eng", bench_segment=8192),
    # v8's engine with a new model (defined 2026-12-07 at the user's ask for a v9 soon; report 01b Sec. 10): ilogs-lm-0.03 =
    # the finetune session's s2_main (report 02): 18 of Qwen3-0.6B-Base's 28 layers (keep_drop10, cut from the base weights),
    # 8 KV heads, 15,000 steps on units of 512 to 32,768 tokens with KD 0.5 to the base, QAT (K and V FP8 e4m3, int8
    # weights, exported as bf16) from 75%; it keeps gaining past 16k, where lm-0.02 collapses, so segments go to 32,768.
    # Engine changes since v8 (same bytes for this model): unzip tiles of 16 attention rows (Qwen3Engine.qdec), int64 slot
    # offsets, drafts per step chosen at run time from 0 to 3 (spec_adapt; speed only). n3 = 0 (full ratio). The hybrid
    # (windowed) version of this model, healed from it, is ilogs-gpu-v10.
    "ilogs-gpu-v9": dict(kind="engine", model="/data20/chandan.singh/models/ilogs-lm-0.03",
                         coder=dict(segment=32768, spec=3, spec_adapt=True, n3=0.0, kv="fp8", fuse=True, split_gemm=True,
                                    kv_gb=55.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                         minify=True, bench_tag="ilogs-lm-0.03@eng", bench_segment=32768),
    # ilogs-gpu-v10 (2026-12-08): ilogs-lm-0.03h, the local/global hybrid healed 3,000 steps from lm-0.03: stored layers
    # 1, 6, 8 and 13 global, the other 14 a sliding window of 1,024 keys plus 4 sinks (config.json "ilogs_window", read by
    # the engine); windowed layers keep a ring cache (ring_rows 256, the coder's default with windows). Exact on the engine
    # (results/v8_engine engine_check, 0 of 4,804 rows differ); benchmark in results/v10_full (report 01b Sec. 10.2).
    "ilogs-gpu-v10": dict(kind="engine", model="/data20/chandan.singh/models/ilogs-lm-0.03h",
                          coder=dict(segment=32768, spec=3, spec_adapt=True, n3=0.0, kv="fp8", fuse=True, split_gemm=True,
                                     kv_gb=55.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          minify=True, bench_tag="ilogs-lm-0.03h@eng", bench_segment=32768),
    # ilogs-gpu-v11 (2026-12-08): ilogs-lm-0.04h, a 20-layer hybrid (stored layers 1, 6, 8 and 14 global, base layers 1, 6, 11, 21; its
    # config.json "ilogs_window": 4 global + 16 windowed layers of 1,024 keys plus 4 sinks) healed 12,000 steps with
    # Python source added to the code domain, fp8 K/V + int8 weight QAT from 75% (finetune run s2_l20h). Held-out bits per
    # byte against v10 (finetune heldout_eval): agent -1.6% / -1.3% (8K / 32K), syslog -0.6 / -0.9, Python code -3.9 / -4.1,
    # other code -2.1 / -2.3, JSON -0.9 / -1.1, FineWeb -1.4 / -1.4. Exact on the engine (engine_check: 0 rows differ);
    # benchmark in results/v11_full (report 01b Sec. 10.3).
    "ilogs-gpu-v11": dict(kind="engine", model="/data20/chandan.singh/models/ilogs-lm-0.04h",
                          coder=dict(segment=32768, spec=3, spec_adapt=True, n3=0.0, kv="fp8", fuse=True, split_gemm=True,
                                     kv_gb=55.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          minify=True, bench_tag="ilogs-lm-0.04h@eng", bench_segment=32768),
    # ilogs-gpu-v12 (2026-12-08): the integer version. ilogs-int-v2-l20h = ilogs-lm-0.04h healed 5,000 more steps with
    # integer QAT (int8 K/V on a static grid, int8 GEMM inputs, q as int16) and converted by ilogs/engine/intv2_ref.py to
    # the ilogs-int-v2 format: every operation of the model and of the CDF is integer arithmetic, so the coded bits are the
    # same on any device. Run by the CUDA int-v2 engine (ilogs/engine_intv2*.py, EngineCoder int_model=); config.json and
    # the tokenizer come from ilogs-lm-0.04h. Against v11 in the same job (results/v12_int, 1 MB parts at 8,192): ratio
    # -0.07% enwik8, +0.04% PairLogs, -0.01% held-out code; unzip 1.11-1.19x and zip 1.45-1.53x v11's time on the H100.
    # Exact: the CUDA engine equals the int64 reference; zipped on the H100 and unzipped on a MacBook CPU
    # (data/benchmarks/intv2_xdevice.py), the tokens come back identical. Segment 8,192 until longer segments are benched.
    "ilogs-gpu-v12": dict(kind="engine", model="/data20/chandan.singh/models/ilogs-lm-0.04h",
                          coder=dict(segment=8192, int_model="/data20/chandan.singh/models/ilogs-int-v2-l20h/model.safetensors",
                                     zip_rows=2048, kv_gb=40.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          minify=True, bench_tag="ilogs-lm-0.04h@eng", bench_segment=8192),
    # ilogs-gpu-v13 (2026-12-08): v12's integer model on a faster integer engine, same bits per segment. Zip calls of
    # 16,384 rows (v12: 2,048), int8 GEMM tiles 128x64x128 for calls of 512+ rows (8-10% of the zip forward), tokenization
    # in ~64 KB pieces cut after newlines on all cores (identical tokens, 3.5-4x faster) and batched detokenization (both
    # in VllmCoder, so all engine versions gain), 32K segments with the adaptive n-gram drafter as v11 (the user allows
    # longer segments). portable: the container fingerprint holds the int model's sha256 instead of the GPU name and engine
    # (v12 files claim H100 only although they decode anywhere; found by the ilogs-mac session). Benchmark in results/v13_full (report 01b Sec. 10.3).
    "ilogs-gpu-v13": dict(kind="engine", model="/data20/chandan.singh/models/ilogs-lm-0.04h",
                          coder=dict(segment=32768, spec=3, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v2-l20h/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=55.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          minify=True, bench_tag="ilogs-lm-0.04h@eng", bench_segment=32768),
    # v14: the healed ilogs-int-v3 model (pruned vocabulary p1, tied int8 head, static int8 attention-output inputs, int8 q per
    # row; finetune heal 10,000 steps, gate passed) on the int-v3 CUDA engine, with v17's engine fixes (int8 KV slot sizing,
    # logits buffer slices, shared scratch and graph pool); v13's coder settings. Same jobs vs v13 (data/benchmarks/results/v14_full):
    # ratio +0.20% to +0.50%, zip -12% to -16%, unzip -6% to +6.5%; exact on H100 and the MacBook (CPU, MPS, Metal)
    "ilogs-gpu-v14": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/v14_heal/merged",
                          coder=dict(segment=32768, spec=3, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-l20h-p1/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=55.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          minify=True, bench_tag="merged@eng", bench_segment=32768),
    # v14.1: v14 with the full Qwen vocabulary restored (151,669 ids; ilogs-int-v3-l20h-full, exact against
    # int_v3_full_test_vector.json on CUDA, data/benchmarks/results/v14_int/intv3_full_check.json) and a heal that adds
    # permissively licensed system logs (finetune mix v3). Gate: every eval set better than v14, v12 int and v11 float at 8K
    # and 32K (multilingual -8.7% bits per byte vs v14). Same jobs vs v14 (results/v141_full): ratio +0.02% to +0.15%, zip +2-3%,
    # unzip -0.2% to +2% (the 151K-row head)
    "ilogs-gpu-v14.1": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/v141_heal/merged",
                            coder=dict(segment=32768, spec=3, spec_adapt=True, n3=0.0,
                                       int_model="/data20/chandan.singh/models/ilogs-int-v3-l20h-full/model.safetensors",
                                       zip_rows=16384, portable=True, kv_gb=55.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                            minify=True, bench_tag="merged@eng", bench_segment=32768),
    # v15: v14.1's model and coder; inputs of a chunk (up to 1 GB) go into one archive (ilogs/archive/gb.py): copies of 64+
    # tokens (192+ within 32K tokens) found over the whole chunk, the residual of each input coded as in v14.1 without its own
    # dedup, copies expanded after decode (no new dependencies). 64 MB: AgentTrove 23.68 -> 26.02, SWE-smith 36.01 -> 44.24
    "ilogs-gpu-v15": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/v141_heal/merged",
                          coder=dict(segment=32768, spec=3, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-l20h-full/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=55.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(m_far=64, m_near=192, vmask=False),
                          minify=True, bench_tag="merged@eng", bench_segment=32768),
    # v15.1: v15 + active-vocabulary mask in the archive header (ids absent from the chunk's residual get the lowest integer logit;
    # exact), written only when the chunk uses at most 10% of the ids and has 4M+ tokens. CLP 64 MB: 42.30 -> 43.01 (+1.7%), same
    # speed; agent traces (22-26% of the ids) keep v15's bytes (the 10-12 KB bitmap cost more than it gained: SWE-smith -0.37%)
    "ilogs-gpu-v15.1": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/v141_heal/merged",
                          coder=dict(segment=32768, spec=3, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-l20h-full/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=55.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(m_far=64, m_near=192, vmask=True),
                          minify=True, bench_tag="merged@eng", bench_segment=32768),
    # v15.2: the splice-B probe (v14.1 + 500 steps trained with holes from the GB parse and marker 151669 before the first token
    # after each hole; int build --input-rows 151669) and the archive feeds the marker (uncoded) after each hole. 64 MB, same job:
    # CLP 43.01 -> 46.24 (+7.5%), AgentTrove 26.03 -> 26.25 (+0.8%), same speed, exact (AgentTrove is unseen; CLP is half trained sources;
    # held-out check pending). Plain held-out bpb equal to its control.
    "ilogs-gpu-v15.2": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/v15_splice_B/merged",
                          coder=dict(segment=32768, spec=3, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-splice-B-probe/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=55.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(m_far=64, m_near=192, vmask=True, marker=151669),
                          minify=True, bench_tag="merged@eng", bench_segment=32768),
    # v15.3: v14.1 + 5,000 steps with holes (splice B, rate 1.0, 16K context) and a trained marker row (finetune 43ebfb0, int sha
    # 6beb9bde). Plain held-out bpb better than v14.1 on every set (-0.06..-0.24%); held-out GB archive with marker: agent 27.52
    # (v15.2 27.48, v14.1 per input 24.89), logs 23.26 (23.25, 21.42); exact, same speed
    "ilogs-gpu-v15.3": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/v15b_heal/merged",
                          coder=dict(segment=32768, spec=3, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-v15b-l20h-full/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=55.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(m_far=64, m_near=192, vmask=True, marker=151669),
                          minify=True, bench_tag="merged@eng", bench_segment=32768),
    # v15.4: v15.3 with the vocabulary bitmap written for any chunk of at least 1.75M tokens (every Table 1 part: PairLogs 1.80M after
    # hoisting) using at most 75% of the ids (v15.1-v15.3: 4M and 10%). Masking absent ids gains 0.5-0.7% bits on agent traces
    # (probe) and the bitmap is at most ~19 KB, about 0.05% of a 1 GB archive. Same model, same decoder.
    "ilogs-gpu-v15.4": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/v15b_heal/merged",
                          coder=dict(segment=32768, spec=3, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-v15b-l20h-full/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=55.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(m_far=64, m_near=192, vmask=True, marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75),
                          minify=True, bench_tag="merged@eng", bench_segment=32768),
    # v15.4-s16k: v15.4 at 16,384-token segments (the archive's far copies cover the longer range). Held-out, same job as 32K:
    # agent ratio 26.41 (-4.0%), steady unzip rate 43.2K vs 31.3K tok/s (-28% time); logs 22.08 (-5.1%), 31.4K vs 21.4K
    # (-32%). 8K: agent -9.5% / logs -11.8% ratio for -29% / -48%. The fast setting for logs; same model and decoder.
    "ilogs-gpu-v15.4-s16k": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/v15b_heal/merged",
                          coder=dict(segment=16384, spec=3, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-v15b-l20h-full/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=55.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(m_far=64, m_near=192, vmask=True, marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75),
                          minify=True, bench_tag="merged@eng", bench_segment=16384),
    # v15-l14 (fast line, alongside v15.3): 14 of the 20 layers (all 4 global), healed 15,000 steps from v14.1 then 2,500 with
    # holes and a trained marker (finetune b92e152, int sha ea604768). Held-out GB archive with marker, same job as v14.1: agent
    # 25.50 (v15.3 27.52, v14.1 per input 24.89), unzip 190 s vs 221 (v15) / 235; logs 22.82 (23.26, 21.42), 532 s vs 613 / 630
    "ilogs-gpu-v15-l14": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/lyr_l14s/merged",
                          coder=dict(segment=32768, spec=3, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-l14s/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=55.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(m_far=64, m_near=192, vmask=True, marker=151669),
                          minify=True, bench_tag="merged@eng", bench_segment=32768),
    # v15.4-l14: the fast line with v15.4's vocabulary-bitmap rule
    "ilogs-gpu-v15.4-l14": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/lyr_l14s/merged",
                          coder=dict(segment=32768, spec=3, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-l14s/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=55.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(m_far=64, m_near=192, vmask=True, marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75),
                          minify=True, bench_tag="merged@eng", bench_segment=32768),
    # v16: v15.4 + per-archive norm gains (research/compress/ilogs_research/finetune/archive_gains.py, ilogs-finetune 2026-12-09): at zip time the 81 norm-gain
    # tensors (47K values) are tuned for 1 epoch on a 16 MB sample spread over the chunk (strided files), quantized to the int
    # file's G tensors and stored as LZMA'd int deltas in the archive header (flag bit 2, archive version 3; 33-54 KB); both
    # sides add them in place before coding. Held-out, alternate files, int-exact: mixed syslog -5.2% bits (8 MB sample; 6 of 7
    # sources -5 to -6%); 16 MB sample -7.4% (4 main sources -6 to -9%); single-source syslog -7 to -11%; agent -0.9%.
    # Tuning: 5-11 GPU-s per sample MB (about 2.4 min per GB at 16 MB).
    "ilogs-gpu-v16": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/v15b_heal/merged",
                          coder=dict(segment=32768, spec=3, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-v15b-l20h-full/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=55.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(m_far=64, m_near=192, vmask=True, marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75,
                                       gains=dict(sample_bytes=16_000_000, epochs=1)),
                          minify=True, bench_tag="merged@eng", bench_segment=32768),
    # v16.1: v16 with the gains tuned at lr 4e-3 (1e-3 in v16), same tuning time. Held-out, alternate files, 16 MB strided,
    # int-exact: mixed syslog -12.35% bits (v16 -7.40%; big sources -6 to -18%, two tiny ones +4.5 / +5.2%), agent -1.44%
    # (-0.93%); header 49-66 KB. Needs the int32 delta width of archive_gains.serialize (finetune commit 0ffef0d).
    "ilogs-gpu-v16.1": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/v15b_heal/merged",
                          coder=dict(segment=32768, spec=3, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-v15b-l20h-full/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=55.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(m_far=64, m_near=192, vmask=True, marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75,
                                       gains=dict(sample_bytes=16_000_000, epochs=1, lr=4e-3)),
                          minify=True, bench_tag="merged@eng", bench_segment=32768),
    # v16.2: v16 with the gains tuned at lr 8e-3. Over 22 held-out chunks (whole sets, single sources, small-source mixes; tune
    # and test on alternate files, int-exact): byte-weighted -10.02% bits (4e-3: -7.94%), better than 4e-3 on all 22, none worse
    # than untuned; full syslog -15.8%, full agent -1.65%. Choosing lr per archive on a held-back slice adds nothing. Header
    # about 71 KB on syslog (int32 delta width needed).
    "ilogs-gpu-v16.2": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/v15b_heal/merged",
                          coder=dict(segment=32768, spec=3, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-v15b-l20h-full/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=55.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(m_far=64, m_near=192, vmask=True, marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75,
                                       gains=dict(sample_bytes=16_000_000, epochs=1, lr=8e-3)),
                          minify=True, bench_tag="merged@eng", bench_segment=32768),
    # v16.3: gains at lr 1.2e-2, one tune. 22 held-out chunks, byte-weighted -10.97% bits (8e-3: -10.02%); best lr for the full
    # agent set (-1.70%) and mixed chunks; full syslog -16.58% (its peak, 2.4e-2, is -17.55%). Picking {1.2e-2, 2.4e-2} per archive
    # on a held-back slice gives -12.10% but needs a second tune (about +2.5 GPU-min per GB), so not taken while zip time matters.
    "ilogs-gpu-v16.3": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/v15b_heal/merged",
                          coder=dict(segment=32768, spec=3, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-v15b-l20h-full/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=55.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(m_far=64, m_near=192, vmask=True, marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75,
                                       gains=dict(sample_bytes=16_000_000, epochs=1, lr=1.2e-2)),
                          minify=True, bench_tag="merged@eng", bench_segment=32768),
    # v16.4: v16.3 with v15w512, v15b healed 2,500 more steps with 512-token windows on the lower 8 windowed layers (1,024 on the
    # rest; windows read from the integer file). Held-out 64 MB GB archives vs v15b, same job (2667935): unzip -4.5% (agent 16K
    # and 32K) and -6.6% (syslog 16K), zip -3 to -4%, ratio -0.1 to -0.2%; exact. Same archive format.
    "ilogs-gpu-v16.4": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/v15w512_heal/merged",
                          coder=dict(segment=32768, spec=3, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-v15w512/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=55.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(m_far=64, m_near=192, vmask=True, marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75,
                                       gains=dict(sample_bytes=16_000_000, epochs=1, lr=1.2e-2)),
                          minify=True, bench_tag="merged@eng", bench_segment=32768),
    # v16.5: v16.4 with v18w2 = v15c + 512 lower windows (v17w) + global layers 1 and 8 windowed at 8,192 (2.5K-step heals, KD).
    # Held-out 64 MB GB archives vs v17w (jobs 2668304-05, exact): unzip -16% logs 32K, -7% logs 16K, -8% agent 32K, -1% agent
    # 16K (agent rows rarely pass 8K); zip -1 to -10%; ratio -0.1 to -0.5%. v17w itself tied v16.4's model (ratio +-0.07%).
    "ilogs-gpu-v16.5": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/v18w2_heal/merged",
                          coder=dict(segment=32768, spec=3, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-v18w2/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=55.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(m_far=64, m_near=192, vmask=True, marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75,
                                       gains=dict(sample_bytes=16_000_000, epochs=1, lr=1.2e-2)),
                          minify=True, bench_tag="merged@eng", bench_segment=32768),
    # v16.6: v16.5 with v18w2q (global layers 1 and 8 windowed at 4,096 instead of 8,192; 2.5K-step heal from v18w2, KD).
    # Held-out 64 MB GB archives vs v18w2 (jobs 2668411-12, exact): unzip -5% agent 16K, -7% agent 32K, -7% logs 16K, -9% logs 32K;
    # zip -4 to -6%; ratio -0.2 to -0.5%. (v18w3, global layer 6 also at 8,192: unzip 0 to -15%, ratio -0.4 to -0.8%: dropped.)
    "ilogs-gpu-v16.6": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/v18w2q_heal/merged",
                          coder=dict(segment=32768, spec=3, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-v18w2q/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=48.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(m_far=64, m_near=192, vmask=True, marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75,
                                       gains=dict(sample_bytes=16_000_000, epochs=1, lr=1.2e-2)),
                          minify=True, bench_tag="merged@eng", bench_segment=32768),
    # kv_gb 48 at 32K for v16.6+: the smaller per-slot KV gives more slots, whose other buffers left the gains tuner out of memory
    # at 55 (jobs 2668849-50).
    # v16.7: v16.6 with v18wc = v18w2q + global layers 1 and 8 at 2,048 (v18wa) + lower 8 windowed layers at 256 (2.5K-step heals,
    # KD). Held-out 64 MB GB archives vs v18w2q (jobs 2668496-97, exact): unzip -6% agent 16K, -8% agent 32K, -10% logs 16K, -9% logs
    # 32K; zip -5 to -6%; ratio -0.6 to -0.7%. (v18wa alone: unzip -3 to -5%, ratio -0.1 to -0.4%. v18wf, 4 KV heads on global
    # 14 + global 6 at 8,192: agent ratio -1.3%, zip +22%: dropped; its 32K runs crash, 2668764-65.)
    "ilogs-gpu-v16.7": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/v18wc_heal/merged",
                          coder=dict(segment=32768, spec=3, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-v18wc/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=48.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(m_far=64, m_near=192, vmask=True, marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75,
                                       gains=dict(sample_bytes=16_000_000, epochs=1, lr=1.2e-2)),
                          minify=True, bench_tag="merged@eng", bench_segment=32768),
    # v16.8: v16.7 with v18wc_long = v18wc + 7.5K-step consolidation heal (KD from v15c), same architecture and speed.
    # Held-out 64 MB GB archives vs v18wc (jobs 2668957-58, exact): ratio +0.8 / +0.9% agent 16K / 32K, +0.7 / +0.6% logs; unzip and
    # zip unchanged. (v18wd, 18 layers: unzip -5 to -6%, zip -6 to -9%, ratio -3.1% agent, -1.0% logs: not cut; v18wd_long healing.)
    "ilogs-gpu-v16.8": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/v18wc_long/merged",
                          coder=dict(segment=32768, spec=3, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-v18wc_long/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=48.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(m_far=64, m_near=192, vmask=True, marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75,
                                       gains=dict(sample_bytes=16_000_000, epochs=1, lr=1.2e-2)),
                          minify=True, bench_tag="merged@eng", bench_segment=32768),
    # v16.9: v16.8 with v18wg_long = v18wc_long + global layer 6 windowed at 8,192 (2.5K heal) + 7.5K-step consolidation (KD v15c).
    # Held-out 64 MB GB archives vs v18wc_long (jobs 2669313-14, exact): unzip -6% agent / -11% logs at 32K, -2 / -3% at 16K; zip -4
    # to -6% at 32K; ratio -0.5% at 32K, -0.1 / -0.2% at 16K. (8K copy thresholds 48/128 to 24/64: ratio -0.5 to -26%: kept 64/192.)
    "ilogs-gpu-v16.9": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/v18wg_long/merged",
                          coder=dict(segment=32768, spec=3, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-v18wg_long/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=48.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(m_far=64, m_near=192, vmask=True, marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75,
                                       gains=dict(sample_bytes=16_000_000, epochs=1, lr=1.2e-2)),
                          minify=True, bench_tag="merged@eng", bench_segment=32768),
    # v16.8-l18: the 18-layer fast line, v16.8 with v18wd_long = v18wc minus stored layers 3 and 16 (5K-step heal) + 7.5K-step
    # consolidation (KD from v15c). Held-out 64 MB GB archives vs v18wc_long (jobs 2669101-02, exact): unzip -5 to -6%, zip -6 to
    # -7%, ratio -2.5% agent, -0.8% logs.
    "ilogs-gpu-v16.8-l18": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/v18wd_long/merged",
                          coder=dict(segment=32768, spec=3, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-v18wd_long/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=48.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(m_far=64, m_near=192, vmask=True, marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75,
                                       gains=dict(sample_bytes=16_000_000, epochs=1, lr=1.2e-2)),
                          minify=True, bench_tag="merged@eng", bench_segment=32768),
    # v16.4-s16k: the fast line, v16.4 at 16,384-token segments: unzip 1.38-1.47x and zip 1.20-1.28x faster than 32K for -4 to
    # -5% ratio on held-out GB archives (jobs 2667571-72, 2667892, 2667935).
    "ilogs-gpu-v16.4-s16k": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/v15w512_heal/merged",
                          coder=dict(segment=16384, spec=3, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-v15w512/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=55.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(m_far=64, m_near=192, vmask=True, marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75,
                                       gains=dict(sample_bytes=16_000_000, epochs=1, lr=1.2e-2)),
                          minify=True, bench_tag="merged@eng", bench_segment=16384),
    # v16.5-s16k: the fast line on v16.5 (16,384-token segments).
    "ilogs-gpu-v16.5-s16k": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/v18w2_heal/merged",
                          coder=dict(segment=16384, spec=3, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-v18w2/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=55.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(m_far=64, m_near=192, vmask=True, marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75,
                                       gains=dict(sample_bytes=16_000_000, epochs=1, lr=1.2e-2)),
                          minify=True, bench_tag="merged@eng", bench_segment=16384),
    # v16.6-s16k: the fast line on v16.6 (16,384-token segments).
    "ilogs-gpu-v16.6-s16k": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/v18w2q_heal/merged",
                          coder=dict(segment=16384, spec=3, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-v18w2q/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=55.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(m_far=64, m_near=192, vmask=True, marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75,
                                       gains=dict(sample_bytes=16_000_000, epochs=1, lr=1.2e-2)),
                          minify=True, bench_tag="merged@eng", bench_segment=16384),
    # v16.7-s16k: the fast line on v16.7 (16,384-token segments).
    "ilogs-gpu-v16.7-s16k": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/v18wc_heal/merged",
                          coder=dict(segment=16384, spec=3, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-v18wc/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=55.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(m_far=64, m_near=192, vmask=True, marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75,
                                       gains=dict(sample_bytes=16_000_000, epochs=1, lr=1.2e-2)),
                          minify=True, bench_tag="merged@eng", bench_segment=16384),
    # v16.8-s16k: the fast line on v16.8 (16,384-token segments).
    "ilogs-gpu-v16.8-s16k": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/v18wc_long/merged",
                          coder=dict(segment=16384, spec=3, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-v18wc_long/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=55.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(m_far=64, m_near=192, vmask=True, marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75,
                                       gains=dict(sample_bytes=16_000_000, epochs=1, lr=1.2e-2)),
                          minify=True, bench_tag="merged@eng", bench_segment=16384),
    # v16.9-s16k: the fast line on v16.9 (16,384-token segments).
    "ilogs-gpu-v16.9-s16k": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/v18wg_long/merged",
                          coder=dict(segment=16384, spec=3, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-v18wg_long/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=55.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(m_far=64, m_near=192, vmask=True, marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75,
                                       gains=dict(sample_bytes=16_000_000, epochs=1, lr=1.2e-2)),
                          minify=True, bench_tag="merged@eng", bench_segment=16384),
    # ilogs-gpu-v16.8-s8k: the 8K fast line (held-out 64 MB vs 16K, jobs 2669119-20: unzip 1.25-1.34x, zip -8 to -9%, ratio -5%).
    "ilogs-gpu-v16.8-s8k": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/v18wc_long/merged",
                          coder=dict(segment=8192, spec=3, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-v18wc_long/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=55.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(m_far=64, m_near=192, vmask=True, marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75,
                                       gains=dict(sample_bytes=16_000_000, epochs=1, lr=1.2e-2)),
                          minify=True, bench_tag="merged@eng", bench_segment=8192),
    # v16.8w-s8k: the 8K line on v18w8k (v16.8 healed at 8K with global layers 1 and 8 at 1,024, KD v15c, 7.5K steps). Held-out 64 MB
    # vs v16.8-s8k (jobs 2669587-88, exact): unzip -2% agent / -4% logs, zip -2%, ratio -0.2%.
    "ilogs-gpu-v16.8w-s8k": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/v18w8k_heal/merged",
                          coder=dict(segment=8192, spec=3, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-v18w8k/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=55.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(m_far=64, m_near=192, vmask=True, marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75,
                                       gains=dict(sample_bytes=16_000_000, epochs=1, lr=1.2e-2)),
                          minify=True, bench_tag="merged@eng", bench_segment=8192),
    # v16.8-l18-s16k: the 18-layer fast line at 16,384-token segments.
    "ilogs-gpu-v16.8-l18-s16k": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/v18wd_long/merged",
                          coder=dict(segment=16384, spec=3, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-v18wd_long/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=55.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(m_far=64, m_near=192, vmask=True, marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75,
                                       gains=dict(sample_bytes=16_000_000, epochs=1, lr=1.2e-2)),
                          minify=True, bench_tag="merged@eng", bench_segment=16384),
    # ilogs-gpu-v16.8-l18-s8k: the 8K fast line (held-out 64 MB vs 16K, jobs 2669119-20: unzip 1.25-1.34x, zip -8 to -9%, ratio -5%).
    "ilogs-gpu-v16.8-l18-s8k": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/v18wd_long/merged",
                          coder=dict(segment=8192, spec=3, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-v18wd_long/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=55.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(m_far=64, m_near=192, vmask=True, marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75,
                                       gains=dict(sample_bytes=16_000_000, epochs=1, lr=1.2e-2)),
                          minify=True, bench_tag="merged@eng", bench_segment=8192),
    # v16.8w-l18-s8k: the 18-layer 8K line healed at 8K (v18wd8k: stored 18-layer 1 and 7 windowed at 1,024, KD v15c, 7.5K steps): -0.2% bits vs v18wd_long at 8K.
    "ilogs-gpu-v16.8w-l18-s8k": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/v18wd8k_heal/merged",
                          coder=dict(segment=8192, spec=3, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-v18wd8k/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=55.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(m_far=64, m_near=192, vmask=True, marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75,
                                       gains=dict(sample_bytes=16_000_000, epochs=1, lr=1.2e-2)),
                          minify=True, bench_tag="merged@eng", bench_segment=8192),
    # v16.8w-l18-s4k: v18wd8k at 4,096-token segments.
    "ilogs-gpu-v16.8w-l18-s4k": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/v18wd8k_heal/merged",
                          coder=dict(segment=4096, spec=3, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-v18wd8k/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=55.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(m_far=64, m_near=192, vmask=True, marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75,
                                       gains=dict(sample_bytes=16_000_000, epochs=1, lr=1.2e-2)),
                          minify=True, bench_tag="merged@eng", bench_segment=4096),
    # v16.8w-l18-s8k-g: + speculation gating (coder gate_k = 1.0, spec 7): R + R rows per step to the drafts with the highest calibrated
    # P(accept) per n-gram order and depth (engine_coder._graph_gate); PairLogs 64 MB 8K steady unzip +6.5% (job 2669813), same bytes.
    "ilogs-gpu-v16.8w-l18-s8k-g": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/v18wd8k_heal/merged",
                          coder=dict(segment=8192, spec=7, gate_k=1.0, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-v18wd8k/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=55.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(m_far=64, m_near=192, vmask=True, marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75,
                                       gains=dict(sample_bytes=16_000_000, epochs=1, lr=1.2e-2)),
                          minify=True, bench_tag="merged@eng", bench_segment=8192),
    # v16.8w-l18-s4k-g: + speculation gating (coder gate_k = 1.0, spec 7): R + R rows per step to the drafts with the highest calibrated
    # P(accept) per n-gram order and depth (engine_coder._graph_gate); PairLogs 64 MB 8K steady unzip +6.5% (job 2669813), same bytes.
    "ilogs-gpu-v16.8w-l18-s4k-g": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/v18wd8k_heal/merged",
                          coder=dict(segment=4096, spec=7, gate_k=1.0, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-v18wd8k/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=55.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(m_far=64, m_near=192, vmask=True, marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75,
                                       gains=dict(sample_bytes=16_000_000, epochs=1, lr=1.2e-2)),
                          minify=True, bench_tag="merged@eng", bench_segment=4096),
    # v17.0-l14-s8k: 14 layers (v19l14_8k: 18-layer positions 3, 6, 9, 15 dropped from v18wd_long, 8K heal): +6.0% / +3.3% bits vs v18wd_long at 8K (agent / syslog).
    "ilogs-gpu-v17.0-l14-s8k": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/v19l14_8k_heal/merged",
                          coder=dict(segment=8192, spec=3, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-v19l14_8k/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=55.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(m_far=64, m_near=192, vmask=True, marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75,
                                       gains=dict(sample_bytes=16_000_000, epochs=1, lr=1.2e-2)),
                          minify=True, bench_tag="merged@eng", bench_segment=8192),
    # v17.0-l14-s4k: v19l14_8k at 4,096-token segments.
    "ilogs-gpu-v17.0-l14-s4k": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/v19l14_8k_heal/merged",
                          coder=dict(segment=4096, spec=3, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-v19l14_8k/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=55.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(m_far=64, m_near=192, vmask=True, marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75,
                                       gains=dict(sample_bytes=16_000_000, epochs=1, lr=1.2e-2)),
                          minify=True, bench_tag="merged@eng", bench_segment=4096),
    # v17.1-s8k: v20l14 (14 layers from l14a, 8K windows, static n, block d 128; 7.5K-step heal; int sha 9d11d260) at 8,192-token
    # segments, speculation gating + CPU draft tables. Held-out GB stream vs v18wd_long: +3.1 to +3.3% agent bits.
    "ilogs-gpu-v17.1-s8k": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/v20l14_heal/merged",
                          coder=dict(segment=8192, spec=7, gate_k=1.0, cpu_draft=8, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-v20l14/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=55.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(m_far=64, m_near=192, vmask=True, marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75,
                                       gains=dict(sample_bytes=16_000_000, epochs=1, lr=1.2e-2)),
                          minify=True, bench_tag="merged@eng", bench_segment=8192),
    # v17.1-s4k: v20l14 (14 layers from l14a, 8K windows, static n, block d 128; 7.5K-step heal; int sha 9d11d260) at 4,096-token
    # segments, speculation gating + CPU draft tables. Held-out GB stream vs v18wd_long: +3.1 to +3.3% agent bits.
    "ilogs-gpu-v17.1-s4k": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/v20l14_heal/merged",
                          coder=dict(segment=4096, spec=7, gate_k=1.0, cpu_draft=8, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-v20l14/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=55.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(m_far=64, m_near=192, vmask=True, marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75,
                                       gains=dict(sample_bytes=16_000_000, epochs=1, lr=1.2e-2)),
                          minify=True, bench_tag="merged@eng", bench_segment=4096),
    # v17.1p-s4k: v17.1-s4k + packed vocabulary (head, CDF and decode over the archive's present ids; header flag 8): 64 MB
    # A/Bs steady unzip +6.0% PairLogs, +5.3% enwik8, +7.5% at 256 windows; zip GPU -11 to -14%; ratio unchanged (jobs 2671188/360/453).
    "ilogs-gpu-v17.1p-s4k": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/v20l14_heal/merged",
                          coder=dict(segment=4096, spec=7, gate_k=1.0, cpu_draft=8, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-v20l14/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=55.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(m_far=64, m_near=192, vmask=True, marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75, vpack=True,
                                       gains=dict(sample_bytes=16_000_000, epochs=1, lr=1.2e-2)),
                          minify=True, bench_tag="merged@eng", bench_segment=4096),
    # v17.1q-s4k: v17.1p-s4k + corpus n-gram index drafts (research/compress/ilogs_research/specx/ngram_gpu.py): a 480 MB decoder-side table (ix_a1bg: 42M
    # contexts of orders 2-32 with >= 10 occurrences in 1B eval-filtered training tokens) mixed per token with the in-archive chain.
    # 64 MB A/Bs (2 ABAB pairs each): steady unzip +3.0% PairLogs, +2.1% enwik8, accepted/step +10% / +13%; same archive (job 2672351).
    # The index is not in the archive: unzip without it gives the same bytes (coder ngram_index=None or ILOGS_NGRAM_INDEX=0).
    "ilogs-gpu-v17.1q-s4k": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/v20l14_heal/merged",
                          coder=dict(segment=4096, spec=7, gate_k=1.0, cpu_draft=8, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-v20l14/model.safetensors",
                                     ngram_index="/data20/chandan.singh/models/ilogs-ngram-index/ix_a1bg",
                                     zip_rows=16384, portable=True, kv_gb=55.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(m_far=64, m_near=192, vmask=True, marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75, vpack=True,
                                       gains=dict(sample_bytes=16_000_000, epochs=1, lr=1.2e-2)),
                          minify=True, bench_tag="merged@eng", bench_segment=4096),
    # v17.3m-s4k: v23w_mix (v20l14 with windows 256/512/1024 by layer, mostly 256; 5K-step heal; int sha dbd30fb9) + packed vocabulary,
    # gating, CPU drafts. Held-out bits vs v20l14 +0.63% at 4K; unhealed window map 1.19x steady unzip. kv_gb 50: at 55 the
    # extra slots the small windows allow leave gains tuning ~1 GB short (OOM, job 2672045).
    "ilogs-gpu-v17.3m-s4k": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/v23w_mix_heal/merged",
                          coder=dict(segment=4096, spec=7, gate_k=1.0, cpu_draft=8, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-v23w_mix/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=50.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(m_far=64, m_near=192, vmask=True, marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75, vpack=True,
                                       gains=dict(sample_bytes=16_000_000, epochs=1, lr=1.2e-2)),
                          minify=True, bench_tag="merged@eng", bench_segment=4096),
    # v17.3-s4k: v23w_256 (v20l14 with every windowed layer at 256; 5K-step heal) + packed vocabulary, gating, CPU drafts, kv_gb 50.
    # Held-out bits vs v20l14 +1.62% at 4K; unhealed window map 1.29x steady unzip (v17.3m's map: 1.19x).
    "ilogs-gpu-v17.3-s4k": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/v23w_256_heal/merged",
                          coder=dict(segment=4096, spec=7, gate_k=1.0, cpu_draft=8, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-v23w_256/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=50.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(m_far=64, m_near=192, vmask=True, marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75, vpack=True,
                                       gains=dict(sample_bytes=16_000_000, epochs=1, lr=1.2e-2)),
                          minify=True, bench_tag="merged@eng", bench_segment=4096),
    # v17.4-s4k: v24w (from v23w_256: six windowed layers at 128, the two global layers windowed at 2,048, rest 256; 5K-step heal;
    # int sha 16028e43) + packed vocabulary, gating, CPU drafts, kv_gb 45. Bits vs v20l14 +2.74% at 4K (+5.61% at 8K: 4K only).
    "ilogs-gpu-v17.4-s4k": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/v24w_heal/merged",
                          coder=dict(segment=4096, spec=7, gate_k=1.0, cpu_draft=8, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-v24w/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=45.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(m_far=64, m_near=192, vmask=True, marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75, vpack=True,
                                       gains=dict(sample_bytes=16_000_000, epochs=1, lr=1.2e-2)),
                          minify=True, bench_tag="merged@eng", bench_segment=4096),
    # v17.4p-s4k: v17.4-s4k with token pairs (A): pair_p4096 (v24w + 4K-step heal with the shared 4,096-pair dictionary
    # p4096_a1bg, untied pair rows; int sha 8d1479bc), 4,096-event segments, pairs never across markers (ilogs/archive/pairs.py, flag 64).
    "ilogs-gpu-v17.4p-s4k": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/pair_p4096/merged",
                          coder=dict(segment=4096, spec=7, gate_k=1.0, cpu_draft=8, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-pair_p4096/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=45.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(pairs=dict(dict="model", n=4096, seg="events", rule="file"), m_far=64, m_near=192, vmask=True, marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75, vpack=True,
                                       gains=dict(sample_bytes=16_000_000, epochs=1, lr=1.2e-2)),
                          minify=True, bench_tag="merged@eng", bench_segment=4096),
    # v17.4q-s4k: v17.4-s4k + corpus n-gram index ix_a1bg (480 MB, not in the archive): steady unzip +3.0% PairLogs, +1.8% enwik8 on v17.3.
    "ilogs-gpu-v17.4q-s4k": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/v24w_heal/merged",
                          coder=dict(ngram_index="/data20/chandan.singh/models/ilogs-ngram-index/ix_a1bg", segment=4096, spec=7, gate_k=1.0, cpu_draft=8, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-v24w/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=45.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(m_far=64, m_near=192, vmask=True, marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75, vpack=True,
                                       gains=dict(sample_bytes=16_000_000, epochs=1, lr=1.2e-2)),
                          minify=True, bench_tag="merged@eng", bench_segment=4096),
    # v17.5-s4k: v26s10 (v24w + 5K-step heal on mix_s10 windows: locals 64 except stored 1, 5, 12 at 128; global 3 at 1,024,
    # global 10 at 2,048; K8 keys; int sha c7a8a718) + packed vocabulary + corpus index, kv_gb 35 (about 2,000 slots). Bits vs v24w
    # +2.31% at 4K; unhealed speed A/B +12-13% steady unzip (job 2672792).
    "ilogs-gpu-v17.5-s4k": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/v26s10_heal/merged",
                          coder=dict(ngram_index="/data20/chandan.singh/models/ilogs-ngram-index/ix_a1bg", segment=4096, spec=7, gate_k=1.0, cpu_draft=8, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-v26s10/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=35.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(m_far=64, m_near=192, vmask=True, marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75, vpack=True,
                                       gains=dict(sample_bytes=16_000_000, epochs=1, lr=1.2e-2)),
                          minify=True, bench_tag="merged@eng", bench_segment=4096),
    # v17.5f-s4k: v17.5-s4k + typed-field side streams (gb_fields auto: timestamps covering >= 1% of characters, hex / UUIDs,
    # random API ids; header flag 128) + GB copies 48 far / 128 near. On v17.4 (64 MB, jobs 2673143, 2673040): PairLogs unzip
    # -13% / zip -12% at -0.14% ratio (fields), copies 48/128 unzip -2.2% at +0.66% ratio. Same model as v17.5.
    "ilogs-gpu-v17.5f-s4k": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/v26s10_heal/merged",
                          coder=dict(ngram_index="/data20/chandan.singh/models/ilogs-ngram-index/ix_a1bg", segment=4096, spec=7, gate_k=1.0, cpu_draft=8, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-v26s10/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=35.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(m_far=48, m_near=128, fields=("auto",), vmask=True, marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75, vpack=True,
                                       gains=dict(sample_bytes=16_000_000, epochs=1, lr=1.2e-2)),
                          minify=True, bench_tag="merged@eng", bench_segment=4096),
    # v17.6-s4k: v17.5f-s4k on the v26s10 pair model (finetune pair_v26p4096: shared 4,096-pair dictionary p4096_a1bg, trained
    # untied rows, 4,096-event segments, 4K steps; int sha a9df3e79). Bits per original byte vs v26s10: +1.86% enwik8, +1.24%
    # PairLogs, +1.67% agent, +0.46% syslog; 0.785-0.889 events per token. No corpus index (it is keyed on plain tokens).
    # v18: the current best combined (= v17.6-s4k: v26s10 pair model, token pairs, typed-field side streams, copies 48/128, packed
    # vocabulary, gains, gating + CPU drafts) swept over segment length (GB_SEGMENT 2K-16K events) for a Fig. 2a curve: every layer
    # is windowed (64-2,048), so slots do not depend on the segment; longer segments trade a larger drain for fewer cold starts.
    "ilogs-gpu-v18": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/pair_v26p4096/merged",
                          coder=dict(segment=4096, spec=7, gate_k=1.0, cpu_draft=8, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-pair_v26p4096/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=35.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(pairs=dict(dict="model", n=4096, seg="events", rule="file"), m_far=48, m_near=128, fields=("auto",), vmask=True,
                                       marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75, vpack=True,
                                       gains=dict(sample_bytes=16_000_000, epochs=1, lr=1.2e-2)),
                          minify=True, bench_tag="merged@eng", bench_segment=4096),
    # v18-short-window-model: the short end of the v18 curve, the same config as ilogs-gpu-v18 (v26s10 pair model: windows 64-2,048)
    # at 2K-8K segments (its bench rows are filed under ilogs-gpu-v18).
    "ilogs-gpu-v18-short-window-model": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/pair_v26p4096/merged",
                          coder=dict(segment=4096, spec=7, gate_k=1.0, cpu_draft=8, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-pair_v26p4096/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=35.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(pairs=dict(dict="model", n=4096, seg="events", rule="file"), m_far=48, m_near=128, fields=("auto",), vmask=True,
                                       marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75, vpack=True,
                                       gains=dict(sample_bytes=16_000_000, epochs=1, lr=1.2e-2)),
                          minify=True, bench_tag="merged@eng", bench_segment=4096),
    # v18-long-window-model: the high-ratio end of the v18 curve (8K-32K segments): v16.8's model (v18wc_long, 20 layers, windows
    # 256-2,048 and two full-attention layers) with the v18 pipeline except token pairs (they need a pair-trained model): gating +
    # CPU drafts, typed-field side streams, packed vocabulary, gains; copies at the long model's 64/192.
    "ilogs-gpu-v18-long-window-model": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/v18wc_long/merged",
                          coder=dict(segment=32768, spec=7, gate_k=1.0, cpu_draft=8, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-v18wc_long/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=48.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(m_far=64, m_near=192, fields=("auto",), vmask=True, marker=151669, vmask_min_tokens=1_750_000,
                                       vmask_max_frac=0.75, vpack=True, gains=dict(sample_bytes=16_000_000, epochs=1, lr=1.2e-2)),
                          minify=True, bench_tag="merged@eng", bench_segment=32768),
    # v18.1 = v18 + line-number prefix removal (gb_xforms lnum2: counting prefixes with tab / arrow / grep -n separators; A/B 2675354
    # PairLogs unzip -9%, ratio +2.2%, agent +0.5%, enwik8 / syslog byte-identical) + extra-row budget 0.5 per slot (gate_k 0.5, marker
    # slots defer when out of rows, 398c661; A/B 2675353 steady +2.2% PairLogs, +5.7% enwik8, same bytes). Both v18 models.
    "ilogs-gpu-v18.1-short-window-model": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/pair_v26p4096/merged",
                          coder=dict(segment=4096, spec=7, gate_k=0.5, cpu_draft=8, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-pair_v26p4096/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=35.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(pairs=dict(dict="model", n=4096, seg="events", rule="file"), m_far=48, m_near=128, fields=("auto", "lnum2"), vmask=True,
                                       marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75, vpack=True,
                                       gains=dict(sample_bytes=16_000_000, epochs=1, lr=1.2e-2)),
                          minify=True, bench_tag="merged@eng", bench_segment=4096),
    "ilogs-gpu-v18.1-long-window-model": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/v18wc_long/merged",
                          coder=dict(segment=32768, spec=7, gate_k=0.5, cpu_draft=8, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-v18wc_long/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=48.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(m_far=64, m_near=192, fields=("auto", "lnum2"), vmask=True, marker=151669, vmask_min_tokens=1_750_000,
                                       vmask_max_frac=0.75, vpack=True, gains=dict(sample_bytes=16_000_000, epochs=1, lr=1.2e-2)),
                          minify=True, bench_tag="merged@eng", bench_segment=32768),
    # v18.2 = v18.1 on the faster exact attention kernels (engine defaults since 2026-12-11, same archive bytes): one-pass kernel for
    # the local layers (ILOGS_IATT_LOC) + float64-reciprocal rounding division (ILOGS_IATT_DIV=3); A/B 2675584 (64 MB, 2 reps):
    # steady unzip +22.9% PairLogs, +22.6% enwik8, unzip 95 to 79 s / 146 to 120 s, zip about -2%, byte-identical (enwik8 with
    # gains off). The long-window model's windows (256+) keep _iattn and gain only from the division.
    "ilogs-gpu-v18.2-short-window-model": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/pair_v26p4096/merged",
                          coder=dict(segment=4096, spec=7, gate_k=0.5, cpu_draft=8, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-pair_v26p4096/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=35.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(pairs=dict(dict="model", n=4096, seg="events", rule="file"), m_far=48, m_near=128, fields=("auto", "lnum2"), vmask=True,
                                       marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75, vpack=True,
                                       gains=dict(sample_bytes=16_000_000, epochs=1, lr=1.2e-2)),
                          minify=True, bench_tag="merged@eng", bench_segment=4096),
    # v18.11a (candidate) = v18.10 on kvw2_A: 5K-step heal of the per-KV-head split with v28q itself as packed teacher
    # (finetune 651ecf4); bits vs v28q +0.12 / +0.15% at 4K / 8K (the 2.5K v15c-teacher arms were ~0.36 pt worse)
    "ilogs-gpu-v18.11a-short-window-model": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/kvw2_A/merged",
                          coder=dict(segment=4096, spec=7, gate_k=0.25, cpu_draft=8, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-kvw2_A/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=35.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(pairs=dict(dict="model", n=4096, seg="events", rule="file"), m_far=48, m_near=128, fields=("auto", "lnum2"), vmask=True,
                                       marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75, vpack=True,
                                       gains=dict(sample_bytes=16_000_000, epochs=1, lr=1.2e-2)),
                          minify=True, bench_tag="merged@eng", bench_segment=4096),
    # v19 (2026-12-12) = the best tuning-free configuration for a 1 GB archive: v18.13 (kvw16_B per-KV-head model healed on 16K
    # rows, gate_k 0.25, int32 gate-up epilogue, gated zip-time copy hints) WITHOUT the per-archive norm-gain tuning (dropped: its
    # gain was mostly in-sample on PairLogs, ~+0.3% out of sample there, and it made zip non-reproducible), default 16K segments.
    "ilogs-gpu-v19": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/kvw16_B/merged",
                          coder=dict(segment=16384, spec=7, gate_k=0.25, cpu_draft=8, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-kvw16_B/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=35.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(pairs=dict(dict="model", n=4096, seg="events", rule="file"), m_far=48, m_near=128, fields=("auto", "lnum2"), vmask=True,
                                       marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75, vpack=True,
                                       copy_dp_on=True),
                          minify=True, bench_tag="merged@eng", bench_segment=4096),
    # v19.5 long-window model (2026-12-12, user: "the full Pareto curve that uses a second model to fill out the higher ratios"):
    # v18.2-long-window-model (v18wc_long, 8K-32K) with v19.5's settings: no per-archive tuning, gate_k 0.25, number transforms,
    # no zip-time copy hints; joined to v19.5 in Fig. 2a by a dotted line at the shared 8K point.
    "ilogs-gpu-v19.5-long-window-model": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/v18wc_long/merged",
                          coder=dict(segment=16384, spec=7, gate_k=0.25, cpu_draft=8, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-v18wc_long/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=48.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(m_far=64, m_near=192, fields=("auto", "lnum2", "ncol", "dec10"), vmask=True, marker=151669, vmask_min_tokens=1_750_000,
                                       vmask_max_frac=0.75, vpack=True, copy_dp_on=False),
                          minify=True, bench_tag="merged@eng", bench_segment=32768),
    # v19.5 (2026-12-12) = v19.5a (v19.4 without zip-time copy hints) at 8K segments by default: best on the objective
    # J = 1.2 x zip + unzip per GB (user). Curve jobs 2678511-14 (as v19.5a): 8K J 26.1 (zip 10.7, unzip 13.3 min) at 12.16;
    # 2K 24.7 at 11.51; 16K 26.3 at 12.20. Dominates v18.11-no-gains (8K 27.9 at 12.14); vs v19.4 8K J -10% for ratio -0.8%.
    # 8K over 16K: one 10 MB archive unzips in 20.8 vs 27.7 s (Fig. 2a lower panels). Copy hints may return if made cheaper.
    "ilogs-gpu-v19.5": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/kvw16_B/merged",
                          coder=dict(segment=8192, spec=7, gate_k=0.25, cpu_draft=8, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-kvw16_B/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=35.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(pairs=dict(dict="model", n=4096, seg="events", rule="file"), m_far=48, m_near=128,
                                       fields=("auto", "lnum2", "ncol", "dec10"), vmask=True,
                                       marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75, vpack=True,
                                       copy_dp_on=False),
                          minify=True, bench_tag="merged@eng", bench_segment=4096),
    # v19.7 (2026-12-12) = v19.6 (same bytes) + prep defaults FIELDS_PAR / PARSE_FAST / PAIRS_NB / TOKSPEC_SKIP (commit 4ccaa29;
    # jobs 2678641, 2678675: zip -0.30 min per GB weighted). Long-window model: v19.5-long-window-model on the same engine.
    "ilogs-gpu-v19.7": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/kvw16_B/merged",
                          coder=dict(segment=8192, spec=7, gate_k=0.25, cpu_draft=8, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-kvw16_B/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=35.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(pairs=dict(dict="model", n=4096, seg="events", rule="file"), m_far=48, m_near=128,
                                       fields=("auto", "lnum2", "ncol", "dec10"), vmask=True,
                                       marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75, vpack=True,
                                       copy_dp_on=False),
                          minify=True, bench_tag="merged@eng", bench_segment=4096),
    "ilogs-gpu-v19.7-long-window-model": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/v18wc_long/merged",
                          coder=dict(segment=16384, spec=7, gate_k=0.25, cpu_draft=8, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-v18wc_long/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=48.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(m_far=64, m_near=192, fields=("auto", "lnum2", "ncol", "dec10"), vmask=True, marker=151669, vmask_min_tokens=1_750_000,
                                       vmask_max_frac=0.75, vpack=True, copy_dp_on=False),
                          minify=True, bench_tag="merged@eng", bench_segment=32768),
    # v19.8 (2026-12-12) = v19.7 + compact archive layout (version byte 5) for archives under 32 MiB after hoist/fields
    # (raw LZMA2 side streams, one combined block, derived per-segment counts; small-archive agent, commits 4888402, c59d58d,
    # job 2678856): weighted ratio +1.0% at 1 MB, +0.30% at 10 MB, decode unchanged; at and above the gate bytes equal v19.7
    # (pl64 d3208ab1, e864 43c25ed1), so the per-GB curve is v19.7's. Also the native tokenizer prewarm at coder init
    # (engine default, 1 MB zip -19 to -25%). Mac decode of version 5 needs the gb_compact port.
    "ilogs-gpu-v19.8": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/kvw16_B/merged",
                          coder=dict(segment=8192, spec=7, gate_k=0.25, cpu_draft=8, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-kvw16_B/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=35.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(pairs=dict(dict="model", n=4096, seg="events", rule="file"), m_far=48, m_near=128,
                                       fields=("auto", "lnum2", "ncol", "dec10"), vmask=True,
                                       marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75, vpack=True,
                                       copy_dp_on=False, fmt=1, compact_max_bytes=33_554_432),
                          minify=True, bench_tag="merged@eng", bench_segment=4096),
    # v19.9 (2026-12-12) = v19.8 (same archives) on engine defaults flipped on today (all exact, byte-identical):
    # zip: ZIP_FCDF, ZIP_PREP_CHUNK=64, IATT_LOC_ZIP (QS 8, 4 warps), IATT_ZIP_HSPLIT (zip agent, jobs 2678903, 2678984: zip -9.7%);
    # unzip: IATT_LOC_T8 decode kernel, CPU_FAST=1 pinned draft staging (jobs 2678879, 2678986), BUCKET_STEP=256 (job 2678878).
    "ilogs-gpu-v19.9": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/kvw16_B/merged",
                          coder=dict(segment=8192, spec=7, gate_k=0.25, cpu_draft=8, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-kvw16_B/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=35.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(pairs=dict(dict="model", n=4096, seg="events", rule="file"), m_far=48, m_near=128,
                                       fields=("auto", "lnum2", "ncol", "dec10"), vmask=True,
                                       marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75, vpack=True,
                                       copy_dp_on=False, fmt=1, compact_max_bytes=33_554_432),
                          minify=True, bench_tag="merged@eng", bench_segment=4096),
    # v19.10 candidate (2026-12-12, small-input agent) = v19.9 + size tiers for small inputs (gb_archive size_tiers; archive
    # version 6 records a tier's segment length): <= 1 MiB: 2K segments + full vocabulary (ratio +0.3%, the ratio-neutral pick);
    # <= 16 MiB: 4K segments (ratio -0.9%, the J pick; drop this tier for exact v19.9 ratio at 10 MB). Fresh-process A/B (job 2679126,
    # warm Triton cache, n=3/2, Fig. 2a weights): 1 MB end-to-end zip 9.6 -> 6.0 s, unzip 16.7 -> 8.8 s; 10 MB zip 14.9 -> 11.1 s,
    # unzip 25.0 -> 17.7 s (data/benchmarks/small_tier_probe.py, small_tier_table.py). Cold caches, exact 10^6 / 10^7-byte inputs
    # (job 2679152, n=2, alternating arms): 1 MB J 85.7 -> 65.3 s; 10 MB J 98.4 -> 89.5 s, but the trims alone give 86.7 (the 4K
    # tier's extra zip JIT, +3.2 s cold): recommended v19.10 keeps only the 1 MiB tier. Inputs above 16 MiB code exactly as v19.9 (same bytes and
    # code path), so the per-GB curve is v19.9's. Engine start-up trims on by default with it (same bytes): tokenizer + weights
    # sha in threads during the engine load (ILOGS_INIT_PAR), the transformers tokenizer rebuilt from its cached serialization
    # without importing transformers (ilogs/tok/light.py), captured row buckets reused in small archives (ILOGS_SMALL_REUSE).
    "ilogs-gpu-v19.10-cand": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/kvw16_B/merged",
                          coder=dict(segment=8192, spec=7, gate_k=0.25, cpu_draft=8, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-kvw16_B/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=35.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(pairs=dict(dict="model", n=4096, seg="events", rule="file"), m_far=48, m_near=128,
                                       fields=("auto", "lnum2", "ncol", "dec10"), vmask=True,
                                       marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75, vpack=True,
                                       copy_dp_on=False, fmt=1, compact_max_bytes=33_554_432,
                                       size_tiers=[(1 << 20, dict(segment=2048, vfull_max_tokens=1 << 40)), (16 << 20, dict(segment=4096))]),
                          minify=True, bench_tag="merged@eng", bench_segment=4096),
    # v19.10 (2026-12-12) = v19.9 + exact start-up trims (threaded init, transformers-free tokenizer, small-archive graph reuse,
    # fresh graph pool per decode; engine defaults, same bytes) + the <=1 MiB size tier only (2K segments + full vocabulary,
    # archive version 6). 1 MB: ratio +0.3%, warm e2e J 28.2 -> 16.0 s, cold 85.7 -> 65.3 s; 10 MB: same bytes, J -6.6 s warm
    # (trims). Above 1 MiB bytes equal v19.9 (64 MB shas d3208ab1 / 43c25ed1), so the per-GB curve is v19.9's.
    "ilogs-gpu-v19.10": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/kvw16_B/merged",
                          coder=dict(segment=8192, spec=7, gate_k=0.25, cpu_draft=8, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-kvw16_B/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=35.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(pairs=dict(dict="model", n=4096, seg="events", rule="file"), m_far=48, m_near=128,
                                       fields=("auto", "lnum2", "ncol", "dec10"), vmask=True,
                                       marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75, vpack=True,
                                       copy_dp_on=False, fmt=1, compact_max_bytes=33_554_432,
                                       size_tiers=[(1 << 20, dict(segment=2048, vfull_max_tokens=1 << 40))] ),
                          minify=True, bench_tag="merged@eng", bench_segment=4096),
    # v20.0 candidate (2026-12-12, ngram-mix agent) = v19.10 + the exact n-gram draft mixture (ilogs/engine/ngram_mix.py, table 1 fit on
    # training / held-out text only): archive version byte 7 wrapper; zip and the gated unzip mix each row's own-segment draft
    # into the integer CDF. Being benchmarked per GB at 8K and 4K (bench_segment); not a shipped version until it wins on J.
    "ilogs-gpu-v20.0-cand": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/kvw16_B/merged",
                          coder=dict(segment=8192, spec=7, gate_k=0.25, cpu_draft=8, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-kvw16_B/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=35.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(pairs=dict(dict="model", n=4096, seg="events", rule="file"), m_far=48, m_near=128,
                                       fields=("auto", "lnum2", "ncol", "dec10"), vmask=True,
                                       marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75, vpack=True,
                                       copy_dp_on=False, fmt=1, compact_max_bytes=33_554_432,
                                       size_tiers=[(1 << 20, dict(segment=2048, vfull_max_tokens=1 << 40))], nmix=1),
                          minify=True, bench_tag="merged@eng", bench_segment=4096),
    # v19.11 (2026-12-13, ngram-mix agent; first named v20.0, renamed: v20 is reserved for the pruned-model round) = v19.10 + the exact n-gram draft mixture (ilogs/engine/ngram_mix.py; = v20.0-cand). Each segment
    # keeps a deterministic draft table over its own coded events (orders 32..1, last occurrence, hash-verified), and zip and the
    # gated unzip mix the draft into the integer CDF, Q' = A - (A L >> 16) + 2j + [j > d] (Bq L >> 16), L from table 1 (fit on
    # held-out / training text only). Archive version byte 7 wraps the archive; without it the bytes equal v19.10 (64 MB shas
    # d3208ab1 / 43c25ed1). Per GB, same jobs (2679299/2679300, Fig. 2a weights, raw Table 1 archive ratio): 4K ratio 11.770 -> 11.880
    # (+0.9%), 8K 11.915 -> 12.156 (+2.0%); zip +0.0..0.5%, unzip +0.2..0.5% (steady step +0.2..0.5%, measured in jobs 2679253/54).
    # Mac / CPU decode needs ngram_mix's drafts, buckets, table 1 and the mixed quantization (not ported yet).
    "ilogs-gpu-v19.11": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/kvw16_B/merged",
                          coder=dict(segment=8192, spec=7, gate_k=0.25, cpu_draft=8, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-kvw16_B/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=35.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(pairs=dict(dict="model", n=4096, seg="events", rule="file"), m_far=48, m_near=128,
                                       fields=("auto", "lnum2", "ncol", "dec10"), vmask=True,
                                       marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75, vpack=True,
                                       copy_dp_on=False, fmt=1, compact_max_bytes=33_554_432,
                                       size_tiers=[(1 << 20, dict(segment=2048, vfull_max_tokens=1 << 40))], nmix=1),
                          minify=True, bench_tag="merged@eng", bench_segment=4096),
    "ilogs-gpu-v19.9-long-window-model": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/v18wc_long/merged",
                          coder=dict(segment=16384, spec=7, gate_k=0.25, cpu_draft=8, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-v18wc_long/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=48.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(m_far=64, m_near=192, fields=("auto", "lnum2", "ncol", "dec10"), vmask=True, marker=151669, vmask_min_tokens=1_750_000,
                                       vmask_max_frac=0.75, vpack=True, copy_dp_on=False),
                          minify=True, bench_tag="merged@eng", bench_segment=32768),
    # v19.8 (2026-12-12) = v19.7 + compact archive layout (version byte 5) for archives under 32 MiB after hoist/fields
    # (raw LZMA2 side streams, one combined block, derived per-segment counts; small-archive agent, commits 4888402, c59d58d,
    # job 2678856): weighted ratio +1.0% at 1 MB, +0.30% at 10 MB, decode unchanged; at and above the gate bytes equal v19.7
    # (pl64 d3208ab1, e864 43c25ed1), so the per-GB curve is v19.7's. Also the native tokenizer prewarm at coder init
    # (engine default, 1 MB zip -19 to -25%). Mac decode of version 5 needs the gb_compact port.
    "ilogs-gpu-v19.8": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/kvw16_B/merged",
                          coder=dict(segment=8192, spec=7, gate_k=0.25, cpu_draft=8, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-kvw16_B/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=35.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(pairs=dict(dict="model", n=4096, seg="events", rule="file"), m_far=48, m_near=128,
                                       fields=("auto", "lnum2", "ncol", "dec10"), vmask=True,
                                       marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75, vpack=True,
                                       copy_dp_on=False, fmt=1, compact_max_bytes=33_554_432),
                          minify=True, bench_tag="merged@eng", bench_segment=4096),
    # v19.6 (2026-12-12) = v19.5 (same model, settings and bytes) on engine defaults flipped on today: native C zip tokenizer
    # (ILOGS_TOK_NATIVE, job 2678515: zip -5 to -6%), multi-program gate build + threshold select + int32 norms
    # (ILOGS_GATE_BUILDP / GATE_SEL / NORM32, jobs 2678555-56: steady unzip +1.1%). Archives identical to v19.5.
    "ilogs-gpu-v19.6": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/kvw16_B/merged",
                          coder=dict(segment=8192, spec=7, gate_k=0.25, cpu_draft=8, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-kvw16_B/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=35.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(pairs=dict(dict="model", n=4096, seg="events", rule="file"), m_far=48, m_near=128,
                                       fields=("auto", "lnum2", "ncol", "dec10"), vmask=True,
                                       marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75, vpack=True,
                                       copy_dp_on=False),
                          minify=True, bench_tag="merged@eng", bench_segment=4096),
    # v19.5a (candidate, 2026-12-12) = v19.4 without zip-time copy hints (copy_dp_on False). Objective since 2026-12-12 (user):
    # J = 1.2 x zip + unzip per GB, with ratio. v18.11-no-gains had lower J than v19.4 (8K 27.9 vs 28.9) at -1% ratio, mostly the
    # copy-hint zip cost (v18.12: +0.7% ratio, ~+1.4 min zip per GB on the estimate); this tests v19.4's other gains without it.
    "ilogs-gpu-v19.5a": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/kvw16_B/merged",
                          coder=dict(segment=16384, spec=7, gate_k=0.25, cpu_draft=8, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-kvw16_B/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=35.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(pairs=dict(dict="model", n=4096, seg="events", rule="file"), m_far=48, m_near=128,
                                       fields=("auto", "lnum2", "ncol", "dec10"), vmask=True,
                                       marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75, vpack=True,
                                       copy_dp_on=False),
                          minify=True, bench_tag="merged@eng", bench_segment=4096),
    # v19.4 (2026-12-12) = v19.3 with faster zip CPU prep by default (same archives; preprocessing agent, jobs 2678200/04):
    # ILOGS_FIELDS_SCAN=nb (numba candidate scan for ts/hex/id fields, ilogs/archive/fields_scan.py), ILOGS_TOK_SEG=1 (tokenize repeated
    # line segments once, research/compress/ilogs_research/tok_seg.py), ILOGS_HOIST_LEAN=1. Prep -1.5 to -1.8 s per 64 MB (about -19%), 256 MB enwik9 zip -4.1 s.
    "ilogs-gpu-v19.4": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/kvw16_B/merged",
                          coder=dict(segment=16384, spec=7, gate_k=0.25, cpu_draft=8, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-kvw16_B/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=35.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(pairs=dict(dict="model", n=4096, seg="events", rule="file"), m_far=48, m_near=128,
                                       fields=("auto", "lnum2", "ncol", "dec10"), vmask=True,
                                       marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75, vpack=True,
                                       copy_dp_on=True),
                          minify=True, bench_tag="merged@eng", bench_segment=4096),
    # v19.4a (candidate, 2026-12-12) = v19.3 on kvw3_A: layers 3 and 10 with 6 of 8 KV heads at 245 (full 3:{3,6}, 10:{4,6}; was 4 of 8),
    # healed 2.5K 16K-event steps from kvw16_B with the packed v19 teacher (finetune ede0366; int ac091ad7). Bits vs kvw16_B +0.27% (8K)
    # / +0.26% (16K) Fig. 2a-weighted; unhealed +0.74%.
    "ilogs-gpu-v19.4a": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/kvw3_A/merged",
                          coder=dict(segment=16384, spec=7, gate_k=0.25, cpu_draft=8, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-kvw3_A/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=35.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(pairs=dict(dict="model", n=4096, seg="events", rule="file"), m_far=48, m_near=128,
                                       fields=("auto", "lnum2", "ncol", "dec10"), vmask=True,
                                       marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75, vpack=True,
                                       copy_dp_on=True),
                          minify=True, bench_tag="merged@eng", bench_segment=4096),
    # v19.3 (2026-12-12) = v19.2 with the copy-hint CPU work overlapped with GPU pass 1/2 by default (ILOGS_DP_SPLIT=1: plan's
    # source search in a background numba thread during pass 1, research/compress/ilogs_research/copy_dp_split.py; ILOGS_DP_SPEC_SEL=1: next chunk's parse built
    # while the GPU scores this one). Same archives (sha equal); A/B 2678069 (v19, 16K, 2 reps): zip PairLogs -7.1%, enwik8 -2.3%,
    # 256 MB enwik9 -1.4%; unzip unchanged. Engine-wide flags like QKFUSE. Prep itself cannot overlap exactly (the packed vocab,
    # fields tables and copy parse are archive-global).
    "ilogs-gpu-v19.3": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/kvw16_B/merged",
                          coder=dict(segment=16384, spec=7, gate_k=0.25, cpu_draft=8, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-kvw16_B/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=35.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(pairs=dict(dict="model", n=4096, seg="events", rule="file"), m_far=48, m_near=128,
                                       fields=("auto", "lnum2", "ncol", "dec10"), vmask=True,
                                       marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75, vpack=True,
                                       copy_dp_on=True),
                          minify=True, bench_tag="merged@eng", bench_segment=4096),
    # v19.2 (2026-12-12) = v19.1 with the fused qkv GEMM + q/k norm + RoPE + KV-store kernel on by default (ILOGS_QKFUSE=1,
    # engine_intv3._igemm_qkr; kernel agent 9339f03). Same archives (sha equal); 64 MB 16K: zip GPU -7.4% / -4.8% (PairLogs / enwik8),
    # unzip -2.0% / -1.2% (job 2678086); 256 MB enwik9: steady +3.1%, zip GPU -5.1%, unzip -3.1% (2678109). Like the EPI3 default,
    # the flag is engine-wide: runs of older versions after this commit also use it.
    "ilogs-gpu-v19.2": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/kvw16_B/merged",
                          coder=dict(segment=16384, spec=7, gate_k=0.25, cpu_draft=8, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-kvw16_B/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=35.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(pairs=dict(dict="model", n=4096, seg="events", rule="file"), m_far=48, m_near=128,
                                       fields=("auto", "lnum2", "ncol", "dec10"), vmask=True,
                                       marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75, vpack=True,
                                       copy_dp_on=True),
                          minify=True, bench_tag="merged@eng", bench_segment=4096),
    # v19.1 (2026-12-12) = v19 + two general number transforms (default-off before; preprocessing agent, jobs 2678025/27, 64 MB, 16K):
    # ncol (numeric-column side stream for high-precision floats, gb_numcol.py, triggers on >=256 such numbers) and dec10 (digit-only
    # literals in the hex field stream stored base 10). Held-out syslog: ratio +0.6%, unzip -9.0%, events -14%; agent, PairLogs and
    # enwik8 byte-identical or 124 B different, so its Fig. 2a point equals v19's. Exact round trips on all sets.
    "ilogs-gpu-v19.1": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/kvw16_B/merged",
                          coder=dict(segment=16384, spec=7, gate_k=0.25, cpu_draft=8, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-kvw16_B/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=35.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(pairs=dict(dict="model", n=4096, seg="events", rule="file"), m_far=48, m_near=128,
                                       fields=("auto", "lnum2", "ncol", "dec10"), vmask=True,
                                       marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75, vpack=True,
                                       copy_dp_on=True),
                          minify=True, bench_tag="merged@eng", bench_segment=4096),
    # v18.13 = v18.12 on kvw16_B (curves 2677962-64: 4K 14.0 min unzip at 12.11, 8K 14.8 at 12.50, 16K 13.6 min zip / 15.0 unzip at 12.55)
    # = v18.12 on kvw16_B: kvw2_B healed 2.5K steps on 16K-event rows (v28q packed teacher; int 21918240);
    # bits vs kvw2_B: 4K -0.06%, 8K -0.09%, 16K -0.21%; 16K vs its own 8K -0.60%.
    "ilogs-gpu-v18.13-short-window-model": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/kvw16_B/merged",
                          coder=dict(segment=4096, spec=7, gate_k=0.25, cpu_draft=8, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-kvw16_B/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=35.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(pairs=dict(dict="model", n=4096, seg="events", rule="file"), m_far=48, m_near=128, fields=("auto", "lnum2"), vmask=True,
                                       marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75, vpack=True,
                                       gains=dict(sample_bytes=16_000_000, epochs=1, lr=1.2e-2), copy_dp_on=True),
                          minify=True, bench_tag="merged@eng", bench_segment=4096),
    # v18.12 = v18.11 + zip-time copy hints on (ilogs/archive/copy_dp.py, archive option copy_dp_on; gate ILOGS_COPY_DP_GATE 0.05 skips the
    # DP when few events could gain). A/B 2677671 (v18.8, 4K): PairLogs ratio +2.02%, unzip -2.6%, zip +10.8%; enwik8 skipped (zip +2%);
    # agent +0.84%, syslog +0.10%; 1 GB enwik9 2677766: skipped, zip +2.4%. Same decoder.
    "ilogs-gpu-v18.12-short-window-model": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/kvw2_B/merged",
                          coder=dict(segment=4096, spec=7, gate_k=0.25, cpu_draft=8, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-kvw2_B/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=35.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(pairs=dict(dict="model", n=4096, seg="events", rule="file"), m_far=48, m_near=128, fields=("auto", "lnum2"), vmask=True,
                                       marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75, vpack=True,
                                       gains=dict(sample_bytes=16_000_000, epochs=1, lr=1.2e-2), copy_dp_on=True),
                          minify=True, bench_tag="merged@eng", bench_segment=4096),
    # v18.11-no-gains (ablation, not a release): v18.11 without the per-archive norm-gain tuning (no gains header, no
    # tuning in zip), to show what the tuning buys in Fig. 2a.
    "ilogs-gpu-v18.11-no-gains": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/kvw2_B/merged",
                          coder=dict(segment=4096, spec=7, gate_k=0.25, cpu_draft=8, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-kvw2_B/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=35.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(pairs=dict(dict="model", n=4096, seg="events", rule="file"), m_far=48, m_near=128, fields=("auto", "lnum2"), vmask=True,
                                       marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75, vpack=True,),
                          minify=True, bench_tag="merged@eng", bench_segment=4096),
    # v18.11 (= candidate v18.11b; curves 2677831-33: 8K 10.6 min zip, 14.7 min unzip at 12.39; 4K 13.9 at 12.00; v18.11a was
    # 0.1 min slower at 8K for 0.01 less ratio) = v18.10 on kvw2_B: 5K-step heal of the per-KV-head split with v28q itself as packed teacher
    # (finetune 651ecf4); bits vs v28q +0.04 / +0.07% at 4K / 8K (the 2.5K v15c-teacher arms were ~0.36 pt worse)
    "ilogs-gpu-v18.11-short-window-model": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/kvw2_B/merged",
                          coder=dict(segment=4096, spec=7, gate_k=0.25, cpu_draft=8, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-kvw2_B/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=35.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(pairs=dict(dict="model", n=4096, seg="events", rule="file"), m_far=48, m_near=128, fields=("auto", "lnum2"), vmask=True,
                                       marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75, vpack=True,
                                       gains=dict(sample_bytes=16_000_000, epochs=1, lr=1.2e-2)),
                          minify=True, bench_tag="merged@eng", bench_segment=4096),
    # v18.11b (candidate) = v18.10 on kvw2_B: 5K-step heal of the per-KV-head split with v28q itself as packed teacher
    # (finetune 651ecf4); bits vs v28q +0.04 / +0.07% at 4K / 8K (the 2.5K v15c-teacher arms were ~0.36 pt worse)
    "ilogs-gpu-v18.11b-short-window-model": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/kvw2_B/merged",
                          coder=dict(segment=4096, spec=7, gate_k=0.25, cpu_draft=8, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-kvw2_B/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=35.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(pairs=dict(dict="model", n=4096, seg="events", rule="file"), m_far=48, m_near=128, fields=("auto", "lnum2"), vmask=True,
                                       marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75, vpack=True,
                                       gains=dict(sample_bytes=16_000_000, epochs=1, lr=1.2e-2)),
                          minify=True, bench_tag="merged@eng", bench_segment=4096),
    # v18.10 = v18.9 + gate_k 0.25 (A/B 2677652 on v18.9b: steady +0.6% PairLogs, +5.3% enwik8; with head windows 0.25 no longer
    # loses on PairLogs) + ILOGS_GU_EPI3 default on (int32 gate-up requant epilogue, bounds checked per layer at load; A/B 2677657:
    # zip GPU -2.5% / -2.6%, unzip neutral, same archives). Same archive format as v18.9 (gate_k only changes unzip scheduling).
    "ilogs-gpu-v18.10-short-window-model": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/kvw_A/merged",
                          coder=dict(segment=4096, spec=7, gate_k=0.25, cpu_draft=8, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-kvw_A/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=35.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(pairs=dict(dict="model", n=4096, seg="events", rule="file"), m_far=48, m_near=128, fields=("auto", "lnum2"), vmask=True,
                                       marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75, vpack=True,
                                       gains=dict(sample_bytes=16_000_000, epochs=1, lr=1.2e-2)),
                          minify=True, bench_tag="merged@eng", bench_segment=4096),
    # v18.9 (= candidate v18.9a; curves 2677646-48: 8K 15.0 min unzip at 12.37, 2K 13.6 at 11.72; v18.9b was 0.1-0.2 min slower at
    # the same ratio) = v18.8 on kvw_A: v28q healed 2.5K steps with per-KV-head windows (report 01c Sec. 8; int a69385af, meta
    # head_windows: 4 of 8 KV heads of layers 3 and 10 at 117 (layer 3) and 181 (layer 10) + 4 sinks; locals 53/117); bits +0.49% vs the control
    "ilogs-gpu-v18.9-short-window-model": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/kvw_A/merged",
                          coder=dict(segment=4096, spec=7, gate_k=0.5, cpu_draft=8, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-kvw_A/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=35.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(pairs=dict(dict="model", n=4096, seg="events", rule="file"), m_far=48, m_near=128, fields=("auto", "lnum2"), vmask=True,
                                       marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75, vpack=True,
                                       gains=dict(sample_bytes=16_000_000, epochs=1, lr=1.2e-2)),
                          minify=True, bench_tag="merged@eng", bench_segment=4096),
    # v18.9a (candidate) = v18.8 on kvw_A: v28q healed 2.5K steps with per-KV-head windows (report 01c Sec. 8; int a69385af, meta
    # head_windows: 4 of 8 KV heads of layers 3 and 10 at 117 (layer 3) and 181 (layer 10) + 4 sinks; locals 53/117); bits +0.49% vs the control
    "ilogs-gpu-v18.9a-short-window-model": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/kvw_A/merged",
                          coder=dict(segment=4096, spec=7, gate_k=0.5, cpu_draft=8, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-kvw_A/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=35.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(pairs=dict(dict="model", n=4096, seg="events", rule="file"), m_far=48, m_near=128, fields=("auto", "lnum2"), vmask=True,
                                       marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75, vpack=True,
                                       gains=dict(sample_bytes=16_000_000, epochs=1, lr=1.2e-2)),
                          minify=True, bench_tag="merged@eng", bench_segment=4096),
    # v18.9b (candidate) = v18.8 on kvw_B: v28q healed 2.5K steps with per-KV-head windows (report 01c Sec. 8; int af3cf3b9, meta
    # head_windows: 4 of 8 KV heads of layers 3 and 10 at 245 in both layers + 4 sinks; locals 53/117); bits +0.43% vs the control
    "ilogs-gpu-v18.9b-short-window-model": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/kvw_B/merged",
                          coder=dict(segment=4096, spec=7, gate_k=0.5, cpu_draft=8, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-kvw_B/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=35.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(pairs=dict(dict="model", n=4096, seg="events", rule="file"), m_far=48, m_near=128, fields=("auto", "lnum2"), vmask=True,
                                       marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75, vpack=True,
                                       gains=dict(sample_bytes=16_000_000, epochs=1, lr=1.2e-2)),
                          minify=True, bench_tag="merged@eng", bench_segment=4096),
    # v18.8 = v18.7 on the v28q model (v27g + 15K steps, new seed, mix agent 50 / syslog 20 / general 30; int sha256 644be3cb):
    # Fig. 2a-weighted bits -1.99% at 4K / -2.00% at 8K vs v27g (finetune quality_diag); same windows, pairs and archive format
    "ilogs-gpu-v18.8-short-window-model": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/v28q_heal/merged",
                          coder=dict(segment=4096, spec=7, gate_k=0.5, cpu_draft=8, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-v28q/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=35.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(pairs=dict(dict="model", n=4096, seg="events", rule="file"), m_far=48, m_near=128, fields=("auto", "lnum2"), vmask=True,
                                       marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75, vpack=True,
                                       gains=dict(sample_bytes=16_000_000, epochs=1, lr=1.2e-2)),
                          minify=True, bench_tag="merged@eng", bench_segment=4096),
    # v18.7 = v18.6 + zip kernel defaults since 2026-12-11 (ILOGS_QKR32: q/k norm + RoPE in int32; ILOGS_IATT_OREQ: o requant fused into the
    # attention epilogue); same bytes; A/B 2676820 on v18.5: zip GPU -5.3% PairLogs, -5.7% enwik8, steady unzip within 0.2%
    "ilogs-gpu-v18.7-short-window-model": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/v27g_heal/merged",
                          coder=dict(segment=4096, spec=7, gate_k=0.5, cpu_draft=8, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-v27g/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=35.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(pairs=dict(dict="model", n=4096, seg="events", rule="file"), m_far=48, m_near=128, fields=("auto", "lnum2"), vmask=True,
                                       marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75, vpack=True,
                                       gains=dict(sample_bytes=16_000_000, epochs=1, lr=1.2e-2)),
                          minify=True, bench_tag="merged@eng", bench_segment=4096),
    # v18.6 = v18.5 + overlap defaults since 2026-12-11 (ILOGS_ZIP_PREP=1: one vectorized build/upload of all zip calls; TOK_PROC=16;
    # PAIRS_PAR=8; UNZIP_PIPE=4: async done-flags and pinned copies between graph chunks); same archives (job 2676760, /g0 sha on 4 sets);
    # A/B 2676759 zip GPU -2.6/-2.8%, steady unzip +1.1/+0.4%; A/B 2676833 (/g0) zip -9.4% PairLogs, -7.2% enwik8
    "ilogs-gpu-v18.6-short-window-model": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/v27g_heal/merged",
                          coder=dict(segment=4096, spec=7, gate_k=0.5, cpu_draft=8, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-v27g/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=35.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(pairs=dict(dict="model", n=4096, seg="events", rule="file"), m_far=48, m_near=128, fields=("auto", "lnum2"), vmask=True,
                                       marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75, vpack=True,
                                       gains=dict(sample_bytes=16_000_000, epochs=1, lr=1.2e-2)),
                          minify=True, bench_tag="merged@eng", bench_segment=4096),
    # v18.5 = v18.4 with the CPU work of zip and unzip overlapped or vectorized (engine defaults since 2026-12-11: ILOGS_FAST_DETOK,
    # PAR_HOIST, UNZIP_NP, ZIP_NP, PREP_PROC, UNZIP_STREAM; same archives on 4 sets, job 2676520): A/B 2676346 PairLogs zip 156 to 141 s,
    # unzip 71.4 to 67.7 s per 64 MB
    "ilogs-gpu-v18.5-short-window-model": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/v27g_heal/merged",
                          coder=dict(segment=4096, spec=7, gate_k=0.5, cpu_draft=8, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-v27g/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=35.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(pairs=dict(dict="model", n=4096, seg="events", rule="file"), m_far=48, m_near=128, fields=("auto", "lnum2"), vmask=True,
                                       marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75, vpack=True,
                                       gains=dict(sample_bytes=16_000_000, epochs=1, lr=1.2e-2)),
                          minify=True, bench_tag="merged@eng", bench_segment=4096),
    # v18.4 = v18.3 on the re-tiled local attention kernel (ILOGS_IATT_LOC_AUX, engine default since 2026-12-11: a window tile of
    # exactly W keys + the 7 overflow keys in the sink tile; same integers): A/B 2676234 steady +7.5% PairLogs, +7.6% enwik8, same bytes
    "ilogs-gpu-v18.4-short-window-model": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/v27g_heal/merged",
                          coder=dict(segment=4096, spec=7, gate_k=0.5, cpu_draft=8, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-v27g/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=35.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(pairs=dict(dict="model", n=4096, seg="events", rule="file"), m_far=48, m_near=128, fields=("auto", "lnum2"), vmask=True,
                                       marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75, vpack=True,
                                       gains=dict(sample_bytes=16_000_000, epochs=1, lr=1.2e-2)),
                          minify=True, bench_tag="merged@eng", bench_segment=4096),
    # v18.3 = v18.2-short-window-model on v27g = pair_v26p4096 with globals 3 at 512 and 10 at 1,024, 5K-step heal
    # (finetune f04bfe5, int 41b9f947): healed bits +2.20% (agent / syslog / PairLogs mean), +0.51% enwik8; projected +12% / +9% steady
    # A/B 2676034 (64 MB, 2 reps, exact): steady +13.8% PairLogs, +11.1% enwik8 (2,449 slots); unzip 71 to 63 s / 113 to 108 s;
    # ratio -2.6% PairLogs, -0.2% enwik8, -2.3% agent, -0.7% syslog. The long-window part of v18.3 is v18.2-long-window-model.
    "ilogs-gpu-v18.3-short-window-model": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/v27g_heal/merged",
                          coder=dict(segment=4096, spec=7, gate_k=0.5, cpu_draft=8, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-v27g/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=35.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(pairs=dict(dict="model", n=4096, seg="events", rule="file"), m_far=48, m_near=128, fields=("auto", "lnum2"), vmask=True,
                                       marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75, vpack=True,
                                       gains=dict(sample_bytes=16_000_000, epochs=1, lr=1.2e-2)),
                          minify=True, bench_tag="merged@eng", bench_segment=4096),
    "ilogs-gpu-v18.3c-short-window-model": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/v27g_heal/merged",
                          coder=dict(segment=4096, spec=7, gate_k=0.5, cpu_draft=8, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-v27g/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=35.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(pairs=dict(dict="model", n=4096, seg="events", rule="file"), m_far=48, m_near=128, fields=("auto", "lnum2"), vmask=True,
                                       marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75, vpack=True,
                                       gains=dict(sample_bytes=16_000_000, epochs=1, lr=1.2e-2)),
                          minify=True, bench_tag="merged@eng", bench_segment=4096),
    "ilogs-gpu-v18.2-long-window-model": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/v18wc_long/merged",
                          coder=dict(segment=32768, spec=7, gate_k=0.5, cpu_draft=8, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-v18wc_long/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=48.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(m_far=64, m_near=192, fields=("auto", "lnum2"), vmask=True, marker=151669, vmask_min_tokens=1_750_000,
                                       vmask_max_frac=0.75, vpack=True, gains=dict(sample_bytes=16_000_000, epochs=1, lr=1.2e-2)),
                          minify=True, bench_tag="merged@eng", bench_segment=32768),
    "ilogs-gpu-v17.6-s4k": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/pair_v26p4096/merged",
                          coder=dict(segment=4096, spec=7, gate_k=1.0, cpu_draft=8, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-pair_v26p4096/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=35.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(pairs=dict(dict="model", n=4096, seg="events", rule="file"), m_far=48, m_near=128, fields=("auto",), vmask=True,
                                       marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75, vpack=True,
                                       gains=dict(sample_bytes=16_000_000, epochs=1, lr=1.2e-2)),
                          minify=True, bench_tag="merged@eng", bench_segment=4096),
    # v17.6q-s4k: v17.6-s4k + the corpus n-gram index on pair events (ix_a1bgp4096: corpus_a1bg packed with p4096_a1bg, 0.754
    # events per token; 42.1M entries, 480 MB, not in the archive; finetune b9cd8fd).
    "ilogs-gpu-v17.6q-s4k": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/pair_v26p4096/merged",
                          coder=dict(ngram_index="/data20/chandan.singh/models/ilogs-ngram-index/ix_a1bgp4096", segment=4096, spec=7, gate_k=1.0, cpu_draft=8, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-pair_v26p4096/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=35.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(pairs=dict(dict="model", n=4096, seg="events", rule="file"), m_far=48, m_near=128, fields=("auto",), vmask=True,
                                       marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75, vpack=True,
                                       gains=dict(sample_bytes=16_000_000, epochs=1, lr=1.2e-2)),
                          minify=True, bench_tag="merged@eng", bench_segment=4096),
    # v17.2-s8k: v21l12 (12 layers from v20l14, dropping its stored layers 4 and 6; 7.5K-step heal; int sha 5995a49c) at
    # 8,192-token segments, gating + CPU drafts. Held-out GB stream vs v18wd_long: +6.8 to +7.2% agent bits (+3.6% vs v20l14).
    "ilogs-gpu-v17.2-s8k": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/v21l12_heal/merged",
                          coder=dict(segment=8192, spec=7, gate_k=1.0, cpu_draft=8, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-v21l12/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=55.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(m_far=64, m_near=192, vmask=True, marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75,
                                       gains=dict(sample_bytes=16_000_000, epochs=1, lr=1.2e-2)),
                          minify=True, bench_tag="merged@eng", bench_segment=8192),
    # v17.2-s4k: v21l12 (12 layers from v20l14, dropping its stored layers 4 and 6; 7.5K-step heal; int sha 5995a49c) at
    # 4,096-token segments, gating + CPU drafts. Held-out GB stream vs v18wd_long: +6.8 to +7.2% agent bits (+3.6% vs v20l14).
    "ilogs-gpu-v17.2-s4k": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/v21l12_heal/merged",
                          coder=dict(segment=4096, spec=7, gate_k=1.0, cpu_draft=8, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-v21l12/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=55.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(m_far=64, m_near=192, vmask=True, marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75,
                                       gains=dict(sample_bytes=16_000_000, epochs=1, lr=1.2e-2)),
                          minify=True, bench_tag="merged@eng", bench_segment=4096),
    # v17.0-l14-s4k-g: v17.0-l14-s4k + speculation gating (gate_k 1.0, spec 7) + CPU draft tables (cpu_draft 8 workers); unzip only, same archive.
    "ilogs-gpu-v17.0-l14-s4k-g": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/v19l14_8k_heal/merged",
                          coder=dict(segment=4096, spec=7, gate_k=1.0, cpu_draft=8, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-v19l14_8k/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=55.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(m_far=64, m_near=192, vmask=True, marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75,
                                       gains=dict(sample_bytes=16_000_000, epochs=1, lr=1.2e-2)),
                          minify=True, bench_tag="merged@eng", bench_segment=4096),
    # v15.4-l14a: v15.4-l14 with l14a (14 layers, agent-heavy heal from v15b, 5,000 steps; int sha 1f785d68). Held-out GB stream
    # bpb at 32K vs v14.1 + marker: agent +3.6%, syslog +0.9% (l14s about 1 point worse on both; ilogs-finetune 2026-12-09).
    "ilogs-gpu-v15.4-l14a": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/lyr_l14a/merged",
                          coder=dict(segment=32768, spec=3, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-l14a/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=55.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(m_far=64, m_near=192, vmask=True, marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75),
                          minify=True, bench_tag="merged@eng", bench_segment=32768),
    # v15.4-l14a-s16k: the fast setting, l14a at 16K segments. Held-out agent GB archive (job 2667676, same job): ratio 24.49
    # vs v15.4 32K 27.36 (-10.5%) at 64.6K vs 31.5K tok/s steady unzip (2.05x).
    "ilogs-gpu-v15.4-l14a-s16k": dict(kind="engine", model="/data20/chandan.singh/runs/lp03_ft/lyr_l14a/merged",
                          coder=dict(segment=16384, spec=3, spec_adapt=True, n3=0.0,
                                     int_model="/data20/chandan.singh/models/ilogs-int-v3-l14a/model.safetensors",
                                     zip_rows=16384, portable=True, kv_gb=55.0, dedup=48, dedup_near=192, hoist=64, dedup_cols=True, frame2=True),
                          archive=dict(m_far=64, m_near=192, vmask=True, marker=151669, vmask_min_tokens=1_750_000, vmask_max_frac=0.75),
                          minify=True, bench_tag="merged@eng", bench_segment=16384),
}


# Report 00 Fig. 3 ablation B (2026-12-12): ilogs-gpu-v19.7 without the compression engine of report 04's kinds "archive
# format", "speculation" and "CPU": no hoisting, no typed-field side streams, no copies (dedup 0 here; the bench arm sets
# m_far / m_near above any input), no speculative or CPU drafts (spec 0, cpu_draft 0; the bench also passes GB_SPEC=0) and the
# CPU pipeline switched off by env (ILOGS_PAR_HOIST / PREP_PROC / FIELDS_PAR / PARSE_FAST / TOK_NATIVE / UNZIP_PIPE / DP_SPLIT
# = 0). Kept: v19.7's model, token pairs (model vocabulary), the vocabulary mask (needed with pairs) and one archive per chunk.
VERSIONS["ilogs-gpu-v19.7-no-engine"] = dict(
    VERSIONS["ilogs-gpu-v19.7"],
    coder=dict(VERSIONS["ilogs-gpu-v19.7"]["coder"], spec=0, cpu_draft=0, spec_adapt=False, dedup=0, dedup_near=0, hoist=0, dedup_cols=False),
    archive=dict(VERSIONS["ilogs-gpu-v19.7"]["archive"], fields=(), m_far=10**9, m_near=10**9))


# Report 00 Fig. 3 ablation A (2026-12-12): ilogs-gpu-v19.7 with the stock Qwen3-0.6B-Base (28 layers, all global, not
# fine-tuned) in place of kvw16_B, in kvw16_B's integer format without training (slurm_scripts/il00_base_model_build.sh:
# qwen3.merge_and_save under kvw16_B's QAT spec, static_steps.py, intv3_ref build --vocab 151669). The base model has no token
# pairs and no trained splice marker, so the archive drops pairs and marker (bench arm 48/128, not 48/128/mk); kv_gb sized for
# 28 global layers on one 80 GB H100. Everything else (copies, hoisting, field side streams, speculative + CPU drafts) as v19.7.
VERSIONS["ilogs-gpu-v19.7-base-model"] = dict(
    VERSIONS["ilogs-gpu-v19.7"], model="/data20/chandan.singh/models/ilogs-merged-qwen3-0.6b-base",
    coder=dict(VERSIONS["ilogs-gpu-v19.7"]["coder"], int_model="/data20/chandan.singh/models/ilogs-int-v3-qwen3-0.6b-base/model.safetensors", kv_gb=55.0),
    archive={k: v for k, v in VERSIONS["ilogs-gpu-v19.7"]["archive"].items() if k not in ("pairs", "marker")})
# Ablation A+B: the base model above without the compression engine, exactly as ilogs-gpu-v19.7-no-engine (same coder and archive
# changes; the bench also passes its env switches and arm 1000000000/1000000000, without /mk).
VERSIONS["ilogs-gpu-v19.7-base-model-no-engine"] = dict(
    VERSIONS["ilogs-gpu-v19.7-base-model"],
    coder=dict(VERSIONS["ilogs-gpu-v19.7-base-model"]["coder"], spec=0, cpu_draft=0, spec_adapt=False, dedup=0, dedup_near=0, hoist=0, dedup_cols=False),
    archive=dict(VERSIONS["ilogs-gpu-v19.7-base-model"]["archive"], fields=(), m_far=10**9, m_near=10**9))


# v20 pruned-model candidates (2026-12-12): ilogs-gpu-v19.10 with the depth-cut kvw16_B heals of ilogs-finetune (commit d1b5ab7;
# 15K steps on mix v5, LR 3e-5). P13 = 13 layers (stored layer 5 dropped; int 02fc3c6d), P12 = 12 layers (stored 4 and 5 dropped;
# int 20b6dbb2). Same pair dictionary (p4096_a1bg, sha 93a4d9cb) and per-layer windows / head windows re-indexed in the int meta
# and the merged config.json (the engine asserts they agree). Everything else, kv_gb included, equal to v19.10.
for _n, _d in (("p13", "prn13"), ("p12", "prn12")):
    VERSIONS[f"ilogs-gpu-v20-{_n}-cand"] = dict(
        VERSIONS["ilogs-gpu-v19.10"], model=f"/data20/chandan.singh/runs/lp03_ft/{_d}_heal/merged",
        coder=dict(VERSIONS["ilogs-gpu-v19.10"]["coder"], int_model=f"/data20/chandan.singh/models/ilogs-int-v3-{_d}/model.safetensors"))
    # -nmix: the same on ilogs-gpu-v19.11's archive (+ the exact n-gram draft mixture, nmix table 1, fit with the v19 model)
    VERSIONS[f"ilogs-gpu-v20-{_n}-nmix-cand"] = dict(VERSIONS[f"ilogs-gpu-v20-{_n}-cand"],
                                                     archive=dict(VERSIONS["ilogs-gpu-v19.10"]["archive"], nmix=1))
# Round 2 (2026-12-13): the same depth cuts re-healed at LR 1.2e-4 (ilogs-finetune; bits vs v19 +1.03% (P12) at 4K), on
# ilogs-gpu-v19.11 (nmix=1) with kv_gb 42 (P13 knob sweep, jobs 2679304/05/17: more slots, same bytes, J -0.1 to -0.17).
for _n, _d in (("p12lr4", "prn12_lr4"), ("p13lr4", "prn13_lr4")):
    VERSIONS[f"ilogs-gpu-v20-{_n}-cand"] = dict(
        VERSIONS["ilogs-gpu-v19.11"], model=f"/data20/chandan.singh/runs/lp03_ft/{_d}/merged",
        coder=dict(VERSIONS["ilogs-gpu-v19.11"]["coder"], int_model=f"/data20/chandan.singh/models/ilogs-int-v3-{_d}/model.safetensors", kv_gb=42.0))


# v20 (2026-12-13; user: v20 = the best iteration of the pruned-model round) = v19.11 (v19.10 + exact n-gram draft mixture) on the
# 12-layer model prn12_lr4 (stored layers 4, 5 dropped from kvw16_B, healed 15K steps at LR 1.2e-4, KD 0.5 on mix v5; bits vs v19
# +1.0%, agent -0.35%, syslog -0.80%), kv_gb 42 (3,141+ slots), default segment 16K. Per GB with a same-job v19.11 control (jobs
# 2679798-801, PairLogs steady rate from 128 MB runs): 2K 11.41 J 19.76, 4K 11.75 J 20.29, 8K 12.26 J 20.90, 16K 12.45 J 21.08
# (v19.10 8K: 12.16, J 23.05). The 13-layer variant (prn13_lr4, bits -0.25% vs v19) keeps v19.11's ratio at ~1 J less: 8K 12.40
# J 21.76, 16K 12.59 J 21.96 (jobs 2679808-11); it is the frontier point above ratio 12.45. Exact round trips, deterministic.
# 2026-12-13, user: "make the 13-layer model the default": ilogs-gpu-v20 is now the 13-layer prn13_lr4 at 16K (12.59, J 21.96);
# the 12-layer model stays as ilogs-gpu-v20-12-layer (16K 12.45, J 21.08). Both were first defined the other way round (commit adcc490).
VERSIONS["ilogs-gpu-v20"] = dict(VERSIONS["ilogs-gpu-v20-p13lr4-cand"], coder=dict(VERSIONS["ilogs-gpu-v20-p13lr4-cand"]["coder"], segment=16384), bench_segment=16384)
VERSIONS["ilogs-gpu-v20-12-layer"] = dict(VERSIONS["ilogs-gpu-v20-p12lr4-cand"], coder=dict(VERSIONS["ilogs-gpu-v20-p12lr4-cand"]["coder"], segment=16384), bench_segment=16384)
# v20.1 (2026-12-13, small-input agent) = v20 + a middle size tier: inputs of (1, 4] MiB are coded at segment 8K with the full
# vocabulary (archive version 6), so a 2-4 MB input has 2x the 16K segments to decode in parallel. Ratio-neutral (2 MB +1.1%,
# 4 MB -0.3%); warm fresh-process J (Fig. 2a weights, n=2) 2 MB 34.5 -> 27.0 s, 4 MB 32.7 -> 27.8 s (cold: 109.5 -> 90.9, 104.0
# -> 104.0); above 4 MiB the archive bytes are exactly v20's (16K). Shorter segments win more J (4K: 10 MB 41.5 -> 30.2 s, 32 MB
# 75.1 -> 61.3 s) but lose about 4% ratio, so they are not in this version.
VERSIONS["ilogs-gpu-v20.1"] = dict(VERSIONS["ilogs-gpu-v20"], archive=dict(VERSIONS["ilogs-gpu-v20"]["archive"],
                                   size_tiers=[(1 << 20, dict(segment=2048, vfull_max_tokens=1 << 40)),
                                               (4 << 20, dict(segment=8192, vfull_max_tokens=1 << 40))]))
# v20.2 (2026-12-13, overlap agent; Fable's Linux overlap plan, lever 2) = v20.1 + pipelined zip edges, same archive bytes: the bounds
# of each finished batch of segments go to pinned host memory without a sync and are range-coded in a worker thread during the
# pass (zip_stream), and the pass's tokens go up as one int32 array with the input rows built on the GPU (zip_up32). Same-job A/B
# on one H100 (job 2680414, warm replicate, Fig. 2a weights): 16K zip 8.21 -> 7.95 min per GB (-3.2%), unzip 12.08 (same), J 21.94 ->
# 21.62 (-1.5%); 4K J 21.13 -> 20.81. All 11 (set, segment) archives byte-identical to flag-off, every round trip exact.
VERSIONS["ilogs-gpu-v20.2"] = dict(VERSIONS["ilogs-gpu-v20.1"], coder=dict(VERSIONS["ilogs-gpu-v20.1"]["coder"], zip_stream=True, zip_up32=True))
# v21 candidates (2026-12-14): ilogs-gpu-v20.2 with ilogs-finetune's v6-13L heal (13 layers; kept original layers
# 0,1,2,6,10,11,16,19,20,21,22,26,27, i.e. v19's stored layer 7 (orig. 18) dropped, not P13_lr4's stored 5; windows from config /
# int meta) at steps 22,500 and 30,000 (final). Everything else equal to v20.2.
for _n, _m, _i in (("s22500", "merged_step22500", "v6_13l_step22500"), ("s30000", "merged", "v6_13l")):
    VERSIONS[f"ilogs-gpu-v21-cand-{_n}"] = dict(
        VERSIONS["ilogs-gpu-v20.2"], model=f"/data20/chandan.singh/runs/lp03_ft/v6_13l/{_m}",
        coder=dict(VERSIONS["ilogs-gpu-v20.2"]["coder"], int_model=f"/data20/chandan.singh/models/ilogs-int-v3-{_i}/model.safetensors"))
# w53: v6-13L 30K with its stored layer 5 (orig. 11) cut from window 117 to 53 (P13_lr4's window set
# [53,117,53,512,53,53,53,53,53,1024,53,117,53], from the merged config / int meta) and healed 3K steps.
VERSIONS["ilogs-gpu-v21-cand-w53"] = dict(
    VERSIONS["ilogs-gpu-v20.2"], model="/data20/chandan.singh/runs/lp03_ft/v6_13l_w53/merged",
    coder=dict(VERSIONS["ilogs-gpu-v20.2"]["coder"], int_model="/data20/chandan.singh/models/ilogs-int-v3-v6_13l_w53/model.safetensors"))
# w53b: the same architecture, last merge of the continued heal (the v21 model by the DEV rule; int sha 594a05c5).
VERSIONS["ilogs-gpu-v21-cand-w53b"] = dict(
    VERSIONS["ilogs-gpu-v20.2"], model="/data20/chandan.singh/runs/lp03_ft/v6_13l_w53b/merged",
    coder=dict(VERSIONS["ilogs-gpu-v20.2"]["coder"], int_model="/data20/chandan.singh/models/ilogs-int-v3-v6_13l_w53b/model.safetensors"))
# v20.2-nomix (2026-12-13, type panel agent; research arm, not a release): ilogs-gpu-v20.2 with the n-gram draft mixture off
# (archive nmix None: no version-7 wrapper), everything else equal, for the mixture on / off check of
# data/benchmarks/results/fable_overfit_critique.md Sec. 2 (data/benchmarks/type_panel/bench.py).
VERSIONS["ilogs-gpu-v20.2-nomix"] = dict(VERSIONS["ilogs-gpu-v20.2"], archive=dict(VERSIONS["ilogs-gpu-v20.2"]["archive"], nmix=None))

# v20.3 (2026-12-13, type panel fixes agent) = v20.2 + a per-archive switch for the n-gram mixture (archive nmix_probe): zip runs the
# GPU pass plain, derives each segment's mixed bounds from the plain ones on the CPU (ngram_mix.mixed_bounds_np, the GPU kernel's
# integer formula), range-codes both and keeps the mixture only if it is shorter over the whole input including the 2-byte
# wrapper (EngineCoder._zip_nmix_choice). Kept: the archive equals v20.2's; dropped: v20.2-nomix's (no version-7 wrapper). No
# archive format change. Results: data/benchmarks/results/type_panel/v203_*.json and that README's v20.3 section.
VERSIONS["ilogs-gpu-v20.3"] = dict(VERSIONS["ilogs-gpu-v20.2"], archive=dict(VERSIONS["ilogs-gpu-v20.2"]["archive"], nmix_probe=True))
# v21-cand-w53b-v203 (2026-12-13, main's request): v20.3's rules (per-archive mixture choice) with the w53b model and coder.
VERSIONS["ilogs-gpu-v21-cand-w53b-v203"] = dict(VERSIONS["ilogs-gpu-v21-cand-w53b"], archive=dict(VERSIONS["ilogs-gpu-v20.3"]["archive"]))
# v21-cand-long-window (2026-12-13): the high-ratio line on v20.3's rules. ilogs-gpu-v19.9-long-window-model (v18wc_long, 20 layers,
# no token pairs, kv_gb 48, copies 64/192) plus what of v20.x applies to it: pipelined zip edges (zip_stream, zip_up32), the n-gram
# mixture with v20.3's per-archive choice (nmix 1 + nmix_probe; the table is fixed per version, so exact on any model), and
# v20.3's small-archive layout (fmt 1, compact, size tiers). Not applicable: token pairs (the model has no pair rows) and with them
# the pair-model copy thresholds 48/128; kv_gb 42 (sized for 13 layers).
VERSIONS["ilogs-gpu-v21-cand-long-window"] = dict(
    VERSIONS["ilogs-gpu-v19.9-long-window-model"],
    coder=dict(VERSIONS["ilogs-gpu-v19.9-long-window-model"]["coder"], zip_stream=True, zip_up32=True),
    archive=dict(VERSIONS["ilogs-gpu-v19.9-long-window-model"]["archive"],
                 **{k: VERSIONS["ilogs-gpu-v20.3"]["archive"][k] for k in ("nmix", "nmix_probe", "fmt", "compact_max_bytes", "size_tiers")}))


def build(name, model_path=None):
    """The coder of a version (without the minify step: apply ilogs_research.minify.minify_exact to the input first when
    VERSIONS[name]["minify"]). model_path: a local copy of the model (default: the Hugging Face id)."""
    v = VERSIONS[name]
    if v["kind"] == "cpu":
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from .codec import ArithmeticCoder
        path = model_path or v["model"]
        lm = AutoModelForCausalLM.from_pretrained(path, dtype=getattr(torch, {"fp32": "float32"}[v["precision"]])).eval()
        return ArithmeticCoder(lm, AutoTokenizer.from_pretrained(path), **v["codec"])
    if v["kind"] == "engine":
        from .engine_coder import EngineCoder
        return EngineCoder(model_path or v["model"], **v["coder"])
    from .vllm_coder import VllmCoder
    return VllmCoder(model_path or v["model"], quantization=v["quantization"], **v["coder"])

# Last-round lever arms (2026-12-13, final engineering agent; research arms, not releases; data/benchmarks/type_panel/fin_bench.py,
# results data/benchmarks/results/type_panel/fin_*.json). Each is ilogs-gpu-v21-cand-w53b-v203 with one archive rule changed (same
# coder, so the bench switches arms without reloading); names have the candidate's length, so the format-3 header (coder named in
# full: no registry id) costs the same bytes. tier8m / tier32: the 8K full-vocabulary tier reaches up to 8 / 32 MiB instead of 4 MiB
# (16K above). wcol-a / wcol-c: table integer columns to a side stream (ilogs/archive/wcol.py), tab / space tables, or also comma.
_C21 = VERSIONS["ilogs-gpu-v21-cand-w53b-v203"]
for _n, _mx in (("tier8m", 8 << 20), ("tier32", 32 << 20)):
    VERSIONS[f"ilogs-gpu-v21-fin-arm-{_n}"] = dict(_C21, archive=dict(_C21["archive"], size_tiers=[
        (1 << 20, dict(segment=2048, vfull_max_tokens=1 << 40)), (_mx, dict(segment=8192, vfull_max_tokens=1 << 40))]))
for _n, _f in (("wcol-a", "wcol"), ("wcol-c", "wcolc")):
    VERSIONS[f"ilogs-gpu-v21-fin-arm-{_n}"] = dict(_C21, archive=dict(_C21["archive"], fields=tuple(_C21["archive"]["fields"]) + (_f,)))
# b64run: base64 runs whose decoded bytes are incompressible go to a byte side stream (ilogs/archive/b64.py, field option "b64").
VERSIONS["ilogs-gpu-v21-fin-arm-b64run"] = dict(_C21, archive=dict(_C21["archive"], fields=tuple(_C21["archive"]["fields"]) + ("b64",)))
# v21-cand-final-eng (2026-12-13, final engineering agent) = ilogs-gpu-v21-cand-w53b-v203 + the last-round levers that passed the
# DEV gate: base64 runs whose decoded bytes LZMA cannot shrink by 5% leave the text for a byte side stream (field option "b64",
# ilogs/archive/b64.py; side-blob kind byte 24, decoded by the same gb_fields restore path, so older archives are unchanged and still
# read). Lever sweep on DEV (fin_b64.json): Base64 / binary-ish ratio +1.01%, J -43%; fires on no other DEV file and on no Table 1
# set. Not adopted: table integer columns (wcol: DEV logs -2.1% ratio) and the 8K tier up to 8 / 32 MiB (CSV ghcn -3.3% ratio).
# Also nmix_skip_seg 1024 (main's request, from the full v21 curve): segments of <= 1K tokens skip the per-archive mixture probe and
# code plain (the probe switched the mixture off on every set there and cost 37-105 s of CPU per 64 MB); no API path uses such
# segments (tiers 2K / 8K / 16K), so the DEV panel is unchanged by it; checked on the Table 1 sets at 512 and 1K (fin_t1.json).
VERSIONS["ilogs-gpu-v21-cand-final-eng"] = dict(_C21, archive=dict(_C21["archive"], fields=tuple(_C21["archive"]["fields"]) + ("b64",),
                                                                   nmix_skip_seg=1024))
# v21-cand-final-eng-xz (2026-12-13, xz pick agent) = ilogs-gpu-v21-cand-final-eng + the API's xz pick (archive option xz_pick,
# read by ilogs/api.py only, not by gb_archive): a text frame >= 64 KiB is also coded with raw LZMA2 9e in background threads while
# the model codes it and is written as a mode-3 frame when that is smaller. Frames <= 1 MiB compare exactly; larger frames wait for
# the whole-frame LZMA2 run only when a 16 x 64 KiB strided sample's xz ratio is >= 0.85 x the model frame's ratio (api.XZ_COMMIT).
# Model frames, and so the Table 1 archives, are unchanged. DEV gate PASS (xz_pick.json, jobs 2686461 / 2686431): no type ratio
# loss, type-mean J -0.8% (zip +2-4% from the background thread where nothing is picked), DEV picks only ca_bundle.pem; stress:
# Loghub Mac 4 MiB 18.23 -> 26.87, UTF-16 logs 8.60 -> 9.47 (misses: Thunderbird 23.33 vs xz 25.15, UTF-16 docs 12.29 vs 14.95).
VERSIONS["ilogs-gpu-v21-cand-final-eng-xz"] = dict(VERSIONS["ilogs-gpu-v21-cand-final-eng"],
                                                   archive=dict(VERSIONS["ilogs-gpu-v21-cand-final-eng"]["archive"], xz_pick=True))
# v21-cand-v7s (2026-12-13, release agent) = ilogs-gpu-v21-cand-final-eng-xz with the model swapped to v7s_lr12 (the short-window
# model picked by the fixed selection rule: the 13-layer w53b architecture continued on the decontaminated mix v7; DEV 4K clean
# macro -0.13% bits vs w53b). int sha256 eed7f465. Nothing else is model-specific: the int file's meta has w53b's windows, head
# windows, kept layers and pair dictionary (p4096_a1bg, sha 93a4d9cb; archive pairs dict "model" reads it from there); only the
# calibration stats differ (re-derived by the int build); the n-gram mixture table is fixed per version; no norm gains.
# Results (2026-12-13): per GB vs a same-job final-eng-xz (prn_gb_table_v21_final.json, jobs 2687225-31) ratio +0.15% to +0.30%
# at 512-32K, J -0.16 to -0.35 at 4K-32K (16K: 12.745, J 22.78); Loghub -0.27% to -0.33% ratio, J -0.1 to -0.2. DEV panel vs
# final-eng-xz (fin_v7s.json): type-mean ratio +0.20%, worst type -0.04%, type-mean J -1.4%, exact. FINAL v1 look #2 vs v20.2:
# PASS (type-mean ratio +0.67%, worst type +0.23%, J +0.8%; final_v1/look2_summary.json).
VERSIONS["ilogs-gpu-v21-cand-v7s"] = dict(
    VERSIONS["ilogs-gpu-v21-cand-final-eng-xz"], model="/data20/chandan.singh/runs/lp03_ft/v7s_lr12/merged",
    coder=dict(VERSIONS["ilogs-gpu-v21-cand-final-eng-xz"]["coder"], int_model="/data20/chandan.singh/models/ilogs-int-v3-v7s_lr12/model.safetensors"))
# v21-cand-v7l (2026-12-13, long-window release agent) = ilogs-gpu-v21-cand-long-window (v18wc_long architecture and windows, 20
# layers, no token pairs, copies 64/192, kv_gb 48, v20.3's per-archive mixture choice and small-archive layout) with the model
# swapped to v7l_lr6 (v18wc_long healed on the decontaminated mix v7, picked by the fixed selection rule; int sha256 c4fe32c5;
# DEV long panel 16K clean macro -1.02% bpb vs v18wc_long, 32K -0.99%), plus the final-eng-xz archive options that apply to a
# model without pairs: base64 side stream (field "b64"), no mixture probe at <= 1K segments (nmix_skip_seg; no API path of this
# model uses such segments) and the API's xz pick (xz_pick). Mixture: nmix 1 + nmix_probe as the control (the probe decides).
VERSIONS["ilogs-gpu-v21-cand-v7l"] = dict(
    VERSIONS["ilogs-gpu-v21-cand-long-window"], model="/data20/chandan.singh/runs/lp03_ft/v7l_lr6/merged",
    coder=dict(VERSIONS["ilogs-gpu-v21-cand-long-window"]["coder"], int_model="/data20/chandan.singh/models/ilogs-int-v3-v7l_lr6/model.safetensors"),
    archive=dict(VERSIONS["ilogs-gpu-v21-cand-long-window"]["archive"],
                 fields=tuple(VERSIONS["ilogs-gpu-v21-cand-long-window"]["archive"]["fields"]) + ("b64",),
                 **{k: VERSIONS["ilogs-gpu-v21-cand-final-eng-xz"]["archive"][k] for k in ("nmix_skip_seg", "xz_pick")}))

# ilogs-gpu-v21 (2026-12-13, final release, short-window line) = ilogs-gpu-v21-cand-v7s: the v7s_lr12 int model (13 layers,
# w53b's windows, continued on the decontaminated mix v7) with the final engine rules (v20.3 + base64 side stream + no mixture
# probe at <=1K segments + sampled xz pick). FINAL v1 look #2 (pre-registered 76dcf114) passed every criterion vs v20.2:
# type-mean ratio +0.67%, order-averaged J +0.8%, exact and deterministic. Full curve: data/benchmarks/results/v15_gb/prn_gb_table_v21_final.json.
VERSIONS["ilogs-gpu-v21"] = dict(VERSIONS["ilogs-gpu-v21-cand-v7s"])
# ilogs-gpu-v21.1 (2026-12-13, probe agent) = ilogs-gpu-v21 with the per-archive mixture probe batched (archive nmix_probe=2,
# engine_coder._NmixBatcher): v21's probe ran one pool task per segment (about 5 ms of mostly fixed CPU cost each, partly under
# the GIL), so its CPU time grew with the segment count and slowed the thread driving the GPU (zip 9.64 min per GB at 2K vs 8.08
# at 1K, where the probe is skipped). The batched probe computes the same mixed bounds and code lengths, so it takes the same
# decision and writes the same bytes as ilogs-gpu-v21 at every segment length; the mixed bounds' range coding (the native encoder
# holds the GIL) runs in a forked child, in the thread where the process may not fork. Results (prn_gb_table_v21_1.json, same-job
# v21 control, both orders): identical archives at every segment and on DEV / API inputs; zip per GB 7.79 / 7.88 / 8.06 / 8.17 /
# 8.18 / 8.19 / 8.19 min at 512-32K (v21: 7.75 / 7.92 / 9.20 / 8.64 / 8.64 / 8.64 / 8.64), J -1.34 at 2K and about -0.48 at 4K-32K.
VERSIONS["ilogs-gpu-v21.1"] = dict(VERSIONS["ilogs-gpu-v21"], archive=dict(VERSIONS["ilogs-gpu-v21"]["archive"], nmix_probe=2))
# the release file of ilogs-gpu-v21.1 (2026-12-14, ilogs-api): the v7s_lr12 int with the same tensors and its metadata's local
# paths scrubbed (pairs dict_path relative), as uploaded to imodels/ilogs-lm; ilogs-gpu-v21 keeps the original file
VERSIONS["ilogs-gpu-v21.1"]["coder"] = dict(VERSIONS["ilogs-gpu-v21.1"]["coder"], int_model="/data20/chandan.singh/models/ilogs-lm/model.safetensors")

# ilogs-gpu-v21-long-window (2026-12-13, final release, long-window line) = ilogs-gpu-v21-cand-v7l: the v7l_lr6 int model (20
# layers, v18wc_long's windows, healed on the decontaminated mix v7) with the final engine rules. FINAL v1 look #3 (pre-registered
# 1b8dad10) passed every criterion vs ilogs-gpu-v21-cand-long-window: type-mean ratio +1.25%, J -4.8%, exact and deterministic.
# Per GB: 8K 14.08, 16K 14.60, 32K 15.04 at the control's J (data/benchmarks/results/v15_gb/prn_gb_table_v21_final_long.json).
VERSIONS["ilogs-gpu-v21-long-window"] = dict(
    VERSIONS["ilogs-gpu-v21-cand-v7l"],  # the release file (2026-12-14, ilogs-api): the v7l_lr6 int with the same tensors and
    coder=dict(VERSIONS["ilogs-gpu-v21-cand-v7l"]["coder"],  # its metadata's local paths scrubbed, as uploaded to imodels/ilogs-lm-long
               int_model="/data20/chandan.singh/models/ilogs-lm-long/model.safetensors"))

# Report 00 Fig. 3 & the ablation table relative to the final release (2026-12-14, ilogs-reports; user via ilogs-main: "ablations
# relative to these"): ilogs-gpu-v21.1 with one knob changed each, run per GB at 8K on the 64 MB rate sets against a same-job
# v21.1 control (slurm_scripts/il00_ablate21.sh; rows tagged "abl21-<knob>" in v15_gb/bench.jsonl). Not run: b64 (fires on
# no Table 1 set), xz_pick (read by ilogs/api.py only), per-archive norm gains (v21.1 has none), the vocabulary mask (token
# pairs need the packed vocabulary: "pair packing needs the packed vocabulary", smoke job 2688314).
_R = VERSIONS["ilogs-gpu-v21.1"]
_NOENG_C = dict(spec=0, cpu_draft=0, spec_adapt=False, dedup=0, dedup_near=0, hoist=0, dedup_cols=False, zip_stream=False, zip_up32=False)
_ABL21 = {
    # Fig. 3 groups, as for v19.7 (ilogs-gpu-v19.7-no-engine / -base-model / -base-model-no-engine), plus the engine parts added since:
    # the n-gram mixture (nmix) and pipelined zip edges (zip_stream / zip_up32) also leave with the engine
    "noengine": dict(_R, coder=dict(_R["coder"], **_NOENG_C), archive=dict(_R["archive"], fields=(), m_far=10**9, m_near=10**9, nmix=None)),
    "basemodel": dict(_R, model="/data20/chandan.singh/models/ilogs-merged-qwen3-0.6b-base",
                      coder=dict(_R["coder"], int_model="/data20/chandan.singh/models/ilogs-int-v3-qwen3-0.6b-base/model.safetensors", kv_gb=55.0),
                      archive={k: v for k, v in _R["archive"].items() if k not in ("pairs", "marker")}),
    # single knobs
    "nmix": dict(_R, archive=dict(_R["archive"], nmix=None)),  # no n-gram mixture in the coding CDF (None: off; 0 would read $ILOGS_NMIX_TABLE)
    # no speculative unzip (no drafts at all), on the mixture-free build: unzip without speculation fails with the n-gram mixture on
    # (smoke job 2688314, gpu-range error), so the speculation factor is this arm over "nmix" (the two differ only in speculation)
    "nospec": dict(_R, coder=dict(_R["coder"], spec=0, cpu_draft=0, spec_adapt=False), archive=dict(_R["archive"], nmix=None)),
    "nocpudraft": dict(_R, coder=dict(_R["coder"], cpu_draft=0)),  # speculation with the GPU drafts only
    "nocopies": dict(_R, coder=dict(_R["coder"], dedup=0, dedup_near=0)),  # no copies (the bench arm also sets m_far / m_near to 1e9)
    "nofields": dict(_R, archive=dict(_R["archive"], fields=())),  # no typed-field side streams
    "nohoist": dict(_R, coder=dict(_R["coder"], hoist=0, dedup_cols=False)),  # no hoisting of repeated lines / columns
    "nopipe": dict(_R, coder=dict(_R["coder"], zip_stream=False, zip_up32=False)),  # no pipelined zip edges (v20.2's lever)
    "w53b": dict(_R, model="/data20/chandan.singh/runs/lp03_ft/v6_13l_w53b/merged",  # the model before the last finetune (v7s)
                 coder=dict(_R["coder"], int_model="/data20/chandan.singh/models/ilogs-int-v3-v6_13l_w53b/model.safetensors")),
}
_ABL21["basemodel-noengine"] = dict(_ABL21["basemodel"], coder=dict(_ABL21["basemodel"]["coder"], **_NOENG_C),
                                    archive=dict(_ABL21["basemodel"]["archive"], fields=(), m_far=10**9, m_near=10**9, nmix=None))
# bisecting the failed "nospec" arm (2026-12-14, ilogs-reports): its unzip fails (gpu-range streams), while "noengine" (spec 0 with the
# whole engine off) decodes; each arm below is "nospec" with one more engine part off, to find the part that breaks without drafts
_NS = _ABL21["nospec"]
_ABL21.update({
    "nospec-nocopies": dict(_NS, coder=dict(_NS["coder"], dedup=0, dedup_near=0)),
    "nospec-nohoist": dict(_NS, coder=dict(_NS["coder"], hoist=0, dedup_cols=False)),
    "nospec-nopipe": dict(_NS, coder=dict(_NS["coder"], zip_stream=False, zip_up32=False)),
    "nospec-nofields": dict(_NS, archive=dict(_NS["archive"], fields=())),
    "nospec-noframe2": dict(_NS, coder=dict(_NS["coder"], frame2=False)),
    # the clean speculation arm: the release's mixture kept (the bisect showed copies, not the mixture, break unzip without drafts),
    # copies off; Table A1's speculation row is this arm over "nocopies" (same archive bytes, drafts only differ)
    "nospec-nocopies-mix": dict(_R, coder=dict(_R["coder"], spec=0, cpu_draft=0, spec_adapt=False, dedup=0, dedup_near=0)),
    # ...which also fails (job 2689143): without drafts, unzip breaks with copies on and, separately, with the mixture on. So the
    # speculation row is "nospec-nocopies" (no drafts, no copies, no mixture) over this arm (no copies, no mixture, drafts on):
    # the two write the same archive and differ only in the drafts
    "nocopies-nmix": dict(_R, coder=dict(_R["coder"], dedup=0, dedup_near=0), archive=dict(_R["archive"], nmix=None)),
})
for _k, _v in _ABL21.items():
    VERSIONS[f"ilogs-gpu-v21.1-abl-{_k}"] = _v


# -------------------------------------------------------------------------------- registration with the ilogs package
# The released coders ship in ilogs/versions.py with directory names only; here they keep their local weight paths (so research
# runs read /data20 instead of downloading). Every other entry is research-only: the API runs it with ILOGS_RESEARCH=1.
def _register():
    from ilogs_research import versions as _shipped

    def _no_paths(v):
        return {k: (x if k != "coder" else {a: b for a, b in x.items() if a != "int_model"}) for k, x in v.items() if k != "model"}
    for name, v in _shipped.VERSIONS.items():
        if repr(_no_paths(VERSIONS[name])) != repr(_no_paths(v)):
            raise RuntimeError(f"{name}: ilogs/versions.py and ilogs_research/versions.py disagree (apart from paths)")
    _shipped.VERSIONS.update(VERSIONS)
    return _shipped.VERSIONS


VERSIONS = _register()
