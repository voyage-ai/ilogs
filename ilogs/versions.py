"""The released ilogs coders: the engine and archive options of each, and the names of its weight files.

model and int_model name directories, not paths: the API finds the files in a bundle under $ILOGS_HOME or downloads them from
the Hugging Face Hub (api.HUB), and the directory names are part of the archive fingerprint. The research coders, with local
paths, are in research/compress/ilogs_research/versions.py, which adds them to VERSIONS when imported.
"""
VERSIONS = {'ilogs-gpu-v21.1': {'kind': 'engine',
                     'model': 'merged',
                     'coder': {'segment': 16384,
                               'spec': 7,
                               'gate_k': 0.25,
                               'cpu_draft': 8,
                               'spec_adapt': True,
                               'n3': 0.0,
                               'int_model': 'ilogs-lm/model.safetensors',
                               'zip_rows': 16384,
                               'portable': True,
                               'kv_gb': 42.0,
                               'dedup': 48,
                               'dedup_near': 192,
                               'hoist': 64,
                               'dedup_cols': True,
                               'frame2': True,
                               'zip_stream': True,
                               'zip_up32': True},
                     'archive': {'pairs': {'dict': 'model', 'n': 4096, 'seg': 'events', 'rule': 'file'},
                                 'm_far': 48,
                                 'm_near': 128,
                                 'fields': ('auto', 'lnum2', 'ncol', 'dec10', 'b64'),
                                 'vmask': True,
                                 'marker': 151669,
                                 'vmask_min_tokens': 1750000,
                                 'vmask_max_frac': 0.75,
                                 'vpack': True,
                                 'copy_dp_on': False,
                                 'fmt': 1,
                                 'compact_max_bytes': 33554432,
                                 'size_tiers': [(1048576, {'segment': 2048, 'vfull_max_tokens': 1099511627776}),
                                                (4194304, {'segment': 8192, 'vfull_max_tokens': 1099511627776})],
                                 'nmix': 1,
                                 'nmix_probe': 2,
                                 'nmix_skip_seg': 1024,
                                 'xz_pick': True},
                     'minify': True,
                     'bench_tag': 'merged@eng',
                     'bench_segment': 16384},
 'ilogs-gpu-v21-long-window': {'kind': 'engine',
                               'model': 'merged',
                               'coder': {'segment': 16384,
                                         'spec': 7,
                                         'gate_k': 0.25,
                                         'cpu_draft': 8,
                                         'spec_adapt': True,
                                         'n3': 0.0,
                                         'int_model': 'ilogs-lm-long/model.safetensors',
                                         'zip_rows': 16384,
                                         'portable': True,
                                         'kv_gb': 48.0,
                                         'dedup': 48,
                                         'dedup_near': 192,
                                         'hoist': 64,
                                         'dedup_cols': True,
                                         'frame2': True,
                                         'zip_stream': True,
                                         'zip_up32': True},
                               'archive': {'m_far': 64,
                                           'm_near': 192,
                                           'fields': ('auto', 'lnum2', 'ncol', 'dec10', 'b64'),
                                           'vmask': True,
                                           'marker': 151669,
                                           'vmask_min_tokens': 1750000,
                                           'vmask_max_frac': 0.75,
                                           'vpack': True,
                                           'copy_dp_on': False,
                                           'nmix': 1,
                                           'nmix_probe': True,
                                           'fmt': 1,
                                           'compact_max_bytes': 33554432,
                                           'size_tiers': [(1048576,
                                                           {'segment': 2048, 'vfull_max_tokens': 1099511627776}),
                                                          (4194304,
                                                           {'segment': 8192, 'vfull_max_tokens': 1099511627776})],
                                           'nmix_skip_seg': 1024,
                                           'xz_pick': True},
                               'minify': True,
                               'bench_tag': 'merged@eng',
                               'bench_segment': 32768}}


def fast_options(archive):
    """The archive options of compress(fast=True): zip-side choices only, which every decoder of these coders reads from the
    archive. They cut the model's work a token and the number of decode steps, which is what a CPU pays for (H100s hardly:
    there the full vocabulary and long segments are nearly free, so the defaults buy ratio with them):
      - head columns: a superset of the ids that occur that is cheap to list (gb.vocab_superset), not the full vocabulary the
        defaults use up to 4 MiB (the head is 44% of a token's work);
      - segments by input size, up to 4 MiB: more streams decode at once, in half the steps; above, the default;
      - copies from 24 / 48 tokens (defaults 48 / 128): fewer tokens go through the model.
    Xeon 8468V, 16 cores, code / agent logs / Wikipedia / multilingual, 64 KB to 4 MB: zip 0-42% faster, unzip 17-48%
    faster, ratio 2-6% lower from 1 MB on, 2-13% lower below."""
    o = dict(archive, m_far=24, m_near=48, vtime=0.3, vfull_max_tokens=0, vmask_min_tokens=0)
    o["size_tiers"] = [(512 << 10, {"segment": 1024}), (1 << 20, {"segment": 2048}), (4 << 20, {"segment": 4096})]
    return o
