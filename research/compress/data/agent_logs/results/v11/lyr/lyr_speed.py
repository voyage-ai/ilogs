"""Projected decode step cost vs layer count (all 4 global layers kept, windowed layers dropped), from the v11 step breakdown in
data/benchmarks/results/v13_reflect/step_probe.json (FP8 engine, 20 layers = 4 global + 16 windowed W=1,024).
Per layer: GEMM body = gemm_body_ms / 20, other = other_ms / 20, windowed attention = attention_ms@1024 / 20 (every layer sees <= 1,024
keys there); global attention per layer = (attention_ms@S - 16 windowed) / 4. Head + CDF: full v2 head (0.885 ms), int8 head (/3.5)
and the per-GB small-vocabulary head (int8, scaled by V / 151,936: 7K syslog, 70K agent traces). Writes lyr_speed.json.
python data/agent_logs/results/v11/lyr/lyr_speed.py"""
import json
from pathlib import Path
here = Path(__file__).parent
P = json.load(open(here.parents[3] / 'benchmarks/results/v13_reflect/step_probe.json'))
v = {int(k.split('@')[1]): x for k, x in P.items() if k.startswith('v11@')}
win = v[1024]['attention_ms'] / 20
gemm = sum(x['gemm_body_ms'] for x in v.values()) / len(v) / 20
oth = sum(x['other_ms'] for x in v.values()) / len(v) / 20
heads = {'full_v2': 0.885, 'int8': 0.885 / 3.5, 'int8_gb7k': 0.885 / 3.5 * 7000 / 151936, 'int8_gb70k': 0.885 / 3.5 * 70000 / 151936}
res = dict(per_layer_ms=dict(windowed_attention=round(win, 4), gemm_body=round(gemm, 4), other=round(oth, 4)), steps={})
for S in (8192, 32768):
    glob = (v[S]['attention_ms'] - 16 * win) / 4
    res['per_layer_ms'][f'global_attention@{S}'] = round(glob, 4)
    for h, hm in heads.items():
        step = lambda L: hm + 4 * glob + L * (gemm + oth) + (L - 4) * win  # noqa: E731
        res['steps'][f'{S}/{h}'] = {L: dict(ms=round(step(L), 3), speedup_vs_20=round(step(20) / step(L), 3)) for L in (20, 18, 16, 14, 12)}
(here / 'lyr_speed.json').write_text(json.dumps(res, indent=1))
print(json.dumps(res['per_layer_ms']))
for k, x in res['steps'].items():
    print(f'{k:18s}', ' '.join(f'{L}L {y["ms"]:.2f}ms x{y["speedup_vs_20"]:.3f}' for L, y in x.items()))
