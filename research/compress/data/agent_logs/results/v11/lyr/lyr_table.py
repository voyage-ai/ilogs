"""Fewer-layer arms vs v14.1 (all 4 global layers kept, windowed layers dropped).
- held-out: % bits per minified byte incl. copies at [8K, 32K] on the gate's sets (heldout_eval --qat <v14.1 spec>, heldout_sets_ml.json,
  data/agent_logs/results/heldout/zzlyr_<arm>[_s2000|_s4000].json; v14.1 = v14_probes/zz141h_v141.json)
- Loghub: mean over report 01's Loghub files of % bits per byte vs v14.1 (lyr_loghub*.json, loghub_eval.py)
- engine: MEASURED ratio / zip / unzip on the int engine (ilogs-main's layers_time.sh, 16 MB AgentTrove, full slots), % vs the v14.1 row of
  the same job and segment (data/benchmarks/results/layers/time.jsonl), averaged over repeats; projection (lyr_speed.json) kept as a column
- criterion (ilogs-main): a cut is worth it if the ratio loss is within half the unzip time saved, i.e. -d_ratio <= -d_unzip / 2
python data/agent_logs/results/v11/lyr/lyr_table.py  -> lyr_table.json"""
import json, os
from collections import defaultdict
from pathlib import Path
here = Path(__file__).parent; R = here.parents[1]
L = lambda f: json.load(open(f)) if os.path.exists(f) else None  # noqa: E731
ref = L(R / 'v11/v14_probes/zz141h_v141.json')
def pct(x, y):
    o = {}
    for g in ('sets', 'secondary'):
        for s in y.get(g, {}):
            if s in x.get(g, {}):
                a, b = x[g][s], y[g][s]
                o[s.replace('heldout_', '').replace('zbench_', 'z')] = [round(100 * (a['bpb_copies'] / b['bpb_copies'] - 1), 2),
                                                                         round(100 * (a['by_position']['bpb_copies'] / b['by_position']['bpb_copies'] - 1), 2)]
    return o
# engine timings: % vs v14.1 in the same job and segment
rows = [json.loads(l) for l in open(R.parents[1] / 'benchmarks/results/layers/time.jsonl') if l.strip()]
base = {(r['job'], r['segment']): r for r in rows if r['model'] == 'v14.1' and r.get('roundtrip')}
eng = defaultdict(lambda: defaultdict(list))
for r in rows:
    b = base.get((r['job'], r['segment']))
    if r['model'][:1] == 'l' and r['model'][1:3].isdigit() and b and r.get('roundtrip'):
        for k in ('ratio', 'zip_s', 'unzip_s'):
            eng[(r['model'], r['segment'])][k].append(100 * (r[k] / b[k] - 1))
engine = {f'{m}@{S}': {k: round(sum(v) / len(v), 2) for k, v in d.items()} | {'n': len(d['ratio'])} for (m, S), d in sorted(eng.items())}
for k, e in engine.items():
    e['passes'] = -e['ratio'] <= -e['unzip_s'] / 2
lh = {k: v for f in sorted(here.glob('lyr_loghub*.json')) for k, v in L(f)['sets'].items()}; sp = L(here / 'lyr_speed.json')
held = {}
l14s = L(R / 'heldout/zzlyr_l14s.json')
for f in sorted((R / 'heldout').glob('zzlyr_*.json')):
    n = f.stem[6:]; x = L(f)
    row = dict(layers=x.get('layers'), model=x['model'], vs_v141=pct(x, ref))
    if n.startswith('l14a') and l14s:
        row['vs_l14s'] = pct(x, l14s)
    if lh and n in lh and 'v141' in lh:
        row['loghub_mean_pct'] = round(100 * (sum(lh[n][k]['bpb_copies'] / lh['v141'][k]['bpb_copies'] for k in lh['v141']) / len(lh['v141']) - 1), 2)
    if sp:
        row['projected_speedup'] = {k: sp['steps'][k][str(x['layers'])]['speedup_vs_20'] for k in ('8192/int8_gb70k', '32768/int8_gb70k')}
    held[n] = row
    print(f'{n:10s} L={row["layers"]}', ' '.join(f'{s}={a[0]:+.2f}/{a[1]:+.2f}' for s, a in row['vs_v141'].items()), f'loghub={row.get("loghub_mean_pct")}')
    if 'vs_l14s' in row:
        print(f'{"  vs l14s":10s}', ' '.join(f'{s}={a[0]:+.2f}/{a[1]:+.2f}' for s, a in row['vs_l14s'].items()))
for k, e in engine.items():
    print(f'engine {k:16s} ratio {e["ratio"]:+.2f}% zip {e["zip_s"]:+.2f}% unzip {e["unzip_s"]:+.2f}% (n={e["n"]}) passes={e["passes"]}')
# splice damage with marker B (data/benchmarks/splice_damage.py): extra bits per GB-dedup hole and bits per byte of the GB residual stream
damage = {}
for n in ('v141', 'v15b', 'lyr_l14s', 'lyr_l14a', 'lyr_l16a'):
    d = L(R.parents[1] / f'benchmarks/results/v15_splice/damage_{n}_B.json')
    if d:
        damage[n] = {f'{st[8:]}@{S}': dict(extra_bits_per_hole=x['extra_bits_per_hole'], bpb_gb=x['bpb_gb_llm'], bpb_orig=x['bpb_orig'])
                     for st, v in d['sets'].items() for S, x in v.items()}
for n, v in damage.items():
    print(f'damage B {n:9s}', ' '.join(f'{k} hole={x["extra_bits_per_hole"]:.2f} gb={x["bpb_gb"]:.4f}' for k, x in v.items()))
(here / 'lyr_table.json').write_text(json.dumps(dict(heldout=held, engine=engine, splice_damage_B=damage), indent=1))
