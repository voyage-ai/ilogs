"""v14.1 gate: % bits per byte (incl. copies), [8K, 32K]. python v141_gate.py [name=v141] [out.json]"""
import json, os, sys
H = 'data/agent_logs/results/heldout/'; D = 'data/agent_logs/results/v11/v14_probes/'
L = lambda n: next((json.load(open(d + n + '.json')) for d in (D, H) if os.path.exists(d + n + '.json')), None)
def pct(x, y):
    o = {}
    for g in ('sets', 'secondary'):
        for s in y.get(g, {}):
            if s not in x.get(g, {}): continue
            a, b = x[g][s], y[g][s]
            o[s.replace('heldout_', '').replace('zbench_', 'z')] = [round(100 * (a['bpb_copies'] / b['bpb_copies'] - 1), 2), round(100 * (a['by_position']['bpb_copies'] / b['by_position']['bpb_copies'] - 1), 2)]
    return o
name = sys.argv[1] if len(sys.argv) > 1 else 'v141'
x = L('zz141h_' + name)
res = dict(vs_v14=pct(x, L('zz14h_v14')), vs_v12_int=pct(x, L('zz14h_v12')), vs_v11_float=pct(x, L('zz14_v11')))
if name == 'v141':
    if L('zz141s_v141'): res['intP_sim_vs_v12_int_sim'] = pct(L('zz141s_v141'), L('zz14_full')); res['intP_sim_vs_v11_float'] = pct(L('zz141s_v141'), L('zz14_v11ref'))
    if L('zz141s3_v141') and L('zz141s3_v14'): res['syslog_subsets_template_overlap_with_new_training_sources_vs_v14'] = {k: v for k, v in pct(L('zz141s3_v141'), L('zz141s3_v14')).items() if k.startswith('syslog_')}
    f = 'data/agent_logs/results/v11/v141_loghub.json'
    if os.path.exists(f):
        lh = json.load(open(f))['sets']
        res['loghub_bpb_v14_v141_pct'] = {k: [lh['v14'][k]['bpb_copies'], lh['v141'][k]['bpb_copies'], round(100 * (lh['v141'][k]['bpb_copies'] / lh['v14'][k]['bpb_copies'] - 1), 2)] for k in lh['v14']}
for k, v in res.items():
    print(f'{k:22s}', ' '.join(f'{s}={a}' if not isinstance(a, list) else f'{s}=' + '/'.join(f'{t:+.2f}' if abs(t) < 50 and i > (1 if "loghub" in k else -1) else f'{t}' for i, t in enumerate(a)) for s, a in v.items()))
g1 = max(max(v) for s, v in res['vs_v14'].items() if s != 'multiling_val'); g2 = max(res['vs_v12_int']['multiling_val'])
print('worst vs v14 (multilingual apart):', g1, '| multilingual vs v12:', g2, '| pass:', g1 <= 0.3 and g2 <= 1.0)
if len(sys.argv) > 2:
    json.dump(dict(note='v14.1 = v141_heal/merged (v14 body + full vocabulary, 5,000 steps on mix v3, seed 3). heldout_eval --qat <v14 spec>, all rows, bits per minified byte incl. copies, '
                        '[8K, 32K]; intP_sim: intfmt every 5th row with the integer P and CDF. Gate: every set but multilingual <= +0.3 vs v14; multilingual <= +1.0 vs v12 int',
                   table=res, worst_vs_v14=g1, multilingual_vs_v12=g2, passed=g1 <= 0.3 and g2 <= 1.0), open(sys.argv[2], 'w'), indent=1)
