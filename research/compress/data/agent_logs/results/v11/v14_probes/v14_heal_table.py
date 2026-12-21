"""v14 probe heals: % bits per byte (incl. copies) vs v12 int QAT sim and vs the base arm, [8K, 32K]. python v14_heal_table.py [out.json]"""
import glob, json, os, sys
H = 'data/agent_logs/results/heldout/'; D = 'data/agent_logs/results/v11/v14_probes/'
L = lambda n: next((json.load(open(d + n + '.json')) for d in (D, H) if os.path.exists(d + n + '.json')), None)
def pct(x, y):
    o = {}
    for g in ('sets', 'secondary'):
        for s in y.get(g, {}):
            a, b = x[g][s], y[g][s]
            o[s.replace('heldout_', '').replace('zbench_', 'z')] = [round(100 * (a['bpb_copies'] / b['bpb_copies'] - 1), 2), round(100 * (a['by_position']['bpb_copies'] / b['by_position']['bpb_copies'] - 1), 2)]
    return o
names = sorted({os.path.basename(f)[6:-5] for d in (D, H) for f in glob.glob(d + 'zz14h_*.json')} - {'v12'})
v12, base, res = L('zz14h_v12'), L('zz14h_base'), {}
for n in names:
    x = L('zz14h_' + n)
    res[n] = dict(vs_v12=pct(x, v12), **(dict(vs_base=pct(x, base)) if base and n not in ('base', 'p1v12') else {}))
    for k, v in res[n].items():
        print(f'{n:6s} {k:8s}', ' '.join(f'{s}={a:+.2f}/{b:+.2f}' for s, (a, b) in v.items()))
if len(sys.argv) > 1:
    json.dump(dict(note='heldout_eval --qat <arm spec> (fa4, all rows), bits per minified byte incl. copies; v12 = v12_intqat/merged under k=c8,v=s8,x=int8,w=int8 with the full vocabulary; '
                        'p1v12 = the start checkpoint (v12 with the pruned vocabulary, no heal); arms: 500 steps, seed 2, mix v2 on the p1 roots', arms=res), open(sys.argv[1], 'w'), indent=1)
