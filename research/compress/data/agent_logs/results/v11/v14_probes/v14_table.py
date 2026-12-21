"""v14 step A table: % bits vs the reference on the same rows. python v14_table.py [out.json]"""
import glob, json, os, sys
H = 'data/agent_logs/results/heldout/'
D = 'data/agent_logs/results/v11/v14_probes/'
def load(n):
    f = next((d + n + '.json' for d in (D, H) if os.path.exists(d + n + '.json')), None)
    return json.load(open(f)) if f else None
def pct(x, y, key):
    out = {}
    for grp in ('sets', 'secondary'):
        for s in y.get(grp, {}):
            if s not in x.get(grp, {}): continue
            a, b = x[grp][s], y[grp][s]
            out[s] = [round(100 * (a[key] / b[key] - 1), 2), round(100 * (a['by_position'][key] / b['by_position'][key] - 1), 2) if 'by_position' in a and 'by_position' in b else None]
    return out
names = sorted({os.path.basename(f)[:-5] for d in (D, H) for f in glob.glob(d + 'zz14*.json')})
res = {}
for n in names:
    if n in ('zz14_full', 'zz14m_full', 'zz14_v11'): continue
    ref = 'zz14_v11' if n.startswith('zz14_v11p1') else 'zz14m_full' if n.startswith('zz14m_') else 'zz14_full'
    x, y = load(n), load(ref)
    if x is None or y is None: continue
    res[n] = dict(ref=ref, metric='bits per byte incl. copies' if n.startswith('zz14_v11p1') else 'bits per token', pct_8k_32k=pct(x, y, 'bpb_copies' if n.startswith('zz14_v11p1') else 'bits_per_token'))
    print(n, 'vs', ref, ' '.join(f"{s.replace('heldout_', '').replace('zbench_', 'z')}={v[0]:+.2f}/{v[1]:+.2f}" if v[1] is not None else f"{s.replace('heldout_', '')}={v[0]:+.2f}" for s, v in res[n]['pct_8k_32k'].items()))
if len(sys.argv) > 1:
    json.dump(dict(note='intfmt, every 5th packed row, v12 (v12_intqat/merged); % against the reference on the same rows, [8K main view, 32K by-position view]; '
                        'zz14_v11p1: v11 float (fa4, all rows) with the pruned vocabulary p1, no heal, vs v11 float', variants=res), open(sys.argv[1], 'w'), indent=1)
