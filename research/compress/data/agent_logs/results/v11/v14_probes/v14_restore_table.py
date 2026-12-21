import json, os, sys
H = 'data/agent_logs/results/heldout/'; D = 'data/agent_logs/results/v11/v14_probes/'
L = lambda n: next((json.load(open(d + n + '.json')) for d in (D, H) if os.path.exists(d + n + '.json')), None)
def pct(x, y):
    o = {}
    for g in ('sets', 'secondary'):
        for s in y.get(g, {}):
            a, b = x[g][s], y[g][s]
            o[s.replace('heldout_', '').replace('zbench_', 'z')] = [round(100 * (a['bpb_copies'] / b['bpb_copies'] - 1), 2), round(100 * (a['by_position']['bpb_copies'] / b['by_position']['bpb_copies'] - 1), 2)]
    return o
res = {}
for n in ('unhealed', 'healed500'):
    x = L('zz14r_' + n)
    if not x: continue
    res[n] = dict(vs_v12_int=pct(x, L('zz14h_v12')), vs_v14=pct(x, L('zz14h_v14')))
    for k, v in res[n].items(): print(f'{n:10s} {k:10s}', ' '.join(f'{s}={a:+.2f}/{b:+.2f}' for s, (a, b) in v.items()))
if len(sys.argv) > 1:
    json.dump(dict(note='v14 body (v14_heal/merged) with the full Qwen3 vocabulary restored from v12 (rows on the int8 m63 grid); heldout_eval --qat k=c8,q=r8,v=s8,x=int8,w=int8,h=int8,e=m63,a=s8, '
                        'all rows, bits per byte incl. copies, [8K, 32K]; healed500 = 500 steps on the qwen3 roots (mix v2, seed 1 order, KD 0.5, lr 3e-5)', table=res), open(sys.argv[1], 'w'), indent=1)
