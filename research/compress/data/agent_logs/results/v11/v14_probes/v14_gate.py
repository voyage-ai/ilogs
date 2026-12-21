"""v14 gate: % bits per byte (incl. copies) of the healed v14 against v12 (int) and v11 (float), [8K, 32K]. python v14_gate.py [out.json]"""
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
cmp = dict(qat_vs_v12_int_qat=('zz14h_v14', 'zz14h_v12'), qat_vs_v11_float=('zz14h_v14', 'zz14_v11'),
           intP_sim_vs_v12_int_sim=('zz14s_v14', 'zz14_full'), intP_sim_vs_v11_float=('zz14s_v14', 'zz14_v11ref'))
res = {k: pct(L(a), L(b)) for k, (a, b) in cmp.items() if L(a) and L(b)}
for k, v in res.items():
    print(f'{k:24s}', ' '.join(f'{s}={a:+.2f}/{b:+.2f}' for s, (a, b) in v.items()))
worst = {k: max(max(x) for s, x in v.items() if s != 'multiling_val') for k, v in res.items()}
print('worst (multilingual apart):', worst, 'pass:', all(w <= 0.5 for w in worst.values()))
if len(sys.argv) > 1:
    json.dump(dict(note='v14 = v14_heal/merged (10,000 steps, k=c8,q=r8,v=s8,x=int8,w=int8,h=int8,e=m63,a=s8, pruned vocabulary p1). qat_*: heldout_eval --qat <spec>, fa4, all rows '
                        '(v12 under k=c8,v=s8,x=int8,w=int8; v11 unquantized). intP_sim_*: intfmt every 5th packed row with the integer P and the integer CDF '
                        '(v14: kc8+qr8+v8+ppoly+x8+a8s+d8+hx8+cdf, calibrated on the p1 roots; v12: kc8+qc16+v8+ppoly+x8+a8+d8; v11: dense float). '
                        'Bits per minified byte incl. copies, [8K main view, 32K by-position view]; gate: every set but multiling_val <= +0.5',
                   table=res, worst=worst, passed=all(w <= 0.5 for w in worst.values()), compare=cmp), open(sys.argv[1], 'w'), indent=1)
