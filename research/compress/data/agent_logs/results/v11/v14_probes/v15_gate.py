"""v15 gate (v14.1 + splice B + K4 global keys in QAT): % bits per byte incl. copies, [8K, 32K], vs v14.1 under its own spec; K4 off first.
python v15_gate.py [name=v15] [out.json]   (reads zz15h_<name>[_off], zz15s3_<name>[_off], v15_loghub_<name>[_off].json, v15_128k_<name>[_off].json)"""
import json, os, subprocess, sys
D = 'data/agent_logs/results/v11/v14_probes/'; H = 'data/agent_logs/results/heldout/'
L = lambda n: next((json.load(open(d + n + '.json')) for d in (D, H) if os.path.exists(d + n + '.json')), None)
short = lambda s: s.replace('heldout_', '').replace('zbench_', 'z')
def pct(x, y):
    o = {}
    for g in ('sets', 'secondary'):
        for s in y.get(g, {}):
            if s not in x.get(g, {}): continue
            a, b = x[g][s], y[g][s]
            o[short(s)] = [round(100 * (a['bpb_copies'] / b['bpb_copies'] - 1), 2), round(100 * (a['by_position']['bpb_copies'] / b['by_position']['bpb_copies'] - 1), 2)]
    return o
def bpb(x):
    return {short(s): [round(v['bpb_copies'], 5), round(v['by_position']['bpb_copies'], 5), round(8 / v['bpb_copies'], 3), round(8 / v['by_position']['bpb_copies'], 3)]
            for g in ('sets', 'secondary') for s, v in x.get(g, {}).items()}
name = sys.argv[1] if len(sys.argv) > 1 else 'v15'
ref = L('zz141h_v141')
on, off = L('zz15h_' + name), L('zz15h_' + name + '_off')
res = {}
if off:  # K4 off = the checkpoint under v14.1's spec (int8 keys): what the H100 engine runs (ilogs-main, 2026-12-09)
    res.update(k4off_vs_v141=pct(off, ref), k4off_vs_v14=pct(off, L('zz14h_v14')), k4off_vs_v12_int=pct(off, L('zz14h_v12')), k4off_vs_v11_float=pct(off, L('zz14_v11')))
if on:
    res.update(k4on_vs_v141=pct(on, ref))
if on and off:
    res.update(k4on_vs_k4off=pct(on, off))
res.update(untrained_k4on_vs_v141=pct(L('zz15h_v141k4'), ref),
           bpb_8k_32k_ratio_8k_32k=dict(v141=bpb(ref), **({name + '_k4off': bpb(off)} if off else {}), **({name + '_k4on': bpb(on)} if on else {})))
for tag, sfx in (('k4off', '_off'), ('k4on', '')):
    if L('zz15s3_' + name + sfx):
        res[tag + '_syslog_subsets_template_overlap_with_new_training_sources_vs_v141'] = {k: v for k, v in pct(L('zz15s3_' + name + sfx), L('zz141s3_v141')).items() if k.startswith('syslog_')}
    f = D + 'v15_loghub_' + name + sfx + '.json'
    if os.path.exists(f):
        a, b = json.load(open('data/agent_logs/results/v11/v141_loghub.json'))['sets']['v141'], json.load(open(f))['sets'][name + sfx]
        res[tag + '_loghub_bpb_v141_' + name + '_pct'] = {k: [a[k]['bpb_copies'], b[k]['bpb_copies'], round(100 * (b[k]['bpb_copies'] / a[k]['bpb_copies'] - 1), 2)] for k in a}
fs = [D + f'v15_128k_{n}.json' for n in (name + '_off', name, 'v141k4')]
fs = [f for f in fs if os.path.exists(f)]
if fs:
    t = subprocess.run([sys.executable, D + 'v15_128k_table.py', D + 'v15_128k_v141.json'] + fs, capture_output=True, text=True).stdout
    res['longseg_128k_bits_pct_vs_v141'] = {r['name']: r for r in map(json.loads, t.splitlines())}
O = 'data/benchmarks/results/v15_splice/'
if os.path.exists(O + f'damage_{name}_B.json'):  # GB stream (splice_damage.py): bpb of the residual stream after the GB dedup, [8K, 32K]; model under v14.1's spec
    dm = lambda t: {n.replace('heldout_', ''): [r['bpb_gb_llm'] for r in v.values()] for n, v in json.load(open(O + f'damage_{t}.json'))['sets'].items()}
    hole = lambda t: {n.replace('heldout_', ''): [r['extra_bits_per_hole'] for r in v.values()] for n, v in json.load(open(O + f'damage_{t}.json'))['sets'].items()}
    rows = {'v141_marker': 'v141_B', 'B_probe_marker': 'spliceB_B', name + '_marker': name + '_B', 'v141_no_marker': 'v141_A', name + '_no_marker': name + '_A'}
    rows = {k: t for k, t in rows.items() if os.path.exists(O + f'damage_{t}.json')}
    res['gb_stream_bpb'] = {k: dm(t) for k, t in rows.items()}
    res['gb_stream_extra_bits_per_hole'] = {k: hole(t) for k, t in rows.items()}
    x = res['gb_stream_bpb'][name + '_marker']
    res['gb_stream_pct_' + name + '_marker'] = {'vs_' + k: {n: [round(100 * (a / b - 1), 2) for a, b in zip(x[n], y[n])] for n in x} for k, y in res['gb_stream_bpb'].items() if k in ('v141_marker', 'B_probe_marker')}
for k, v in res.items():
    print(k); [print('   ', s, a) for s, a in v.items()]
lead = res.get('k4off_vs_v141') or res['k4on_vs_v141']
g1 = max(max(v) for v in lead.values())
k4 = {s: res['k4on_vs_v141'][s][1] for s in ('agent', 'syslog')} if on else None
print('worst vs v14.1 (' + ('K4 off' if off else 'K4 on') + '):', g1, '| warning line +0.3:', 'ok' if g1 <= 0.3 else 'ABOVE', '| K4 on, 32K agent / syslog vs v14.1:', k4)
if len(sys.argv) > 2:
    json.dump(dict(note=f'{name}: heldout_eval, all rows, bits per minified byte incl. copies, [8K, 32K]; reference = v14.1 under its own spec. k4off = the checkpoint under '
                        'v14.1\'s spec (int8 keys; the H100 engine decodes with K4 off: K4 measured +6.5..7.8% unzip time there, ilogs-main 2026-12-09), k4on = spec + g=k4; '
                        'untrained_k4on = v14.1 weights under g=k4; 128K = v15_128k.py (first 131,072 residual tokens of the long-segment documents). '
                        'Warning line: any set > +0.3 vs v14.1. K4 rule (ilogs-main): 32K cost on agent and syslog <= about half the measured 32K unzip saving',
                   table=res, worst_vs_v141=g1, within_warning_line=g1 <= 0.3, k4on_32k_agent_syslog=k4), open(sys.argv[2], 'w'), indent=1)
