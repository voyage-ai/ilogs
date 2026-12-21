import json
D='data/agent_logs/results/v11/v14_probes/p128k_'
R={n: json.load(open(D+n+'.json')) for n in ('floatP','p12','p7r','p7d','p7b')}
def tot(r, b=None): return sum(d['bits'] if b is None else d['buckets'][b] for d in r['docs'])
print('docs', len(R['p12']['docs']))
for n in ('p12','p7r','p7d','p7b'):
    ref = 'floatP' if n == 'p12' else 'p12'
    k = min(len(R[n]['docs']), len(R[ref]['docs']))
    a, b = dict(docs=R[n]['docs'][:k]), dict(docs=R[ref]['docs'][:k])
    print(n, 'vs', ref, 'all %+.3f%%' % (100*(tot(a)/tot(b)-1)), ' '.join('%s %+.3f%%' % (bk, 100*(tot(a,bk)/tot(b,bk)-1)) for bk in R[n]['docs'][0]['buckets']),
          'per doc', ['%+.2f' % (100*(x['bits']/y['bits']-1)) for x, y in zip(a['docs'], b['docs'])])
