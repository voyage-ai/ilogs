"""Summarize dictionary pilots. Costs are a model and do not establish a full engine saving."""
import json
from pathlib import Path
import re
import statistics
import argparse

def read(p):
    return json.loads(p.read_bytes())


def quantiles(series):
    assert all(len(row)==6 and min(row)>0 for row in series)
    v=sorted(statistics.median(row)*.001 for row in series)
    return [statistics.median(v), v[len(v)*99//100]]


def one(d, lines):
    a,b=read(d/'build.json'),read(d/'build1.json')
    normal,target=read(d/'base.json'),read(d/'target.json')
    direct=read(d/'independent.json')
    assert len(direct)>=10
    assert all(x>=y>=0 for _,x,y in direct)
    assert {7,8,9,63,64,65}<=set(n for n,x,y in direct)
    for stat in [a,b]:
        assert stat['size']==sum(stat['files'].values())
        assert stat['threads']==32
    assert len(normal)==len(target)==2 and len(normal[0])==len(normal[1])==2000
    assert len(target[0])==len(target[1])>0
    assert lines.rstrip().endswith('all matched')
    assert f"verified {a['events']} events both directions" in lines
    assert f"direct comparisons OK {len(direct)}" in lines
    split=re.search(r'split (\d+) retained (\d+) shared (\d+) distinct (\d+) nodes (\d+) bytes',lines)
    remaining,moved,keys,nodes,tree=map(int,split.groups())
    assert remaining==b['events'] and moved+remaining==a['events']
    side=sum(map(int,(d/'bytes').read_text().split()))
    assert side==tree+4*(a['events']+keys+1)
    extra=read(d/'cache.json')
    # Every other file charged at full v16 size. These eight structures are the
    # only ones modeled as replaced. Extra routing for mixed predicates is unknown.
    literal='rows.bin sets.bin text.bin doff.bin ht.bin ev.bin wt.bin mx.bin'.split()
    savings=sum(a['files'][f]-b['files'][f] for f in literal)-side-extra['bytes']
    return dict(text=a['text'],events=a['events'],shared=moved,keys=keys,side=side,
                cache=extra['bytes'],index=a['size'],model_saved=savings,
                direct=len(direct),targeted=len(target[0]),regular=list(map(quantiles,normal)),
                targeted_us=list(map(quantiles,target)))


def summarize(root, partial=False):
    output={}
    for d in root.glob('*/target.json'):
        p=d.parent
        n=read(p/'build.json')['events']
        paths=[f for f in root.glob('test_2730793_*.log') if f'verified {n} events both directions' in f.read_text()]
        assert len(paths)==1
        k=int(paths[0].stem.split('_')[-1])
        assert k not in output
        output[k]=one(p,paths[0].read_text())
    if not partial:
        assert sorted(output)==[0,2,3,5,6]
    return output


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('--partial',action='store_true')
    args=parser.parse_args()
    print(json.dumps(summarize(args.root,args.partial),indent=2,sort_keys=True))
