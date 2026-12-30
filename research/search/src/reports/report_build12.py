"""Present only same-job timing ratios. Full-corpus controls are deliberately repeated."""
from math import exp,log
def measured(jobs,table):
    labels={'mix2':'Larger sort buffer','mix3':'Bounded sort','earlyall':'Earlier routing','paced':'Half the route workers',
            'graph14':'One step, learned cut','graphpaced':'Cut + half workers','chain03':'Packed row headers','chain15':'Two steps',
            'chain15a':'Two steps + early routing','chain15p':'Two steps + half workers','base':'merge44'}
    def metric(x,b,k=1):
        val=f'{x:,.{k}f}'
        if b is None or not b:return val
        d=x/b-1
        if abs(d)<.005:return val+' (≈)'
        return val+f' <span class="dd {"pos" if d<0 else "neg"}">({d:+.0%})</span>'
    def summarize(jobs_to_print,num,caption):
        lines=[]
        for j,variants in jobs_to_print:
            if j not in jobs:continue
            d=jobs[j]
            t=d['variants']
            base=t['base']
            for name in ['base']+variants:
                v=t[name]
                path=f'{j} · {d["host"].split(".")[0].split("-")[-1]}'
                label=labels.get(name,name)
                def vals(x):
                    return [x['wall'],x['cpu']/1e3,x['size']/1e9,x['peak']/1e9]
                row=[path if name=='base' else '',label]
                row += [metric(a,b if name!='base' else None,k) for a,b,k in zip(vals(v),vals(base),[1,2,1,0])]
                def latency(disk):
                    ratios=[q[1]/base['query'][k][1] for k,q in v['query'].items() if k.startswith('disk_')==disk]
                    return exp(sum(map(log,ratios))/len(ratios))
                row+=[metric(latency(m),None if name=='base' else 1,3) for m in (False,True)]
                row+=[str(v['delta']) if v['equal'] and v['id_ok'] and v['requested_ok'] else '<b>check failed</b>']
                lines.append(row)
        if not lines:return ''
        cost=sum(jobs[j]['seconds'] for j,_ in jobs_to_print if j in jobs)/3600
        cap=f'<b>Table {num}.</b> {caption} Job and node number identify each pair of control runs. Median of two builds per variant, with the order reversed. Peak is the larger sampled working memory. CPU is in thousands of seconds. RAM and disk are geometric means of mean search times by query class divided by that job’s control. Disk files were warm. Errors count differences in returned values. Blue is lower, red higher, ≈ within 0.5%. {cost:.2f} shared CPU node-hours.'
        t=table(f'tab-{num}',cap,['job · node','build','s','kCPU s','index GB','peak GB','RAM','disk','errors'],lines)
        for row in lines:
            if row[0]:t=t.replace(f'<tr><td class=l>{row[0]}',f'<tr class=ref><td class=l>{row[0]}')
        return t
    full=[('2726695',['mix2']),('2726730',['earlyall']),('2726745',['chain15a'])]
    small=[('2726707',['mix3','paced','earlyall','graph14','graphpaced']),('2726722',['mix3','chain03','chain15','chain15p','chain15a'])]
    a=summarize(full,89,'49.74 GB of text from 39 million events. Full segment, 112 CPU threads. Times include parsing and checksums.')
    b=summarize(small,90,'Scheduling and row storage, 64 CPU threads. Job 2726707 uses 6.25 GB of JSONL and job 2726722 uses 7 GB. Only completed tests appear.')
    msg=''
    if '2726695' in jobs:
        v=jobs['2726695']['variants']
        x=v['mix2'];c=v['base']
        msg=f"""<p><b>The larger sorting buffer costs memory.</b> The combined index saved {(c["size"]-x["size"])/1e9:.1f} GB on the full segment. Median build time was {x["wall"]:.1f} s against {c["wall"]:.1f} s, within the spread of controls (313 to 334 s). Peak working memory rose from {c["peak"]/1e9:.0f} to {x["peak"]/1e9:.0f} GB. Compare within each job (<a href="#tab-89">Table 89</a>).</p>"""
    if '2726745' in jobs:
        segment=jobs['2726745']['variants']
        ref=segment['base']
        win=segment['chain15a']
        time_ratio=win['wall']/ref['wall']
        ratio=win['size']/ref['size']
        query=win['query']['alternatives_newest'][1]/ref['query']['alternatives_newest'][1]
        msg=f"""<p><b>Two backward steps save {(ref['size']-win['size'])/1e9:.1f} GB on a full segment.</b> In job 2726745 the index shrank by {1-ratio:.1%} and the build took {1-time_ratio:.1%} less time. The two controls took 335 and 309 seconds, the candidates 307 and 298 seconds. CPU work fell by {1-win['cpu']/ref['cpu']:.1%}. All {win['checks']:,} checks across the two candidate runs agreed with the first control, as did decoded text and segment identity.</p>
<p><b>Search latency remains the obstacle.</b> RAM searches took about 6% longer across classes. Finding the newest matches for alternatives took {query:.2f}× as long on average. The separate disk probes used warm files. Recheck latency with queries interleaved on one CPU before adopting this layout (<a href="#tab-89">Table 89</a>).</p>
<p>The biggest saving came from storing fewer event IDs in suffix order. The row file fell from {ref['files']['rows.bin']/1e9:.1f} to {win['files']['rows.bin']/1e9:.1f} GB and packed character counts from {ref['files']['wt.bin']/1e9:.1f} to {win['files']['wt.bin']/1e9:.1f} GB. The earlier large sorting buffer raised peak memory to 400 GB with little change in build time, so subsequent trials use the original budget.</p>"""
    return msg+a+f"""<details><summary>Routing and space for temporary files (<a href="#tab-90">Table 90</a>)</summary>
    <p>The routing table lets a search skip segments. It needs scores and text. Normally the builder waits until the row tables are ready to avoid competing for memory. Starting after the text index is ready gives routing more time to overlap with other work. The smaller sort buffer should make room for it. Each candidate keeps full score coverage. A learned cut uses the frequencies of adjacent bytes in the segment to choose which rows to reconstruct. For two steps, assign each byte one of three ordered groups. A block may omit its IDs only if every suffix goes from a higher group to a lower one in its first two bytes. Moving one byte back through omitted blocks strictly increases the first group, so two steps suffice. The groups come from the input alone. These variants also pack the line headers and check the stored IDs while building the frequency tables.</p>
    {b}<p>Sampling every 0.75 s counts anonymous resident memory of the build processes and allocated blocks of distinct temporary files they hold in shared memory. It excludes reclaimable file pages. Other jobs can change CPU availability within a run. Development queries do not establish equivalent latency on a cold disk or at larger scale.</p></details>"""

"""Build experiments in the isolated codex/build12 worktree."""
def section(jl,table):
    jobs=jl('plan/build12.json')
    if not jobs:return ''
    def fmt(x,b,k):
        y=f'{x:.{k}f}'
        if b is None:return y
        d=x/b-1
        if abs(d)<.005:return y+' (≈)'
        return y+f' <span class="dd {"pos" if d<0 else "neg"}">({d:+.0%})</span>'
    def rows(j):
        a=jobs[j]['variants']
        b=a['base']
        out=[]
        for key,x in a.items():
            label={'base':'merge44','q3s':'Sparse only'}.get(key) or f'Sparse + {int(key[3:])//1024}k'
            def values(s):
                return [s['wall'],s['cpu'],s['size']/1e9,s['query']['rank_filtered'][0],s['query']['rank_filtered'][1]]
            out.append([label]+[fmt(t,u if key!='base' else None,k) for t,u,k in zip(values(x),values(b),[1,0,2,0,0])])
        return out
    header=['variant','build (s)','CPU (s)','index (GB)','p50 (µs)','mean (µs)']
    def result(j,tid):
        r=jobs[j]
        caption=(f'<b>Table {tid}.</b> Building on {r["text"]/1e9:.2f} GB of text from {r["events"]/1e6:.1f} million events. '
            f'{r["threads"]} threads on {r["host"].split(".")[0]}, job {j} ({r["seconds"]/3600:.2f} node-hours). '
            'Median of two builds in opposite order. Index includes text. Search time is for 100 filtered rankings in RAM per build. '
            'Changes from merge44 in parentheses. Blue is lower, red higher, ≈ within 0.5%.')
        return table(f'tab-{tid}',caption,header,rows(j)).replace('<tr><td class=l>merge44','<tr class=ref><td class=l>merge44')
    b=jobs['2726596']['variants']
    x=b['base']['files']['q3.bin']/1e6
    y=b['q3s']['files']['q3s.bin']/1e6
    n=sum(v['checks'] for j in ['2726601','2726617'] for v in jobs[j]['variants'].values() if v is not jobs[j]['variants']['base'])
    def compare(j,tid):
        job=jobs[j]
        a=job['variants']
        b=a['base']
        listing=[]
        for key,x in a.items():
            def values(v):
                return [v['wall'],v['cpu']/1000,v['size']/1e9,v['open_s'],v['query']['rank_filtered'][1],v['query']['disk_rank_filtered'][1]]
            label={'base':'merge44','mix2':'Full scores','arch1':'Zstd 16 KiB','archfast':'Fast Zstd 16 KiB','arch4':'Zstd 4 KiB','arch64':'Zstd 64 KiB'}.get(key,key)
            if key.startswith('lz'):label='LZ4 '+key[2:]+' B'
            if key.startswith('fx'):label='fx '+key[2:]+' B'
            listing.append([label,str(x['reps'])]+[fmt(t,u if key!='base' else None,k) for t,u,k in zip(values(x),values(b),[1,2,2,2,0,0])])
        cap=(f'<b>Table {tid}.</b> {job["text"]/1e9:.2f} GB of text on {job["host"].split(".")[0]}, {job["threads"]} CPU threads. '
             f'Job {j}, {job["seconds"]/3600:.2f} node-hours. Medians over n builds. CPU in thousands of seconds. Index includes text. '
             'Open loads into memory. The last columns show mean filtered ranking time in RAM and with warm disk files (100 queries per build). '
             'Parentheses compare with merge44. Blue is lower, red higher, ≈ within 0.5%.')
        out=table(f'tab-{tid}',cap,['variant','n','s','kCPU s','GB','open (s)','RAM (µs)','disk (µs)'],listing)
        return out.replace('<tr><td class=l>merge44','<tr class=ref><td class=l>merge44')
    wide=jobs['2726669']['variants']
    ref=wide['base']
    mix=wide['mix2']
    large=''
    extra=compare('2726689',87)+compare('2726712',88)
    findings=f"""<p><b>Full ranking coverage.</b> On 12 GB, the combined build took {mix['wall']:.1f} s against {ref['wall']:.1f} s and used {mix['size']/1e9:.1f} GB against {ref['size']/1e9:.1f} GB (<a href="#tab-85">Table 85</a>). Both runs beat both controls, but the controls themselves differed by 5 s. The reduction in CPU time was {1-mix['cpu']/ref['cpu']:.0%}. All {mix['checks']:,} candidate checks matched, including counts, newest events and ranked results in both modes. The decoded text and segment identities also matched.</p>
<p>Shorter phrases change the cost of sorting suffixes. The index packs character counts according to how often each character occurs. It also omits some blocks of event IDs. If the first byte of every suffix in a block is a lowercase letter and the second is not, moving back one byte always lands on a retained block. The builder keeps exceptions at event boundaries and the IDs referenced by other blocks. A sparse directory replaces the full table of three-byte strings. All scores remain available.</p>
{compare('2726669',85)}
{large}
<details class="more fail"><summary>Unsuccessful for disk search: smaller text blocks (<a href="#tab-86">Table 86</a>)</summary>
<p>Compressing the text independently in blocks saves more space. The in-memory reader expands all text at open. The disk reader expands only the blocks it needs, but loses several shortcuts for long strings. Archived builds passed the file check, decoded to identical bytes and kept the same segment identities. All requested counts, scores and IDs agreed. Three optional counts on newest results differed in disk mode per archived build. These probes asked for IDs with counting off. Keep testing these separately.</p>
{compare('2726655',86)}
<p>Fast blocks alone still slow disk searches (<a href="#tab-87">Table 87</a>). Restoring anchor lookups and checking each requested range together (fx rows in <a href="#tab-88">Table 88</a>) removes all observed result differences, including optional counts. Filtered disk ranking remains over 50% slower with 1 KiB blocks, so the default stays raw.</p>
{extra}
</details>"""
    timings=measured(jobs,table)
    return f"""
<h3 id=sec-1-3>1.3 Which parts of a full index can shrink?</h3>
{timings}
{findings}
<p><b>How much does the directory save?</b> Most three-byte strings never occur. A bitmap tells us which strings have an interval in the suffix array. Counting the set bits before a string locates its interval. This took {y:.1f} MB instead of {x:.0f} MB on 1.09 GB of text. All 16,777,216 lookups matched, including empty intervals (job 2726596, {jobs['2726596']['seconds']/3600:.2f} node-hours). The saving is almost fixed per segment, so it matters less at 50 GB.</p>
<p>Cutting the number of events indexed in score order saved another 1–2 GB on the larger sample. With a filter, too few high scores survive and the query has to search deeper. Median latency rose by about a quarter. The small sample had hidden this cost (<a href="#tab-83">Table 83</a>, <a href="#tab-84">Table 84</a>).</p>
{result('2726617',83)}
<details class="more fail"><summary>Unsuccessful: choosing the score limit on a small sample (<a href="#tab-84">Table 84</a>)</summary>
{result('2726601',84)}
<p>Each limit is per classifier in multiples of 1,024 events. These builds also start routing earlier with half the threads. The sparse-only row leaves routing unchanged. All variants retain exact fallback. These timings cannot separate routing from truncation.</p></details>
<details><summary>Checks and next test</summary><p>Both samples draw contiguous JSONL slices across 17 sources. All {n:,} candidate checks matched their first control, covering counts, newest events and classifier rankings. This is a development screen. It does not measure cold disk performance or prove equivalence. A separate run (2726577) saw one difference between two unchanged builds. Five further controls agreed (2726588, {jobs['2726588']['seconds']/3600:.2f} node-hours). Check requested IDs separately from optional counts before attributing a difference to a change.</p>
<p>A result on small logs can exaggerate the savings from any table that has a fixed size.</p></details>"""
