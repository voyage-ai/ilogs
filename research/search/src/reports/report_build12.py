"""Present only same-job timing ratios. Full-corpus controls are deliberately repeated."""
from report_trials16 import trials16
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
<p><b>Search latency remains the obstacle.</b> RAM searches took about 6% longer across classes. Finding the newest matches for alternatives took {query:.2f}× as long on average. The separate disk probes used warm files. The alternating measurements above revisit this layout (<a href="#tab-89">Table 89</a>).</p>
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
<h3 id=sec-1-3>1.3 How much can a full index shrink without slowing search?</h3>
{trials16(jl("plan/v16_trials.json"),table)}
<details><summary>Earlier experiments against the pre-release builder</summary>
{latest(jl("plan/build12_next.json"),table)}
</details>
<details><summary>Earlier trials with row recovery, routing, archived text and score lists</summary>
{timings}
{findings}
<p><b>How much does the directory save?</b> Most three-byte strings never occur. A bitmap tells us which strings have an interval in the suffix array. Counting the set bits before a string locates its interval. This took {y:.1f} MB instead of {x:.0f} MB on 1.09 GB of text. All 16,777,216 lookups matched, including empty intervals (job 2726596, {jobs['2726596']['seconds']/3600:.2f} node-hours). The saving is almost fixed per segment, so it matters less at 50 GB.</p>
<p>Cutting the number of events indexed in score order saved another 1–2 GB on the larger sample. With a filter, too few high scores survive and the query has to search deeper. Median latency rose by about a quarter. The small sample had hidden this cost (<a href="#tab-83">Table 83</a>, <a href="#tab-84">Table 84</a>).</p>
{result('2726617',83)}
<details class="more fail"><summary>Unsuccessful: choosing the score limit on a small sample (<a href="#tab-84">Table 84</a>)</summary>
{result('2726601',84)}
<p>Each limit is per classifier in multiples of 1,024 events. These builds also start routing earlier with half the threads. The sparse-only row leaves routing unchanged. All variants retain exact fallback. These timings cannot separate routing from truncation.</p></details>
<details><summary>Checks and next test</summary><p>Both samples draw contiguous JSONL slices across 17 sources. All {n:,} candidate checks matched their first control, covering counts, newest events and classifier rankings. This is a development screen. It does not measure cold disk performance or prove equivalence. A separate run (2726577) saw one difference between two unchanged builds. Five further controls agreed (2726588, {jobs['2726588']['seconds']/3600:.2f} node-hours). Check requested IDs separately from optional counts before attributing a difference to a change.</p>
<p>A result on small logs can exaggerate the savings from any table that has a fixed size.</p></details></details>"""


def latest(d, table):
    from statistics import median
    def pct(x):
        return f'{x-1:+.1%}' if abs(x-1) >= .0005 else '≈'
    def pair(x,y):
        return f'{x:.1f} → {y:.1f}'
    comparisons = []
    for j,name,label in [
        ('2726797','chain15a','Two steps'),
        ('2726797','tails15a','+ overlap checksums'),
        ('2726905','tiles03a','One step + postings'),
        ('2726909','fused03a','+ shared prefixes'),
        ('2726910','fused15a','Shared prefixes, two steps'),
        ('2727047','emitStk','Reuse merges + stack'),
        ('2727048','emitReuse','Reuse merges')]:
        if j not in d['full']:continue
        x=d['full'][j]
        a,b=[[r for r in x['runs'] if r[0]==n] for n in ['base',name]]
        assert len(a)==len(b)==2 and all(not r[-1] for r in a+b)
        pairs=[(median(r[k] for r in a),median(r[k] for r in b)) for k in (1,2,3)]
        (ta,tb),(ca,cb),(sa,sb)=pairs
        comparisons.append([j,label,pair(ta,tb),pct(tb/ta),pct(cb/ca),f'{sb/1e9:.1f}',pct(sb/sa),f'{max(r[4] for r in b)/1e9:.0f}'])
    btab=table('tab-91','<b>Table 91.</b> Same-node builds on 49.74 GB of event text, from input through checksums. Each job starts and ends with the frozen merge44 control. Medians of two runs per configuration at 112 CPU threads. Every control index was 230.75 GB. Peak is sampled working memory for the candidate.',['Job','Change','Build (s)','Time','CPU work','Index GB','Size','Peak GB'],comparisons)
    lines=[]
    for j,name in [('2726813','Two steps'),('2726909','One step + shared prefixes'),('2726910','Two steps + shared prefixes')]:
        t=next(iter(d['queries'][j].values()))
        lines.append([j,name]+[pct(t[mode]['all']['sum_ratio']) for mode in ('ram','disk')]+[pct(t[mode]['new']['sum_ratio']) for mode in ('ram','disk')]+[pct(t[mode]['all']['geomean_ratio']) for mode in ('ram','disk')])
    qtab=table('tab-92','<b>Table 92.</b> Search time relative to the control. Each pair of columns shows RAM and warm disk files. The middle pair isolates requests for the newest matches of several alternative strings. The last pair weights each request equally.',['Job','Layout','Total RAM','Disk','Newest RAM','Disk','Geo. RAM','Disk'],lines)
    lines=[]
    for j,name in [('2727080','Limit the tree'),('2727098','Limit event lists')]:
        t=d['overlap'][j]
        a,b=t['runs'][::3],t['runs'][1:3]
        m=lambda x,k:median(r[k] for r in x)
        lines.append([j,name,pair(m(a,1),m(b,1)),f'{m(a,1)/m(b,1):.1f}×',f'{m(b,3)/1e6:.1f}',f'{m(b,6)/1e6:.1f}']+
                     [pct(median(q[k]['total'] for q in t['paired'][:2])) for k in ['ram','disk']])
    otab=table('tab-93','<b>Table 93.</b> A stress test with 12 MB of events drawn at different offsets from 10 KB of generated prose. Each job has two builds of released v15 around two candidate builds on eight threads. Control index 571.7 MB, including 242.8 MB of membership lists. Search times sum the per-request medians of four alternating rounds.',['Job','Change','Build (s)','Speedup','Index MB','Lists MB','RAM','Warm disk'],lines)
    lines=[]
    for tag,t in d['counts'].items():
        title={'designed':'Designed, v15h','random':'Random, v15h','release':'Random, v15'}[tag]
        x=t['ram']
        lines.append([title,x['total'],x['hit']]+[f'{t[k]["base_us"]/t[k]["new_us"]:.1f}×' for k in ['ram','disk']]+[f'{t[k]["worst_hit"]:.2f}×' for k in ['ram','disk']])
    ctab=table('tab-94','<b>Table 94.</b> Synthetic counts of repeated character classes. Speedups use the total time over all patterns. The last two columns show the largest candidate/control time ratio among patterns that used the scan. Lower is better there.',['Sample','Patterns','Scanned','RAM','Warm disk','Worst RAM','Worst disk'],lines)
    hours=sum(v[1] for v in d['cost'].values())/3600
    return f"""
<p><b>Keep one backward step for now.</b> On 39 million events, the index with shared prefixes used 215 GB, down from 231 GB. Building it took 317 s instead of 339 s. The second backward step saved another 8 GB but made some searches substantially slower. These full builds use the same frozen engine as the earlier experiments. Tests against released v15 are labeled separately.</p>
{btab}
<p>Most event IDs repeat in suffix order. When a whole block can recover the same IDs by looking one byte back, we omit its copy. We also cache fewer copies of the lengths attached to each prefix, pack postings in batches and start computing checksums while the builder releases memory. The index stays unpublished until every writer succeeds. The last two experiments reuse the order of repeated groups of suffixes and speed up several smaller tables.</p>
{qtab}
<p>Each search comparison pins both programs to the same CPU. We alternate batches of 1,680 requests for four rounds after warm-up, then sum the median times. All requested answers agreed. With one step, total search time held within 2% of the control, but the typical request lost 4–6% and the newest matches for alternatives still took longer. With two steps, the latter cost about 46% more. We need to improve this path before adopting either layout.</p>
<details><summary>When overlapping passages make a small index expensive to build</summary>
<p>Overlapping excerpts generate long chains of prefixes. Each prefix may have almost the same events as the next. In one 12 MB build, choosing which event sets to store as differences took 70 of 87 seconds. There were 2.8 million candidate strings. Storing the full membership of every long prefix accounts for much of the time and space.</p>
{otab}
<p><b>Keep counts and newest events even for long strings.</b> The safer experiment limits full membership lists when there is more than one candidate per 256 text bytes, with a minimum budget of 4,096 candidates. It keeps nodes whose parent prefix is shorter than 64 bytes and bounds the search for a reference to 96 visits. Counts and newest events stay cached at every depth. A query that needs the complete set can still read the rows.</p>
<p>Limiting the entire tree saves much more space, but counts of 2,000-byte strings became about 15× slower in RAM. Both experiments matched direct scans for 210 queries per build and agreed with v15 on 420 requests in each paired search round. The checks cover present and absent strings, alternatives and lengths either side of the cutoff. Filters and concurrent service still need separate tests.</p>
<p><b>How often does this occur?</b> We sampled 96-byte strings by content in 4,076 full development windows of about 12 MB. In only 17 windows did more than half the sampled occurrences belong to strings present in at least 1,024 events. We rebuilt the text of the top 20 windows on the v15h candidate. The depth limit changed the index size in only one. Repeated identical text rarely creates a large tree. The difficult case has many different endpoints inside a shared passage. The synthetic speedup cannot be projected onto ordinary logs.</p>
</details>
<details><summary>Faster counts for broad character classes</summary>
<p>A count such as <code>[A-Za-z_]{{4,}}</code> needs one run of four matching bytes in an event. The new path classifies 64 bytes at once and intersects shifted masks to find runs. It stops at the first match per event. It leaves filters, ranked queries, non-ASCII classes and more complex expressions to the existing engine.</p>
<p><b>Test the existing shortcuts first.</b> Scanning immediately made one long hexadecimal count almost 400× slower. The word-shape index already knew the answer. We now try the indexed shortcuts and require a large, frequent class with at least ten effective characters, measured by inverse concentration. Both the guarded scan and fallback agreed with Python on 285 patterns across 7,900 synthetic events in both storage modes.</p>
{ctab}
<p>The first sample varies 12 sets and nine lengths. We fixed the rule before generating another 120 expressions with different sets, lengths and case options. The random sample favors wide classes. The last two rows repeat those patterns on different development slices. They measure the benefit on that query family alone. A single expensive count can dominate a mixed benchmark.</p>
</details>
<details><summary>Measurements and reproduction</summary>
<p>These additional trials used {hours:.2f} shared CPU node-hours including verification and the timed-out overlap control. No GPUs. Job numbers identify the controls. Rebuild with <code>bench/pack.sbatch</code>, <code>fusion.sbatch</code> and <code>fullbundle.sbatch</code> in the private build12 worktree. For the stress test use <code>release.sbatch</code> and <code>membership.sbatch relmem release15 12 10000</code> on v15 at <code>3f5ffa97</code>. Character classes use <code>gated.sbatch</code>, <code>novel.sbatch</code>, <code>relay.sbatch</code> and <code>again.sbatch</code>. The raw inputs and queries stay on the cluster. <code>agg_next.py</code> collects aggregate results.</p>
</details>"""
