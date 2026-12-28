"""Read-only Wave 8.5 trace reductions. Durations are ms, payloads are bytes."""
from pathlib import Path
import pandas as pd
import json
from vg821_latency import center_response
from analyze_wave41 import records
from collections import defaultdict, Counter
base=Path(__file__).resolve().parents[2]/'reports'
def measure(k,case):
    p=base/'final-trace'/k/case
    if not p.exists(): p=base/'trace'/k/case
    t=pd.read_csv(p/'timeline.csv')
    g=t[(t.frame>=32)&(t.lane=='GPU Graphics (D3D12)')].copy()
    g['ms']=(g.end_us-g.begin_us)/1000
    n=g.frame.nunique()
    m=dict(arm=k,case=case,n=n)
    def gpu(pat):
        return g.loc[g.name.str.fullmatch(pat),'ms'].sum()/n
    for name,pat in dict(terrain='GBuffer terrain',shadow='Shadow [0-3]|Shadow setup',capture='GI Clear|GI Capture',probes='Probe Trace|Probe Publish',light='Deferred composition',feedback='PageId_Feedback',material='Material feedback|Material decode').items():
        m[name]=gpu(pat)
    tt=t[t.frame.isin(g.frame)]
    for name in ['Read PageID','Retire mesh readback','Graphics ring wait','Sampler fence','Brush fence','Preview join','Compute ring wait']:
        a=tt[tt.name==name]
        m[name]=(a.end_us-a.begin_us).sum()/n/1000
    a=tt[tt.name=='Read PageID']
    m['age']=float((a.frame-a.value).median())
    for name in ['GI reuse','Shadow reuse','Probe updates']:
        a=tt[tt.name==name]
        m[name]=int(a.value.sum()) if name=='Probe updates' else len(a)
    if k in 'AB':
        d=pd.read_csv(p/'compute.csv')
        d=d[d.frame.between(33,n+32)]
        for stage,group in d.groupby('stage'):
            m[stage]=group.duration_us.sum()/1000/n
        m['overflow']=int((d.required>d.capacity).sum())
        m['uncovered']=int(d.uncovered.max())
        a=pd.read_csv(p/'compute.csv.pages.csv')
        a=a[a.frame.between(33,n+32)]
        m['copy']=int(a.copied.sum())*(60 if k=='A' else 24)
        m['relocations']=int(((a.copied>0)&(a.offset!=a.previous_offset)).sum())
        d=pd.read_csv(base/f'paths/{k}-{case}.frames.csv')
        m['exposed']=d.compute_exposed_ms.mean()
        m['compute']=d.compute_ms.mean()
        m['overlap']=d.compute_prev_graphics_overlap_ms.mean()
    else:
        counts=Counter()
        i=0
        with (p/'events.csv').open() as stream:
            next(stream)
            for line in stream:
                us,ev,l,x,y,z,s,v=line.rstrip().split(',')
                if ev=='present':i+=1
                if i<32 or i>=32+n:continue
                if ev.startswith('cuda'):
                    if ev in ('cudaH2D','cudaD2H','cudaD2D','cudaKernelD2D') and x!='0': counts['copyErrors']+=1
                    counts[ev]+=int(v)
                    if s=='2' and ev in ('cudaD2D','cudaKernelD2D'): counts['meshPayload']+=int(v)
                if ev=='coverage': counts['holes']+=int(v)
                if ev in ('tableMismatch','meshRelocate','scratchDenied','meshRefused','estimateReject'):counts[ev]+=1
        m.update(counts)
    if case=='Flight':
        d=pd.read_csv(p/'lod.csv').set_index('frame')
        m['L0initial']=int(d.loc[99].lod0)
        m['L0final']=int(d.iloc[-1].lod0)
        ok=d.lod0>=.95*1920*1080
        ids=[f for f in range(269, max(d.index)-1) if ok.loc[f:f+2].all()]
        if ids:
            m['backFrame']=ids[0]
            m['backMs']=(g[(g.name=='Editor UI')&(g.frame==ids[0])].end_us.max()-g[(g.name=='Editor UI')&(g.frame==269)].end_us.max())/1000
    if case=='Edit':
        # Match the exact preview revision on the centre page or nearest ancestor.
        pr=records((p/'console.log').read_text(errors='replace'),'SculptPreview')
        graphics=defaultdict(dict)
        for r in g.itertuples():graphics[r.frame][r.name]=(r.begin_us,r.end_us)
        presents=[]
        draws=defaultdict(list)
        with (p/'events.csv').open() as stream:
            next(stream)
            for line in stream:
                us,ev,l,x,y,z,s,v=line.rstrip().split(',')
                if ev=='present': presents.append(int(us))
                if ev=='gpuTick':tick=int(v)-1
                if ev=='gpuDraw' and 289<=int(v)<=398:
                    draws[int(v)].append((tick if k in 'AB' else len(presents),int(l),int(x),int(y),int(z)))
        assert len(presents)==320 and len(pr)==110
        rows=[]
        for r in pr:
            a=int(r['input_us'])
            key=list(map(int,r['center_key'].split(',')))
            v=int(r['revision'])
            f0=int(r['input_frame'])
            candidates=[(f,l) for f,l,x,y,z in draws[v] if f>=f0 and [x,y,z]==[i>>l for i in key]]
            row=dict(tool=r['tool'],frame=f0,revision=v,preview=(int(r['published_us'])-a)/1000)
            if candidates:
                f,l=min(candidates)
                if 'Tonemap_Pass' in graphics[f]:
                    row.update(draw=f,lod=l,tonemap=(graphics[f]['Tonemap_Pass'][1]-a)/1000,present=(presents[f]-a)/1000)
            rows.append(row)
        e=pd.DataFrame(rows)
        e.to_csv(base/f'latency-{k}.csv',index=False)
        m['drawn']=int(e.tonemap.count())
        m['firstFrame']=int(e.draw.min())
        for field in ['preview','tonemap','present']:
            m[field]=e[field].median()
            m[field+'95']=e[field].quantile(.95)
        paired=p.parent/'EditControl'
        if (paired/'run.json').exists():
            samples=[]
            resp=center_response(p,paired,pr[0],graphics,presents,samples)
            (base/f'center-{k}.json').write_text(json.dumps(resp,indent=2))
            pd.DataFrame(samples).to_csv(base/f'center-{k}.csv',index=False)
            m['pixel']=resp.get('input_to_tonemap_ms')
    return m
if __name__=='__main__':
    data=[measure(k,case) for case in ['Edit','Flight'] for k in 'ABCD']
    d=pd.DataFrame(data)
    print(d.round(4).T.to_string())
    d.to_csv(base/'diagnostics.csv',index=False)
