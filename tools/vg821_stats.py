"""Summarize fixed 720p trace suites in zero-based frame windows."""
from bisect import bisect_right
from collections import Counter, defaultdict
import argparse
import csv
import json
from pathlib import Path
import math
from analyze_vg_allocator import analyze
from vg821_first import rows


def table(path,items):
    if not items:
        return
    with path.open('w',newline='') as f:
        out=csv.DictWriter(f, fieldnames=items[0])
        out.writeheader()
        out.writerows(items)


def stats(v):
    vals=sorted(v)
    return [round(vals[math.ceil(q*len(vals))-1],3) for q in (.50,.95,1)] if vals else ['']*3


def windows(case,count):
    yield 'cold',0,44
    if 'Flight' in case or 'Transit' in case:
        yield 'away',76,116
        yield 'return',145,185
        yield 'refine',186,218
    elif case=='Empty':
        yield 'create',62,126
        yield 'cut',127,165
    elif case!='Cave':
        yield 'stroke',55,164 if case in ('Boundary','Height') else 159
    yield 'settle',count-31,count-1


def summarize(path,dst):
    name=path.name
    alloc=analyze(path/'compute.csv',dst)
    (dst/'run.json').write_bytes((path/'run.json').read_bytes())
    frames={int(r['frame'])-1:r for r in rows(dst/'allocator.csv')}
    raster={int(r['frame']):r for r in rows(path/'lod.csv')}
    timestamps,stages=defaultdict(list),defaultdict(dict)
    for r in rows(path/'timeline.csv'):
        f,n=int(r['frame']),r['name']
        if f not in frames:
            continue
        a,b=int(r['begin_us']),int(r['end_us'])
        if r['lane']=='Main' and n=='Frame':
            frames[f]['start']=a
            frames[f]['cpu_ms']=(b-a)/1000
        if r['lane'].startswith('GPU Graphics'):
            timestamps[f]+=[a,b]
            if n!='Scene':
                stages[f][n]=(b-a)/1000
        if r['lane']=='Detail' and 'wait' in n:
            stages[f][n]=(b-a)/1000
    for r in rows(path/'compute.csv'):
        stages[int(r['frame'])-1][r['stage']]=float(r['duration_us'])/1000
    # The last Present exits without a CPU frame end. Graphics query retirement
    # trails by two frames. Exclude these tails from all timing comparisons.
    starts=[r['start'] for r in frames.values() if 'start' in r]
    counts=defaultdict(Counter)
    with (path/'events.csv').open() as stream:
        for line in stream:
            if ',evict,' in line or ',add,' in line or ',complete' in line:
                u,n,*_=line.split(',')
                counts[bisect_right(starts,int(u))-1][n]+=1
    old,seen={},set()
    for r in rows(path/'compute.csv.pages.csv'):
        f=int(r['frame'])-1
        key=tuple(r[k] for k in ('lod','x','y','z'))
        slot=r['slot']
        state=(key,int(r['body']),r['revision'],int(r['offset']))
        c=counts[f]
        prev=old.get(slot)
        if r['kind']=='waiting':
            old.pop(slot,None)
            continue
        if r['kind'] in ('add','refresh'):
            c['generated']+=1
            c['new_vertices']+=state[1]
            c['regen']+=int((key,state[2]) in seen)
            seen.add((key,state[2]))
            if prev and prev[0]==key and max(prev[3],state[3])!=4294967294:
                c['fill']+=int(not prev[1] and state[1]>0)
                c['clear']+=int(prev[1]>0 and not state[1])
                c['modified']+=int(prev[1]>0 and state[1]>0)
                c['fit']+=int(prev[1]>=state[1]>0)
        elif r['kind']=='survivor' and prev and prev[0]==key and not int(frames[f]['reuse']):
            c['moves']+=int(state[1]>0 and prev[3]!=state[3])
        old[slot]=state
    results=[]
    for phase,lo,hi in windows(name,len(frames)):
        group=[i for i in frames if lo<=i<=hi and i in timestamps and 'start' in frames[i]]
        if not group:
            continue
        labels=[raster[i] for i in group if i in raster and int(raster[i]['sameView'])==1]
        pixels=[max(0,int(r['lost'])) for r in labels]
        duration=sum(frames[i]['cpu_ms'] for i in group)
        out=dict(case=name,phase=phase,first=min(group),last=max(group),n=len(group),
                 fps=round(len(group)*1000/duration,2))
        series={'cpu':[frames[i]['cpu_ms'] for i in group],
                'graphics':[(max(timestamps[i])-min(timestamps[i]))/1000 for i in group],
                'compute':[float(frames[i]['compute_us'])/1000 for i in group]}
        for k in ('copy_survivors','emit_caps','allocation','Render_Voxel_Shells_And_Tiles','Lighting_Pass','Graphics ring wait'):
            series[k]=[stages[i][k] for i in group if k in stages[i]]
        for k,v in series.items():
            out.update(zip([k+'_'+suffix for suffix in ('p50','p95','max')],stats(v)))
        for k in ('resident','occupied_bytes','required','emitted','minimum_lod','deferred','uncovered','holes_bytes'):
            out[k+'_peak']=max(int(frames[i][k]) for i in group)
        for k in ('copy_bytes','relocated_bytes','reuse','incoming','class_over_budget'):
            out[k]=sum(int(frames[i][k]) for i in group)
        for k in ('evict','add','generated','regen','new_vertices','moves','fill','clear','modified','fit'):
            out[k]=sum(counts[i][k] for i in group)
        out.update(vertices_s=round(out['new_vertices']*1000/duration),pages_s=round(out['generated']*1000/duration,2),
                   matched=len(labels),loss_frames=sum(v>0 for v in pixels),worst_loss=max(pixels,default=''),
                   lod0_pct=round(100*sum(int(r['lod0']) for r in labels)/max(1,sum(int(r['terrain']) for r in labels)),2) if labels else '')
        results.append(out)
    return results


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root',type=Path)
    ap.add_argument('side')
    ap.add_argument('cases',nargs='*')
    args=ap.parse_args()
    base=args.root/args.side
    dst=args.root/'detail'/args.side
    data=[]
    for name in args.cases or sorted(d.name for d in base.iterdir() if (d/'times.json').exists() and not d.name.endswith('Control')):
        print(name,flush=True)
        data+=summarize(base/name,dst/name)
    table(dst/'windows.csv',data)
