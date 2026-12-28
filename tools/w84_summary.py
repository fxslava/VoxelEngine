"""Build the offline timing and comparison index from completed Wave 8.4 traces."""
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import csv
import json
from statistics import median, mean
from math import ceil
from vg84_geometry import rows
from w84_path import write_rows


def stats(numbers):
    values=sorted(numbers)
    if not values:
        return [None]*4
    return [round(v,4) for v in (median(values),values[ceil(.95*len(values))-1],max(values),mean(values))]


def summary(path, side, case, samples):
    meta=json.loads((path/'run.json').read_text())
    out=dict(side=side,route=case,profile=meta['profile'],scene=meta['scene'],revision=meta['terrainRevision'],
             frames=len(samples),trace=meta['trace'],capture=int('--capture-dir' in meta['command']),
             executable=meta['sha256'])
    out['fixed']=int('ISOLITH_FIXED_REPLAY' in meta['env'])
    # Two substantial 3D clients suggest contention. A single busy process
    # could be either the editor or another client, especially during startup.
    second=[sorted(list(sample.values())+[0,0])[-2] for _,sample in meta.get('load3D',[])]
    out['sample_count']=len(second)
    out['concurrent_samples']=sum(load>=10 for load in second) if second else None
    for field in dict.fromkeys(k for row in samples for k in row if k!='frame'):
        for stat,value in zip(('p50','p95','max','mean'),stats(float(r[field]) for r in samples if r.get(field))):
            out[field+'_'+stat]=value
    for name in ['Shadow reuse','GI reuse']:
        out[name]=0
    for r in rows(path/'timeline.csv'):
        if r['name'] in ('Shadow reuse','GI reuse') and int(r['frame'])>=32:
            out[r['name']]+=1
    # Explicit motion / stroke windows. These are separate from steady-tail and route-wide numbers.
    lo,hi={'Flight':(76,117),'CaveFlight':(76,117),'Return':(145,186),'Turn':(65,86),
           'Height':(55,165),'Build':(55,165),'Clay':(55,165)}.get(case,(60,10**6))
    focus=[r for r in samples if lo<=int(r['frame'])<hi]
    for k in ['cpu_ms','graphics_ms','completion_interval_ms']:
        for stat,value in zip(('p50','p95','max','mean'),stats(float(r[k]) for r in focus if r.get(k))):
            out['active_'+k+'_'+stat]=value
    out['fps']=round(1000/out['completion_interval_ms_mean'],2)
    return out


def main(root):
    paths=root/'paths'
    catalog=json.loads((paths/'catalog.js').read_text()[len('const catalog='):-1])
    totals,passes=[],[]
    for key,(side,case) in catalog.items():
        path=root/side/case
        frames=list(rows(paths/(key+'.frames.csv')))
        item=summary(path,side,case,frames)
        totals.append(item)
        for r in rows(paths/(key+'.passes.csv')):
            passes.append(dict(key=key,**r))
    write_rows(root/'routes.csv',totals)
    write_rows(root/'passes.csv',passes)
    comparisons=[]
    table=defaultdict(dict)
    for r in passes:
        table[r['key']][r['lane'],r['operation']]=r
    for a,b in [('Base','Final'),('CineBase','CineFinal'),('Control','Final'),('CineControl','CineFinal'),
                ('Isolated','Final'),('CineIsolated','CineFinal'),('RepeatBase','Final'),
                ('FlyBase','FlyRepeat'),('Present','Tearing'),('Fixed','Final'),('CineFixed','CineFinal'),('RepeatBase','Repeat')]:
        for case in sorted({k['route'] for k in totals}):
            if case=='Height' and a in ('Base','CineBase','Control','CineControl'):
                continue
            l,r=table[a+'-'+case],table[b+'-'+case]
            if not l or not r:
                continue
            for lane,name in sorted(l.keys()|r.keys()):
                row=dict(before=a,after=b,route=case,lane=lane,operation=name)
                for k in ['mean_ms','p50_ms','p95_ms','max_ms','critical_ms','active']:
                    row['before_'+k]=l.get((lane,name),{}).get(k,'')
                    row['after_'+k]=r.get((lane,name),{}).get(k,'')
                comparisons.append(row)
    if comparisons:
        write_rows(root/'comparison.csv',comparisons)
    payload=json.dumps([totals,passes],separators=(',',':')).replace('<','\\u003c')
    html=Path(__file__).with_suffix('.html').read_text(encoding='utf8')
    (root/'index.html').write_text(html.replace('/*DATA*/',payload),encoding='utf8')
    print(len(totals),'traces',len(passes),'pass summaries')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reports',type=Path)
    main(parser.parse_args().reports)
