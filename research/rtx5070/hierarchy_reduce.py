"""Aggregate independent matched hierarchy runs. Coverage samples are pixel weighted."""
import argparse
import csv
import gzip
import json
from pathlib import Path
import shutil
import numpy as np
from w121_metrics import times
from hierarchy_run import cases, FRAMES, events, path, SCENE, STILL, HERE, verify
from validation import route
from sweep import key_trace

OUT = HERE/'hierarchy'


def tabular(filename,rows):
    with (gzip.open(filename,'wt',newline='') if filename.suffix=='.gz' else filename.open('w',newline='')) as f:
        writer=csv.DictWriter(f,rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def integers(folder,file):
    with (folder/file).open() as f:
        return sorted(({k:(int(v) if k!='gpu_us' else float(v)) for k,v in row.items()}
                       for row in csv.DictReader(f)),key=lambda r:(r['frame'],r.get('band',0)))


def ratio(num,den):
    return num/den if den else None


def coverage(bands):
    def total(k):
        return sum(b[k] for b in bands)
    n=total('visible')
    return dict(visible=n,exact=ratio(total('exact'),n),fallback=ratio(total('fine_only')+total('coarse'),n),
                uncovered=ratio(total('uncovered'),n),deficit=ratio(total('deficit_q8'),256*(n-total('uncovered'))),
                within_two=ratio(total('coarse_le2'),total('coarse')),fine_only=ratio(total('fine_only'),n),
                requested_lod=ratio(total('requested_q8'),256*n),
                covered_requested_lod=ratio(total('covered_requested_q8'),256*(n-total('uncovered'))),
                resolved_lod=ratio(total('resolved_q8'),256*(n-total('uncovered'))),
                max_deficit=max(b['max_deficit_q8'] for b in bands)/256,
                missing_pixels=total('uncovered'))


def analyze(base,root,case,stats,distance,raw,per_band,receipts):
    name,policy,budget,visual=case
    folder=path(root,*case)
    receipt=verify(folder,visual,name,policy,budget)
    actions,end=events(visual)
    cam=route.require_validated(base,SCENE,route.pose,actions,end,runtime=Path(receipt['command'][0]).parent)
    config=dict(scene=SCENE,id=name,policy=policy,budget=budget)
    evidence=dict(**config,visual=visual,camera_sha256=cam,settings=receipt['env'],exe=receipt['exe'],
                  hashes={s:route.sha(folder/s) for s in ['run.json','actions.json','engine.log','materials.csv',
                        'profile.csv.frames.csv','materials.csv.keys','materials.csv.bands.csv']})
    receipts.append(evidence)
    data=integers(folder,'materials.csv')
    bands=integers(folder,'materials.csv.bands.csv')
    assert len(bands)==6*len(data)==6*end
    key_trace(folder,data)
    gpu,elapsed,passes=times(folder)
    with (folder/'profile.csv.frames.csv').open() as f:
        cpu={int(e['frame'])+1:float(e['duration_ms']) for e in csv.DictReader(f)
             if e['lane']=='CPU' and e['scope']=='Frame'}
    def slices(i):
        return bands[6*(i-1):6*i]
    for i,r in enumerate(data,1):
        block=slices(i)
        assert [b['band'] for b in block]==list(range(6)) and all(b['frame']==i for b in block)
        assert r['published']==r['generated']<=r['admitted']<=r['budget']==budget
        assert r['feedback_overflow']==0
        assert all(b['visible']==sum(b[k] for k in ('exact','coarse','fine_only','uncovered')) for b in block)
        for k in ('visible','exact','uncovered'):
            assert r[k+'_pixels']==sum(b[k] for b in block),(folder,i,k)
        assert r['fallback_pixels']==sum(b['fine_only']+b['coarse'] for b in block)
        if i<=end-5:
            r.update(gpu_ms=gpu[i],cpu_ms=cpu[i],gpu_end_ms=elapsed[i],
                     index_ms=passes[i].get('Material index publication',0),
                     detail_ms=passes[i].get('Geology gradients and AO',0),
                     coverage_ms=passes[i].get('Material pixel coverage',0))
        else:
            r.update(gpu_ms=None,cpu_ms=None,gpu_end_ms=None,index_ms=None,detail_ms=None,coverage_ms=None)
        r.update({k:block[0][k] for k in ['complete_chains','ready_chains','chain_us']})
        raw.append(dict(**config,visual=visual)|r)
        per_band.extend(dict(**config,visual=visual)|b for b in block)
    if visual:
        from hierarchy import heatmap
        heatmap.check(folder)
        for i in FRAMES:
            prefix=f'{name}-{policy}-{i}'
            shutil.copyfile(folder/f'frame-{i}.png',OUT/(prefix+'-view.png'))
            heatmap.render(folder,i,OUT/(prefix+'-heat.png'))
        phases=[('stop',52,65),('turn',66,86),('edit',145,end-5)]
    else:
        phases=[('cold',0,STILL),('near',STILL,STILL+24),('flight',STILL+24,STILL+36),
                ('extended',STILL+36,end-5)]
    for phase,lo,hi in phases:
        window=data[lo:hi]
        samples=bands[lo*6:hi*6]
        def avg(k):
            return sum(r[k] for r in window)/len(window)
        def sustained(n):
            seen=[i for i in range(lo+1,hi+1) if any(b['visible'] for b in slices(i)[:n])]
            bad=[i for i in seen if any(b['exact']!=b['visible'] for b in slices(i)[:n])]
            return next((i for i in seen if i>max(bad,default=lo)),None)
        row=dict(**config,phase=phase,frames=len(window))
        for key,n in [('global',6),('near',2)]:
            frame=sustained(n) if phase=='cold' else None
            row.update({key+'_frame':frame,key+'_ms':elapsed.get(frame)})
        for key in ('gpu','cpu'):
            for q in (50,95,99):
                row[f'{key}_p{q}']=np.percentile([r[key+'_ms'] for r in window],q)
        row.update(plan_ms=avg('cpu_plan_us')/1000,chain_ms=avg('chain_us')/1000,index_ms=avg('index_ms'),
                   bake_ms=avg('gpu_us')/1000,detail_ms=avg('detail_ms'),coverage_ms=avg('coverage_ms'),
                   published=avg('published'),util=avg('published')/budget,chains=avg('complete_chains'),
                   ready=avg('ready_chains'),repeated=avg('repeated'),evicted=avg('evicted'),
                   pps=1000*avg('published')*len(window)/(elapsed[hi]-elapsed.get(lo,0)),
                   **coverage(samples))
        stats.append(row)
        for n in range(6):
            distance.append(dict(**config,phase=phase,band=n,**coverage(samples[n::6])))
    print(folder,'checked',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base',type=Path)
    parser.add_argument('root',type=Path)
    args=parser.parse_args()
    stats,distance,raw,bands,receipts=[],[],[],[],[]
    OUT.mkdir(exist_ok=True)
    for case in cases():
        analyze(args.base,args.root,case,stats,distance,raw,bands,receipts)
    assert len({r['exe'] for r in receipts})==1
    assert len({r['hashes']['actions.json'] for r in receipts})==2
    assert len(stats)==66 and len(distance)==396
    for name,rows in [('stats.csv',stats),('distance.csv',distance),('frames.csv.gz',raw),('bands.csv.gz',bands)]:
        tabular(OUT/name,rows)
    (OUT/'receipts.json.gz').write_bytes(gzip.compress(json.dumps(receipts).encode(),mtime=0))


if __name__=='__main__':
    main()
