"""Join the one-based material trace to CPU/GPU events and validate matched runs."""
import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from w12_residency import frame_ms

GPU = 'GPU Graphics (D3D12)'
PASSES = ['Material feedback','Material decode','Material index publication',
          'Geology gradients and AO','Material pixel coverage','Material_Residency']


def times(folder):
    # The long cases also log absolute timestamps to survive profiler ring wrap.
    absolute = (folder/'timeline.csv').exists()
    filename = 'timeline.csv' if absolute else 'profile.csv.frames.csv'
    events = []
    cpu, end = {}, {}
    durations = defaultdict(dict)
    with (folder/filename).open() as source:
        for r in csv.DictReader(source):
            f=int(r['frame'])+1
            if absolute:
                if r['lane']=='Main' and r['name']=='Frame':
                    cpu[f]=int(r['begin_us'])/1000
                if r['lane']!=GPU:
                    continue
                r.update(scope=r['name'],start_ms=int(r['begin_us'])/1000,
                         end_ms=int(r['end_us'])/1000,
                         duration_ms=(int(r['end_us'])-int(r['begin_us']))/1000)
            elif r['lane']=='CPU' and r['scope']=='Frame':
                cpu[f]=float(r['duration_ms'])
            if r['lane']==GPU:
                if r['depth']=='0':
                    events.append(r)
                    end[f]=max(end.get(f,0),float(r['end_ms']))
                if r['scope'] in PASSES:
                    durations[f][r['scope']]=float(r['duration_ms'])
    spans=frame_ms(events)
    elapsed={}
    start=0.
    for f in sorted(spans):
        assert f==len(elapsed)+1,(folder,f,len(elapsed))
        elapsed[f]=end[f]-cpu[1] if absolute else start+end[f]
        start+=cpu[f]
    return spans,elapsed,durations


def distribution(vals):
    a=sorted(vals)
    return dict(n=len(a),median=statistics.median(a),p95=a[math.ceil(.95*len(a))-1],maximum=a[-1])


def summarize(folder):
    with (folder/'materials.csv').open() as source:
        rows=sorted(({k:(float(v) if k=='gpu_us' else int(v)) for k,v in row.items()}
                     for row in csv.DictReader(source)),key=lambda r:r['frame'])
    receipt=json.loads((folder/'run.json').read_text())
    actions=json.loads((folder/'actions.json').read_text())
    dwell=actions[0]['atFrame']
    env=receipt['env']
    assert receipt['ok'] and len(rows)==dwell+52
    assert [a['atFrame']-dwell for a in actions]==list(range(24))
    assert all(a['eye']==[.14*min(i+1,23-i),69.94,-30] for i,a in enumerate(actions))
    assert all(env['ISOLITH_'+k]==v for k,v in dict(GEO_TILING='8',GEO_OCTAVES='20',
        GEO_AUTOMATIC='1',MATERIAL_CHUNK='4',GEO_LOD_BIAS='0').items())
    assert env['ISOLITH_GEO_REFINEMENT']==('5' if float(env['ISOLITH_GEO_TEXELS'])==1 else '3')
    cmd=receipt['command']
    start=cmd.index('--headless-camera')+1
    assert list(map(float,cmd[start:start+3]))==[0,69.94,-30]
    assert float(cmd[cmd.index('--headless-pitch')+1])==.30
    assert 'Intel(R) UHD Graphics 630' in (folder/'engine.log').read_text(encoding='utf-8-sig',errors='replace')
    legacy='published' not in rows[0]
    for i,r in enumerate(rows):
        assert r['frame']==i+1
        assert r['requested']==r['hits']+r['pending']+r['generated']
        assert r['visible_pixels']==r['exact_pixels']+r['fallback_pixels']+r['uncovered_pixels']
        assert r['visible_pixels']>0
        if not legacy:
            assert r['useful_published']<=r['published']==r['generated']<=r['admitted']<=r['budget']
            if env.get('ISOLITH_GEO_MOVING_BATCH') and dwell<i+1<=dwell+24:
                assert r['budget']==int(env['ISOLITH_GEO_MOVING_BATCH'])
    spans,ms,gpu=times(folder)
    assert dwell+24 in ms
    data=dict(path=folder.relative_to(folder.parent.parent).as_posix(),exe=receipt['exe'],seconds=receipt['seconds'],
              pool=int(env['ISOLITH_MATERIAL_POOL_MIB']),target=float(env['ISOLITH_GEO_TEXELS']),
              budget=int(env['ISOLITH_GEO_BATCH']),moving=env.get('ISOLITH_GEO_MOVING_BATCH'),
              baseline=legacy,slots=rows[0]['pool_slots'],dwell=dwell,
              peakGather=max(r['request_keys'] for r in rows),overflow=sum(r['feedback_overflow'] for r in rows),
              peakLive=max(r['active'] for r in rows),evictions=sum(r['evicted'] for r in rows))
    fixed=rows[:dwell]
    def point(f):
        return dict(frame=f,ms=round(ms[f],2),retiredMs=None if legacy else rows[f-1]['elapsed_us']/1000) if f else None
    def times_to(test):
        first=next((r['frame'] for r in fixed if test(r)),None)
        last_bad=max((r['frame'] for r in fixed if not test(r)),default=0)
        return dict(first=point(first),sustained=point(last_bad+1 if last_bad<dwell else None))
    thresholds={'coarse':times_to(lambda r:r['uncovered_pixels']==0)}
    for t in (90,95,99,100):
        thresholds[str(t)]=times_to(lambda r:100*r['exact_pixels']>=t*r['visible_pixels'])
    data.update(thresholds=thresholds)
    def phase(start,stop):
        seq=rows[start-1:stop]
        total=lambda k:sum(r[k] for r in seq)
        peak=lambda k:max(r[k] for r in seq)
        pct=lambda k:100*total(k)/total('visible_pixels')
        elapsed=ms[stop]-ms.get(start-1,0)
        fields=['request_keys','requested','generated','pending','detail_pages','evicted']
        if not legacy:
            fields+=['admitted','published','useful_published','retained_published','retained_pending','cpu_plan_us']
        result=dict(start=start,stop=stop,ms=elapsed,gpu=distribution([spans[i] for i in range(start,stop+1)]),
                    gpuPassMs={p:sum(gpu[i].get(p,0) for i in range(start,stop+1))/len(seq) for p in PASSES},
                    exact=pct('exact_pixels'),parent=pct('fallback_pixels'),holes=pct('uncovered_pixels'),
                    uncoveredPixels=total('uncovered_pixels'),parentPixels=total('fallback_pixels'),
                    visiblePixels=total('visible_pixels'),overflow=total('feedback_overflow'),
                    generated=total('generated'),pagesPerSecond=1000*total('generated')/elapsed,
                    mean={k:total(k)/len(seq) for k in fields},peak={k:peak(k) for k in fields})
        if not legacy:
            direct=total('direct_published')
            result.update(usefulPerSecond=1000*total('useful_published')/elapsed,
                          direct=direct,latency=total('latency_sum_frames')/direct if direct else None,
                          maxLatency=peak('latency_max_frames'),ring=peak('feedback_frames'),
                          retained=total('retained_published'))
        return result
    stable=thresholds['100']['sustained']
    data.update(cold=phase(1,stable['frame'] if stable else dwell),fixed=phase(1,dwell),
                tail=phase(dwell-15,dwell),motion=phase(dwell+1,dwell+24),
                returned=phase(dwell+25,min(dwell+48,max(ms))))
    data['trace']=[[f,round(ms[f],2),round(spans[f],2),round(100*r['exact_pixels']/r['visible_pixels'],4),
                    r['generated'],r['pending'],r.get('useful_published'),r['uncovered_pixels']]
                   for f,r in enumerate(rows,1) if f in spans]
    return data


def collect(root):
    data=[]
    for group in ('legacy','sweep','hybrid','controls'):
        for p in sorted((root/group).glob('*/run.json')):
            d=summarize(p.parent)
            data.append(d)
            print(d['path'],[(k,v['first']['frame'] if v['first'] else '-') for k,v in d['thresholds'].items()],
                  'stable',d['thresholds']['100']['sustained'],'tail',d['tail']['generated'],
                  'gpu',round(d['motion']['gpu']['p95'],2))
    (root/'metrics.json').write_text(json.dumps(data,indent=1))
    return data


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    collect(p.parse_args().out.resolve())
