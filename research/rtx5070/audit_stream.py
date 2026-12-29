"""Audit reactive pipeline traces and aggregate matched trajectory windows."""
import csv
import gzip
import json
import hashlib
import itertools
from collections import Counter, defaultdict
from pathlib import Path
import statistics as stats
import sys
import numpy as np
from sweep import BUDGETS, SCENES, NAMES, STILL, END

HERE=Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(root):
    with (HERE/'sweep.csv').open() as f:
        summary=list(csv.DictReader(f))
    expected={(scene,n,name,1) for scene in SCENES for n in BUDGETS for name in NAMES
              if scene=='Mountain' or n in (4096,16384)}
    receipts=[]
    groups=defaultdict(list)
    with gzip.open(HERE/'pipeline.csv.gz','rt') as f:
        stream=csv.DictReader(f)
        for s in summary:
            key=s['scene'],int(s['budget']),s['id'],int(s['repeat'])
            expected.remove(key)
            scene,budget,name,repeat=key
            folder=root/'sweep'/f'{scene}-{budget}-{repeat}-{name}'
            receipt=json.loads((folder/'run.json').read_text())
            assert receipt['ok'] and receipt['exe']==s['exe']
            assert s['keys_sha256']==sha(folder/'materials.csv.keys')
            entries=[next(stream) for i in range(END-5)]
            assert all(all(r[k]==s[k] for k in ['scene','budget','id','repeat']) for r in entries)
            assert all(int(r['frame'])==i for i,r in enumerate(entries,1))
            for r in entries:
                assert int(r['repeated'])+int(r['first_publications'])==int(r['published'])==int(r['generated'])
                assert int(r['published'])<=int(r['admitted'])<=budget
                assert int(r['visible_pixels'])==sum(int(r[k]) for k in ['exact_pixels','fallback_pixels','uncovered_pixels'])
                assert int(r['requested'])==sum(int(r[k]) for k in ['pending','hits','generated'])
            for phase,count in [('fill',STILL),('near',24),('flight',12),('stress',48)]:
                window=[r for r in entries if r['phase']==phase]
                assert len(window)==count
                def values(k):
                    return [float(r[k]) for r in window if r[k]!='']
                def total(k):
                    return sum(values(k))
                assert np.isclose(total('published')/len(window),float(s[phase+'_published']))
                assert np.isclose(total('exact_pixels')/total('visible_pixels'),float(s[phase+'_exact']))
                assert np.isclose(np.percentile(values('gpu_ms'),95),float(s[phase+'_p95']))
                groups[scene,budget,name,phase].append(window)
            files=['run.json','actions.json','engine.log','materials.csv','profile.csv.frames.csv']
            receipts.append(dict(case=folder.name,seconds=receipt['seconds'],exe=s['exe'],
                                 settings=receipt['env'],command=receipt['command'],
                                 sha256={k:sha(folder/k) for k in files},keys=s['keys_sha256']))
        assert not expected and next(stream,None) is None
    assert len({r['exe'] for r in receipts})==len({r['sha256']['actions.json'] for r in receipts})==1
    (HERE/'sweep-receipts.json.gz').write_bytes(gzip.compress(json.dumps(receipts).encode(),mtime=0))
    pairs=[]
    for (scene,budget,name,phase),windows in sorted(groups.items()):
        assert len(windows)==1
        batch=windows[0]
        def numbers(key):
            return [float(r[key]) for r in batch if r[key]!='']
        def avg(key):
            return stats.mean(numbers(key)) if numbers(key) else None
        def sumcol(key):
            return sum(numbers(key))
        results=[r for r in summary if r['scene']==scene and r['id']==name and int(r['budget'])==budget]
        elapsed=sum(float(s[phase+'_wall_ms']) for s in results)
        pgs=sumcol('published')
        row=dict(scene=scene,budget=budget,id=name,phase=phase,frames=len(batch),
                 published_pps=1000*pgs/elapsed,useful_pps=1000*sumcol('useful_published')/elapsed,
                 first_pps=1000*sumcol('first_publications')/elapsed,
                 utilization=pgs/(budget*len(batch)),at_cap=numbers('published').count(budget),
                 repeat_fraction=sumcol('repeated')/pgs if pgs else None,
                 wall_ms=elapsed/len(batch),max_pending=max(numbers('pending')),
                 peak_published=max(numbers('published')),overflow=sumcol('feedback_overflow'),
                 deficit=max(numbers('capacity_deficit')),rejected_or_initial=numbers('feedback_frames').count(0),
                 feedback_max=max(numbers('feedback_frames')),
                 direct_delay=sumcol('latency_sum_frames')/sumcol('direct_published') if sumcol('direct_published') else None,
                 direct_max=max(numbers('latency_max_frames')))
        for k in ['request_keys','accepted_keys','requested','pending','retained_pending','admitted','generated','published',
                  'useful_published','evicted','repeated','detail_pages','index_patches','cpu_read_us','cpu_plan_us',
                  'cpu_record_bake_us','cpu_publish_us','cpu_detail_us','gather_ms','gpu_us','index_ms',
                  'detail_ms','coverage_ms','bake_to_index_ms','feedback_to_index_ms']:
            row[k]=avg(k)
        for k in ['exact','fallback','uncovered']:
            row[k]=sumcol(k+'_pixels')/sumcol('visible_pixels')
        row['holes']=sumcol('uncovered_pixels')
        for q in (50,95,99):
            row[f'gpu_p{q}']=np.percentile(numbers('gpu_ms'),q)
        pairs.append(row)
    with (HERE/'phases.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,pairs[0].keys())
        writer.writeheader()
        writer.writerows(pairs)
    print(len(receipts),'runs;',sum(r['frames'] for r in pairs),'trace rows;',len(pairs),'phase summaries')


if __name__=='__main__':
    summarize(Path(sys.argv[1]))
