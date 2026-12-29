"""Summarize paired launches, giving each run equal weight for frame statistics."""
import csv
import gzip
import statistics
from collections import defaultdict
from pathlib import Path

HERE=Path(__file__).resolve().parent


def group_data():
    with (HERE/'editor.csv').open() as stream:
        runs=list(csv.DictReader(stream))
    with gzip.open(HERE/'per-frame.csv.gz','rt') as stream:
        rows=csv.DictReader(stream)
        for run in runs:
            batch=[next(rows) for _ in range(265)]
            warm=batch[192:224]
            run['warm_evicted']=sum(float(b['evicted']) for b in warm)
            run['warm_active']=statistics.mean(float(b['active']) for b in warm)
            run['warm_slots']=float(warm[0]['pool_slots'])
    for keys in [('scene','mib','tpp'),('id',),('scene','mib','tpp','id')]:
        groups=defaultdict(list)
        for r in runs:
            groups[tuple(r[key] for key in keys)].append(r)
        for values,group in sorted(groups.items()):
            result={k:'' for k in ('scene','mib','tpp','id')}
            result.update(dict(zip(keys,values)))
            exact=[r for r in group if r['exact_frame']]
            def mean(key,rows=group):
                if rows:
                    return round(statistics.mean(float(r[key]) for r in rows),7)
            result.update(launches=len(group),sustained=len(exact),frame=mean('exact_frame',exact),
                          ms=mean('exact_ms',exact),warm_evicted=mean('warm_evicted'),
                          warm_active=mean('warm_active'),warm_slots=mean('warm_slots'))
            for phase in ('cold','fill','warm','near','flight'):
                prefix=phase+'_'
                pages=prefix+'published'
                count=sum(int(r[pages]) for r in group)
                for k in ['us','bake_detail_us']:
                    result[prefix+k]=round(sum(float(r[prefix+k] or 0)*int(r[pages]) for r in group)/count,7) if count else ''
                for k in ['p50','p95','p99','published','exact','fallback','missing','worst_exact']:
                    result[prefix+k]=mean(prefix+k)
            yield result


if __name__=='__main__':
    rows=list(group_data())
    with (HERE/'summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
