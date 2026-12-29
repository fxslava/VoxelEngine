"""Reduce per-frame D3D12 profiler events and one-based material trace rows."""
import csv
import json
from pathlib import Path
import numpy as np


from w121_metrics import times as timings


def reduce_run(directory, config, still, move):
    gpu, elapsed, passes = timings(directory)
    with (directory/'materials.csv').open(newline='') as stream:
        rows = sorted(({k:float(v) for k,v in row.items()} for row in csv.DictReader(stream)), key=lambda r:r['frame'])
    assert [r['frame'] for r in rows[:still+move]] == list(range(1,still+move+1)), directory
    def exact(r):
        return r['visible_pixels'] > 0 and r['exact_pixels'] == r['visible_pixels']
    last_bad = max((i for i,r in enumerate(rows[:still]) if not exact(r)), default=-1)
    first = last_bad+2 if last_bad+2<=still else None
    outcome = dict(config, exact_frame=first, exact_ms=elapsed[first] if first else None)
    for r in rows:
        f = int(r['frame'])
        r['gpu_frame_ms'] = gpu.get(f)
        r['gpu_end_ms'] = elapsed.get(f)
        r['detail_ms'] = passes[f].get('Geology gradients and AO',0)
    for phase, group in [('cold',rows[:12]),('fill',rows[:still]),('warm',rows[still-32:still]),('near',rows[still:still+24]),('flight',rows[still+24:still+move])]:
        def total(key):
            return sum(r[key] for r in group)
        times = [r['gpu_frame_ms'] for r in group if r['gpu_frame_ms'] is not None]
        assert len(times) >= .9*len(group), (directory,phase,len(times))
        prefix = phase+'_'
        outcome[prefix+'frames'] = len(times)
        for q,p in zip([50,95,99],np.percentile(times,[50,95,99])):
            outcome[prefix+f'p{q}'] = round(float(p),6)
        for label,key in [('exact','exact_pixels'),('fallback','fallback_pixels'),('missing','uncovered_pixels')]:
            outcome[prefix+label] = total(key)/total('visible_pixels')
        outcome[prefix+'published'] = int(total('published'))
        outcome[prefix+'us'] = total('gpu_us')/total('published') if total('published') else None
        outcome[prefix+'bake_detail_us'] = (total('gpu_us')+1000*total('detail_ms'))/total('published') if total('published') else None
        outcome[prefix+'overflow'] = int(total('feedback_overflow'))
        outcome[prefix+'deficit'] = int(max(r['capacity_deficit'] for r in group))
        outcome[prefix+'worst_exact'] = min(r['exact_pixels']/r['visible_pixels'] for r in group if r['visible_pixels'])
    return outcome,rows
