"""Cross-architecture paired timing statistics. Run with Python 3.11+ and NumPy."""
import csv
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
EVO = HERE.parent/'uhd630'/'evo'


def load_matrix(filename, names, n):
    with filename.open(newline='') as stream:
        samples = list(csv.DictReader(stream))
    data = {}
    for row in samples:
        round_id = int(row['round'])
        if round_id < 0:
            continue
        assert int(row['pages']) == n and not int(row['unstable_bytes'])
        group = data.setdefault(round_id,{})
        assert row['id'] not in group
        group[row['id']] = float(row['total_us'])
    assert set(data)==set(range(20)) and all(set(g)==set(names) for g in data.values())
    return np.array([[data[i][name] for name in names] for i in range(20)])


def order(values):
    return np.argsort(np.argsort(-values,kind='stable'))+1


def summarize():
    archive = json.loads((EVO/'registry.json').read_text())
    names = [e['id'] for e in archive]
    assert len(set(names)) == len(names) == 49 and names[0] == 'Ref'
    stats = []
    rng = np.random.default_rng(5070)
    for n in (128,512,2048,8192):
        intel = [e['metrics'][str(n)] for e in archive]
        it = np.array([m['total_us'] for m in intel])
        ir = np.array([m['speed'] for m in intel])
        raw = load_matrix(HERE/f'rtx-{n}.csv', names, n)
        times = np.median(raw,axis=0)
        ratios = raw[:,:1]/raw
        speed = np.median(ratios,axis=0)
        # Keep each shuffle and its reverse together. All IDs share the same draws.
        draw = rng.integers(10,size=(5000,10))
        bounds = np.array([np.percentile(np.median(v.reshape(10,2)[draw],axis=(1,2)),[2.5,97.5])
                           for v in ratios.T])
        i_rank, r_rank = order(ir),order(speed)
        for i,name in enumerate(names):
            stats.append(dict(id=name,pages=n,uhd_us=it[i],rtx_us=times[i],
                uhd_pps=round(n*1e6/it[i]),rtx_pps=round(n*1e6/times[i]),absolute_ratio=it[i]/times[i],
                uhd_paired=ir[i],rtx_paired=speed[i],rtx_lo=bounds[i,0],rtx_hi=bounds[i,1],
                uhd_rank=i_rank[i],rtx_rank=r_rank[i],rank_gain=i_rank[i]-r_rank[i],
                rtx_min_us=raw[:,i].min(),rtx_max_us=raw[:,i].max(),uhd_run=intel[i]['raw']))
        print(n, 'rank correlation', round(np.corrcoef(i_rank,r_rank)[0,1],4))
    with (HERE/'comparison.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,stats[0].keys())
        writer.writeheader()
        writer.writerows(stats)


if __name__=='__main__':
    summarize()
