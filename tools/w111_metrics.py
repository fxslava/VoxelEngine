"""Summarize complete timeline intervals, including frames outside the profiler ring."""
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys
from cine_perf import stats


def rows(file):
    with file.open(encoding='utf-8-sig', newline='') as stream:
        yield from csv.DictReader(stream)


def measure(folder, start, stop):
    receipt = json.loads((folder/'run.json').read_text())
    if not receipt['ok']:
        raise ValueError(folder)
    metrics = defaultdict(lambda: defaultdict(float))
    graphics = defaultdict(dict)
    ticks, vista = {}, {}
    for row in rows(folder/'timeline.csv'):
        frame, lane, name = int(row['frame']), row['lane'], row['name']
        if not start <= frame < stop:
            continue
        a, b = int(row['begin_us']), int(row['end_us'])
        if name == 'Geometry tick':
            ticks[int(row['value'])] = frame
        elif name == 'Vista demand':
            vista[frame] = a
        elif name == 'Dependencies' and frame in vista:
            metrics['Vista markers'][frame] = (a-vista[frame])/1000
        if lane == 'GPU Graphics (D3D12)' and row['depth']=='0':
            graphics[frame][name]=(a,b)
        if name in ('PageId_Feedback', 'PageId_Feedback setup', 'Record PageID', 'Prepare PageID',
                    'Read PageID', 'Field sampling', 'Field publication', 'Section cap') or (
                    lane=='Main' and name=='Frame'):
            metrics[name][frame]+=(b-a)/1000
    for frame, passes in graphics.items():
        if {'Thumbnails','Scene','Editor UI'} <= passes.keys():
            metrics['GPU frame'][frame]=(max(b for a,b in passes.values())-
                                         min(a for a,b in passes.values()))/1000
    for frame, t in metrics['Prepare PageID'].items():
        metrics['PageID CPU'][frame]=t+metrics['Record PageID'].get(frame,0)
    result = dict(exe=receipt['exe'], interval=[start, stop],
                  ms={k:stats(list(v.values())) for k,v in metrics.items() if v})
    path = folder/'section.csv'
    if path.exists():
        trace=list(rows(path))
        series=[r for r in trace if int(r['tick']) in ticks]
        if not series:
            raise ValueError(f'No Vista samples in {folder}')
        result['ms']['Vista']=stats([float(r['vista_us'])/1000 for r in series])
        result['pages']={k:stats([int(r[k]) for r in series]) for k in (
            'roots','rejected_roots','rejected_children','requested','parents','missing_requests',
            'resident','visible','fallback','uncovered','feedback_ids','clipped_ids','invalid_ids')}
        result['totals']={k:sum(int(r[k]) for r in series)
                          for k in ('clipped_ids','invalid_ids','feedback_ids')}
        prev=next((r for r in trace if int(r['tick'])==int(series[0]['tick'])-1),series[0])
        for k in ('evictions_total','fills_total','refreshes_total'):
            result['totals'][k]=int(series[-1][k])-int(prev[k])
        result['last']=series[-1]
    return result


def summarize(root):
    data={}
    folders={p.parent.name:p.parent for p in root.glob('*/run.json')}
    for name in ('base','baseSection','baseSweep','baseCave'):
        folder=root/name/('MountainCaves' if name=='baseCave' else 'Mountain')
        if (folder/'run.json').is_file():
            folders[name]=folder
    for name,folder in sorted(folders.items()):
        if name in ('oblique','frontal','stroke','fly','reopen'):
            continue
        moving=name in ('sweep','caves','unculled','baseSweep')
        data[name]=measure(folder,55,127) if moving else measure(folder,50,123)
        if moving:
            data[name+' recovery']=measure(folder,128,172)
    return data


if __name__=='__main__':
    root=Path(sys.argv[1])
    data=summarize(root)
    (root/'metrics.json').write_text(json.dumps(data,indent=2))
    for k,v in data.items():
        print(k, {name:tuple(round(t[f],3) for f in ('median','p95','peak'))
                  for name,t in v['ms'].items() if name in ('GPU frame','Frame','PageId_Feedback',
                                                             'PageID CPU','Vista')}, v.get('totals',{}))
