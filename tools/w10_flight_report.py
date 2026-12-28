"""Summarize the matched forward legs of the two uncapped flight routes."""
import argparse
import csv
import json
from pathlib import Path
import re
from collections import defaultdict
from cine_perf import stats, GPU


def flight(folder):
    receipt=json.loads((folder/'run.json').read_text())
    log=(folder/'engine.log').read_text(encoding='utf-8')
    route,config,cache=folder.parent.name.split('-')
    first=52 if cache=='cold' else 280
    if not receipt['ok'] or 'syncInterval=0 presentFlags=0x200' not in log:
        raise ValueError(f'Failed uncapped check in {folder}')
    commands=json.loads((folder/'actions.json').read_text())
    positions=[a['eye'] for a in commands if first<=a['atFrame']<first+109]
    if len(positions)!=109: raise ValueError(folder)
    samples=defaultdict(list)
    spans=defaultdict(list)
    with (folder/'profile.csv.frames.csv').open(encoding='utf-8-sig',newline='') as stream:
        for row in csv.DictReader(stream):
            frame=int(row['frame'])
            if not first<=frame<first+109: continue
            lane,scope=row['lane'],row['scope']
            if lane==GPU and row['depth']=='0':
                spans[frame].append((float(row['start_ms']),float(row['end_ms'])))
            key={(GPU,'Grass_Render'):'grass',(GPU,'PageId_Feedback'):'pageid',
                 (GPU,'Render_Voxel_Shells_And_Tiles'):'terrain',('CPU','Frame'):'cpu',
                 ('Render','Present'):'present'}.get((lane,scope))
            if key: samples[key].append(float(row['duration_ms']))
    samples['gpu']=[max(b for _,b in values)-min(a for a,_ in values) for values in spans.values()]
    data=dict(route=route,config=config,cache=cache,frames=len(spans),
              local_MiB=max(map(int,re.findall(r'DXGI local (\d+) MiB',log))))
    if config.startswith('off'):
        if 'grass' in samples: raise ValueError('Grass pass in control')
        samples['grass']=[0.]*109
    for name in ['cpu','present','gpu','grass','pageid','terrain']:
        if len(samples[name])!=109: raise ValueError((folder,name,len(samples[name])))
        result=stats(samples[name])
        for k in ['median','p95','peak']:
            data[name+'_'+k]=round(result[k],5)
    return data,positions


def benchmark(out):
    import os
    from w9_run import run
    from w10_flight import route

    runtime=Path('out/dev/src/editor').resolve()
    out.mkdir(parents=True)
    for key in list(os.environ):
        if key.startswith('ISOLITH_GRASS_'):
            del os.environ[key]
    os.environ.update(ISOLITH_EV='0',ISOLITH_GRASS_REAL='1',ISOLITH_VSYNC='0')
    for name in ['route','valley']:
        route(runtime,out/name,name=='valley')
    for config in ['off','on','million','off2']:
        dense=config=='million'
        os.environ.update(ISOLITH_GRASS_MODE='0' if config.startswith('off') else '3',
                          ISOLITH_GRASS_DENSITY='64' if dense else '17.361111',
                          ISOLITH_GRASS_MAX_PATCHES='1048576' if dense else '262144')
        for name,pitch in [('route',.65),('valley',.46)]:
            for cache,steps,frames in [('cold','outbound',165),('warm','path',393)]:
                folder=out/f'{name}-{config}-{cache}'/'Mountain'
                commands=json.loads((out/name/(steps+'.json')).read_text())
                if not run(runtime,folder,'assets/scenes/Mountain.scene',frames,
                           [-105.47,39,9,pitch,12],script=commands):
                    raise RuntimeError(folder)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--run',action='store_true',help='generate and run both routes in a fresh directory')
    args=parser.parse_args()
    if args.run:
        benchmark(args.folder.resolve())
    rows=[]
    paths={}
    for run in sorted(args.folder.glob('*/Mountain/run.json')):
        entry,poses=flight(run.parent)
        if paths.setdefault(entry['route'],poses)!=poses:
            raise ValueError(f'Camera mismatch in {run}')
        rows.append(entry)
    if len(rows)!=16: raise ValueError('Expected two routes, two legs and four configurations')
    with (args.folder/'flight.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    main()
