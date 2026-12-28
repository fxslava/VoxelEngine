"""Run from the distribution integration directory under the ISOLITH adapter lock."""
import argparse
import csv
import json
import os
from pathlib import Path
import re
from w9_run import run
from w10_trace import load, summarize

SIZES=(65536,262144,524288,1048576)
RANGES=(60,120,240)
POSES={'eye':[-105.47,32.24,17,.22,3],'ridge':[-105.47,39,9,.65,12],
       'survey':[-105.47,50,-2,.42,22]}
PREFIX='ISOLITH_GRASS_'


def configuration(n,distance,real,expanded=False):
    # Keep the entire radius inside the camera's chunk window with room
    # for the camera's unsnapped offset. The clipped 2048 window has 44
    # complete rows. Use the same lattice spacing in both mask modes.
    half={65536:7,262144:15,524288:21,1048576:31}[n]
    density=(half*16/distance)**2
    options=dict(MODE=3, REAL=int(real), MAX_PATCHES=n,DISTANCE=distance,
                 DENSITY=round(density,7),BLADES0=24,BLADES1=8,BLADES2=3)
    if n==65536:
        options.update(POOL_MIB0=22.5,POOL_MIB1=11.25,POOL_MIB2=3.375)
    if expanded:
        options.update(POOL_MIB0=180,POOL_MIB1=112.5,POOL_MIB2=54)
    return options


def measure(directory,options,pose,shots):
    receipt=directory/'run.json'
    if not receipt.exists():
        for key in list(os.environ):
            if key.startswith(PREFIX): del os.environ[key]
        os.environ.update({PREFIX+k:str(v) for k,v in options.items()})
        os.environ.update(ISOLITH_EV='0',ISOLITH_VSYNC='0')
        if not run(Path('out/dev/src/editor').resolve(),directory,'assets/scenes/Mountain.scene',
                   120 if shots else 175,POSES[pose],shots=shots,trace=not shots):
            raise RuntimeError(directory)
    result=json.loads(receipt.read_text())
    if not result['ok'] or any(result['env'].get(PREFIX+k)!=str(v) for k,v in options.items()):
        raise RuntimeError(f'Mismatched run {directory}')
    log=(directory/'engine.log').read_text(encoding='utf-8')
    if 'syncInterval=0 presentFlags=0x200' not in log:
        raise RuntimeError('Check presentation flags')
    if shots:
        if not (directory/'frame-120.png').exists(): raise RuntimeError(directory)
        return
    rows=load(directory/'grass.csv')
    audit=summarize(rows,'grass')
    if audit['violations'] or audit['resident_patches']!=options['MAX_PATCHES']:
        raise RuntimeError(audit['violations'][:2])
    (directory/'audit.json').write_text(json.dumps(audit,indent=2))
    warm=[r for r in rows if r['frame']>=60]
    data=summarize(warm,'grass')
    work=data['workload']
    events=result['events']
    vram=list(map(int,re.findall(r'DXGI local (\d+) MiB',log)))
    rec=dict(name=directory.name,pose=pose,mask='Mountain' if options['REAL'] else 'Synthetic',
             resident=data['resident_patches'],distance=options['DISTANCE'],density=options['DENSITY'],
             visible=work['visible_patches']['p50'],rendered=work['rendered_patches']['p50'],
             blades=work['drawn_blades']['p50'],triangles=work['drawn_triangles']['p50'],
             missed_pct=round(100*(data['geometry_miss_ratio'] or 0),3),
             geometry_MiB=data['patch']['geometry_bytes']/1048576,
             process_local_peak_MiB=max(vram),process_local_final_MiB=vram[-1])
    for l in range(3):
        rec[f'slots{l}']=data['patch']['slots'][l]
        rec[f'used{l}']=data['counters'][f'resident{l}']['p50']
        rec[f'percent{l}']=round(work['geometry_utilization_by_lod'][l]['p50']*100,1)
    for k,label in [('GPU frame','gpu'),('Pass Grass_Render','grass'),('CPU total','cpu'),('CPU Present','present'),('Pass PageId_Feedback','pageid')]:
        for stat in ['median','p95']:
            rec[f'{label}_{stat}_ms']=round(events[k][stat],5)
    print(rec,flush=True)
    return rec


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--shots',action='store_true')
    parser.add_argument('--controls',action='store_true')
    a=parser.parse_args()
    out=a.out.resolve()
    out.mkdir(exist_ok=True,parents=True)
    records=[]
    if a.controls:
        # Keep lattice density constant while changing range. Isolate the
        # middle-pool budget separately from the other two partitions.
        for real in [True,False]:
            for d in RANGES:
                options=configuration(1048576,d,real)
                options['DENSITY']=4
                records.append(measure(out/f'fixed-{int(real)}-{d}',options,'survey',False))
            options=configuration(1048576,60,real)
            options.update(POOL_MIB1=63)
            records.append(measure(out/f'middle-{int(real)}',options,'ridge',False))
            options=configuration(65536,60,real)
            records.append(measure(out/f'small-{int(real)}',options,'survey',False))
            save(out,records)
        return
    for d in RANGES:
        for n in SIZES:
            for real in ([True] if a.shots else [True,False]):
                options=configuration(n,d,real)
                for pose in (['eye','ridge'] if a.shots else ['survey']):
                    label=f"{'real' if real else 'constant'}-{n}-{d}-{pose}"
                    row=measure(out/label,options,pose,a.shots)
                    if row: records.append(row)
                    if records: save(out,records)
    if not a.shots:
        for real in [False,True]:
            for adjust in [False,True]:
                options=configuration(1048576,60,real,adjust)
                row=measure(out/f"dense-{int(real)}-{int(adjust)}",options,'ridge',False)
                records.append(row)
                save(out,records)


def save(out,records):
    with (out/'measurements.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)


if __name__=='__main__':
    main()
