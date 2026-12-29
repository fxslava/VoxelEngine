"""Run a controlled, trace-enabled reactive streaming study under the adapter lock."""
import argparse
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
from itertools import product
import random
import shutil
import struct
import numpy as np
from w9_run import run
from w12_tiling import POSES
from w121_replay import configure
from w121_metrics import times

HERE=Path(__file__).resolve().parent
STILL=288
END=STILL+24+12+48+5
BUDGETS=[2048,4096,8192,16384,32768,65536]
NAMES=['P7a','P14b']
SCENES=['Mountain','MountainCaves']


def actions():
    x,y,z=POSES['Close'][:3]
    eyes=[[x+.14*(i+1),y,z+.045*i] for i in range(24)]
    eyes.extend([[-250+i*17,215,-290+i*11] for i in range(12)])
    x,y,z=eyes[-1]
    # Continue at 27 metres/frame, turning each 12 steps. Consecutive
    # two-frame displacements stay below the production camera cut.
    for dx,dz in [(27,0),(0,27),(-27,0),(0,-27)]:
        for i in range(12):
            x+=dx
            z+=dz
            eyes.append([x,y,z])
    return [dict(op='teleport',atFrame=STILL+i,eye=eye) for i,eye in enumerate(eyes)]


def launch(root,name,scene,budget,repeat):
    runtime=root/'stream'/name
    folder=root/'sweep'/f'{scene}-{budget}-{repeat}-{name}'
    exe=root/'instrument'/'EditorDx12.exe'
    if not runtime.exists():
        runtime.mkdir(parents=True)
        for pattern in ['assets.tsv','EditorApp.exe','*.dll','D3D12','shaders','assets']:
            for src in Path('out/dev/src/editor').glob(pattern):
                (shutil.copytree if src.is_dir() else shutil.copyfile)(src,runtime/src.name)
        shutil.copyfile(exe,runtime/exe.name)
        for src in (root/name).glob('geo*.hlsl*'):
            shutil.copyfile(src,runtime/'shaders'/src.name)
    assert (runtime/exe.name).read_bytes()==exe.read_bytes()
    assert not list((runtime/'assets/scenes').glob('*.scene'))
    for src in (root/name).glob('geo*.hlsl*'):
        assert src.read_bytes()==(runtime/'shaders'/src.name).read_bytes()
    configure(HERE.parent/'uhd630',512,1,0 if budget==65536 else budget)
    os.environ['ISOLITH_VSYNC']='0'
    if not (folder/'run.json').exists():
        if not run(runtime,folder,'assets/scenes/'+scene+'.scene',END,POSES['Close'],
                   script=actions(),trace=True):
            raise RuntimeError(folder)
    return folder


def key_trace(folder,rows):
    # Log just the 16-byte key, hash and count repeats offline, off the timed path.
    seen=set()
    with (folder/'materials.csv.keys').open('rb') as binary:
        for i,r in enumerate(rows,1):
            frame,count,demand,read,record,index,detail=struct.unpack('<7I',binary.read(28))
            assert frame==i==r['frame'] and count==r['published']==r['generated']
            keys=binary.read(16*count)
            distinct={keys[p:p+16] for p in range(0,len(keys),16)}
            assert len(distinct)==count
            repeats=len(seen.intersection(distinct))
            seen.update(distinct)
            r.update(repeated=repeats,first_publications=count-repeats,accepted_keys=demand,
                     cpu_read_us=read,cpu_record_bake_us=record,cpu_publish_us=index,cpu_detail_us=detail)
        assert not binary.read(1)


def inspect(folder,config):
    receipt=json.loads((folder/'run.json').read_text())
    log=(folder/'engine.log').read_text(encoding='utf-8-sig',errors='replace')
    assert receipt['ok'] and 'RTX 5070' in log and 'Loaded four editable' in log
    assert 'syncInterval=0 presentFlags=0x200' in log and 'frameLimiter=none' in log
    assert log.count('teleport ok=true')==84 and json.loads((folder/'actions.json').read_text())==actions()
    assert [receipt['env']['ISOLITH_'+k] for k in ('GEO_TILING','GEO_TEXELS','GEO_REFINEMENT','MATERIAL_POOL_MIB','GEO_RETAIN')]==['8','1','5','512','1']
    with (folder/'materials.csv').open() as f:
        rows=sorted(({k:float(v) if k=='gpu_us' else int(v) for k,v in row.items()} for row in csv.DictReader(f)),key=lambda r:r['frame'])
    assert len(rows)==END and all(r['budget']==config['budget'] for r in rows),folder
    key_trace(folder,rows)
    gpu,elapsed,passes=times(folder)
    scopes={}
    with (folder/'profile.csv.frames.csv').open() as f:
        for e in csv.DictReader(f):
            if e['lane']=='GPU Graphics (D3D12)' and e['scope'] in ['Material feedback','Material decode','Material index publication']:
                scopes[int(e['frame'])+1,e['scope']]=float(e['end_ms'])
    for row in rows[:-5]:
        i=row['frame']
        assert row['requested']==row['hits']+row['generated']+row['pending']
        assert row['published']<=row['admitted']<=row['budget']
        assert row['visible_pixels']==row['exact_pixels']+row['fallback_pixels']+row['uncovered_pixels']
        row.update(gpu_ms=gpu[i],gpu_end_ms=elapsed[i],
                   index_ms=passes[i].get('Material index publication',0),
                   gather_ms=passes[i].get('Material feedback',0),
                   detail_ms=passes[i].get('Geology gradients and AO',0),
                   coverage_ms=passes[i].get('Material pixel coverage',0),
                   bake_to_index_ms=(scopes[i,'Material index publication']-scopes[i,'Material decode']) if row['published'] else None)
    # Scope times are relative to the CPU origin of their own frame.
    starts={1:0.}
    with (folder/'profile.csv.frames.csv').open() as f:
        durations={int(e['frame'])+1:float(e['duration_ms']) for e in csv.DictReader(f)
                   if e['lane']=='CPU' and e['scope']=='Frame'}
    for r in rows[:-5]:
        i=r['frame']
        starts[i+1]=starts[i]+durations[i]
        source=i-r['feedback_frames']
        r['feedback_to_index_ms']=(starts[i]+scopes[i,'Material index publication']-
            starts[source]-scopes[source,'Material feedback']) if r['feedback_frames'] and r['direct_published'] else None
    last=max((i for i,r in enumerate(rows[:STILL],1) if not r['visible_pixels'] or r['exact_pixels']!=r['visible_pixels']),default=0)
    full=last+1 if last<STILL else None
    result=dict(config,exact_frame=full,exact_ms=elapsed[full] if full else None,peak_published=max(r['published'] for r in rows[:-5]),
                exe=receipt['exe'],keys_sha256=hashlib.sha256((folder/'materials.csv.keys').read_bytes()).hexdigest())
    for phase,lo,hi in [('fill',0,STILL),('near',STILL,STILL+24),('flight',STILL+24,STILL+36),('stress',STILL+36,END-5)]:
        group=rows[lo:hi]
        def total(key):
            return sum(r[key] for r in group)
        p=phase+'_'
        wall=elapsed[hi]-elapsed.get(lo,0)
        assert wall>0
        for r in group:
            r['phase']=phase
        for q,value in zip((50,95,99),np.percentile([r['gpu_ms'] for r in group],(50,95,99))):
            result[p+'p'+str(q)]=value
        for part,key in [('exact','exact_pixels'),('fallback','fallback_pixels'),('missing','uncovered_pixels')]:
            result[p+part]=total(key)/total('visible_pixels')
        for key in ('request_keys','requested','pending','admitted','generated','published','evicted','repeated',
                    'retained_pending','useful_published','index_ms','detail_ms','gather_ms','cpu_publish_us'):
            result[p+key]=total(key)/len(group)
        result[p+'plan_ms']=total('cpu_plan_us')/len(group)/1000
        result[p+'bake_ms']=total('gpu_us')/len(group)/1000
        result[p+'uncovered_pixels']=total('uncovered_pixels')
        result[p+'feedback_frames']=total('feedback_frames')/max(1,sum(r['feedback_frames']>0 for r in group))
        result[p+'direct_frames']=total('latency_sum_frames')/max(1,total('direct_published'))
        result[p+'repeat']=total('repeated')/total('published') if total('published') else None
        result[p+'pps']=1000*total('published')/wall
        result[p+'useful_pps']=1000*total('useful_published')/wall
        result[p+'wall_ms']=wall
        result[p+'full_grants']=sum(r['published']==config['budget'] for r in group)
    print(config,full,result['exact_ms'],result['stress_published'],result['stress_pps'],flush=True)
    return result,rows[:-5]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--pilot',action='store_true')
    args=parser.parse_args()
    root=args.root.resolve()
    cases=list(product(SCENES,BUDGETS))
    rng=random.Random(5070)
    rng.shuffle(cases)
    if args.pilot:
        cases=[('Mountain',65536)]
    summaries=[]
    with gzip.open(root/('pilot.csv.gz' if args.pilot else 'pipeline.csv.gz'),'wt',newline='') as f:
        for scene,budget in cases:
            names=NAMES[:]
            rng.shuffle(names)
            for repeat,order in enumerate([names,names[::-1]],1):
                for name in order:
                    config=dict(scene=scene,budget=budget,id=name,repeat=repeat)
                    folder=launch(root,name,scene,budget,repeat)
                    summary,rows=inspect(folder,config)
                    if not summaries:
                        writer=csv.DictWriter(f,[*config,*(k for k in rows[0] if k!='budget')])
                        writer.writeheader()
                    writer.writerows({**config,**r} for r in rows)
                    summaries.append(summary)
                    with (root/'sweep.csv').open('w',newline='') as out:
                        table=csv.DictWriter(out,summaries[0].keys())
                        table.writeheader()
                        table.writerows(summaries)
                    if args.pilot:
                        return
    assert len(summaries)==48 and len({r['exe'] for r in summaries})==1
    for filename in ['pipeline.csv.gz','sweep.csv']:
        shutil.copyfile(root/filename,HERE/filename)


if __name__=='__main__':
    main()
