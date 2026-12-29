"""Separate high-turnover reactive load on Mountain, real screen feedback only."""
import argparse
import csv
import gzip
import json
from pathlib import Path
import random

import numpy as np
from w9_run import run
from w121_replay import configure
from w121_metrics import times
from sweep import key_trace, HERE, NAMES, BUDGETS

DWELL=64
MOVE=48
END=DWELL+MOVE+5


def trajectory():
    # Match the four clamped L0 taps in tools/voxel_masks.py without loading albedo.
    terrain=json.loads(Path('out/dev/src/editor/inputs.json').read_text())['assets']['assets/mountain.r32']['source']
    raw=np.memmap(terrain,dtype='<f4',mode='r',shape=(8193,8193))
    low,high=float(raw.min()),float(raw.max())
    eyes=[]
    for i in range(MOVE+1):
        x,z=-576+i*24,400
        u,v=[2*round((k+1000)*2.048) for k in (x,z)]
        h=(float(raw[v-1:v+1,u-1:u+1].mean())-low)*300/(high-low)-50
        eyes.append([x,round(h+6,5),z])
    assert np.linalg.norm(np.diff(np.array(eyes),axis=0),axis=1).max()<31
    return [*eyes[0],1.15,3.2],[dict(op='teleport',atFrame=DWELL+i,eye=eye) for i,eye in enumerate(eyes[1:])]


def collect(root,name,budget,repeat,pose,actions):
    folder=root/'traverse'/f'{budget}-{name}-{repeat}'
    configure(HERE.parent/'uhd630',512,1,0 if budget==65536 else budget)
    if not (folder/'run.json').exists():
        assert run(root/'stream'/name,folder,'assets/scenes/Mountain.scene',END,pose,script=actions,trace=True)
    receipt=json.loads((folder/'run.json').read_text())
    assert receipt['ok'] and json.loads((folder/'actions.json').read_text())==actions
    log=(folder/'engine.log').read_text(encoding='utf-8-sig',errors='replace')
    assert all(x in log for x in ('RTX 5070','syncInterval=0 presentFlags=0x200','frameLimiter=none'))
    assert log.count('teleport ok=true')==MOVE
    gpu,elapsed,passes=times(folder)
    with (folder/'materials.csv').open() as f:
        rows=sorted(({k:float(v) if k=='gpu_us' else int(v) for k,v in row.items()} for row in csv.DictReader(f)),key=lambda r:r['frame'])
    assert len(rows)==END and all(r['budget']==budget for r in rows)
    key_trace(folder,rows)
    for r in rows[:-5]:
        i=r['frame']
        r.update(id=name,repeat=repeat,gpu_ms=gpu[i],gpu_end_ms=elapsed[i],
                 index_ms=passes[i].get('Material index publication',0),
                 detail_ms=passes[i].get('Geology gradients and AO',0))
    # Drop four steps to retire the old stationary feedback and initial transition.
    batch=rows[DWELL+4:DWELL+MOVE]
    def total(k):
        return sum(r[k] for r in batch)
    wall=elapsed[DWELL+MOVE]-elapsed[DWELL+4]
    summary=dict(id=name,budget=budget,repeat=repeat,frames=len(batch),wall_ms=wall,exe=receipt['exe'],
                 pps=1000*total('published')/wall,unique_pps=1000*total('first_publications')/wall,
                 useful_pps=1000*total('useful_published')/wall,
                 full_grants=sum(r['published']==budget for r in batch),overflow=total('feedback_overflow'),
                 feedback_frames=total('feedback_frames')/len(batch),
                 exact=total('exact_pixels')/total('visible_pixels'),
                 fallback=total('fallback_pixels')/total('visible_pixels'),
                 uncovered=total('uncovered_pixels')/total('visible_pixels'))
    for k in ('published','admitted','pending','repeated','evicted','request_keys','generated',
              'cpu_plan_us','gpu_us','cpu_publish_us','index_ms','detail_ms','gpu_ms'):
        summary[k]=total(k)/len(batch)
    for q in (50,95,99):
        summary[f'p{q}']=np.percentile([r['gpu_ms'] for r in batch],q)
    print(name,budget,repeat,summary['published'],summary['full_grants'],summary['pps'],flush=True)
    return summary,rows[:-5]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--pilot',action='store_true')
    args=parser.parse_args()
    pose,actions=trajectory()
    if args.pilot:
        collect(args.root,'P7a',65536,1,pose,actions)
        return
    rng=random.Random(50701)
    order=BUDGETS[:]
    rng.shuffle(order)
    summaries=[]
    with gzip.open(HERE/'traverse.csv.gz','wt',newline='') as f:
        for budget in order:
            names=NAMES[:]
            rng.shuffle(names)
            for repeat,shaders in enumerate((names,names[::-1]),1):
                for name in shaders:
                    summary,rows=collect(args.root,name,budget,repeat,pose,actions)
                    if not summaries:
                        writer=csv.DictWriter(f,rows[0].keys())
                        writer.writeheader()
                    writer.writerows(rows)
                    summaries.append(summary)
                    with (HERE/'traverse.csv').open('w',newline='') as g:
                        table=csv.DictWriter(g,summary.keys())
                        table.writeheader()
                        table.writerows(summaries)
    assert len(summaries)==24


if __name__=='__main__':
    main()
