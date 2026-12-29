"""Run from the sparse checkout with tools on PYTHONPATH and the adapter lock held."""
import argparse
import csv
import gzip
import hashlib
import json
import os
import random
import shutil
from pathlib import Path
from w9_run import run

from w121_replay import configure
from reduce_editor import reduce_run

HERE = Path(__file__).resolve().parent
SOURCE = Path('out/dev/src/editor').resolve()
STILL = 224
MOVE = 36


def prepare(root, name):
    runtime = root/'runtime'/name
    if (root/name/'Rock.dxil').exists():
        raise ValueError('Split PSO is replay-only')
    if not runtime.exists():
        runtime.mkdir(parents=True)
        for pattern in ['assets.tsv','EditorApp.exe','EditorDx12.exe','*.dll','D3D12','shaders','assets']:
            for src in SOURCE.glob(pattern):
                if src.is_dir():
                    shutil.copytree(src,runtime/src.name)
                else:
                    shutil.copyfile(src,runtime/src.name)
        for src in (root/name).glob('geo*.hlsl*'):
            shutil.copyfile(src,runtime/'shaders'/src.name)
    assert (runtime/'EditorDx12.exe').read_bytes() == (SOURCE/'EditorDx12.exe').read_bytes()
    for src in (root/name).glob('geo*.hlsl*'):
        assert src.read_bytes() == (runtime/'shaders'/src.name).read_bytes()
    assert not list((runtime/'assets/scenes').glob('*.scene'))
    return runtime


def route(root, name, scene, mib, tpp, repeat, shots=False):
    key = f'{STILL}-{scene}-{mib}-{tpp:g}-{repeat}-{name}'
    directory = root/('shots' if shots else 'integrated')/key
    budget = 2048 if tpp == .5 else 4096
    configure(HERE.parent/'uhd630',mib,tpp,budget)
    os.environ['ISOLITH_VSYNC']='0'
    runtime = prepare(root, name)
    from validation import route as checked
    actions = checked.actions(STILL,False)
    end = STILL if shots else STILL+MOVE+5
    camera_sha256=checked.require_validated(root.parent,scene,checked.pose,[] if shots else actions,end,runtime=runtime)
    if not (directory/'run.json').is_file():
        if not run(runtime,directory,'assets/scenes/'+scene+'.scene',end,checked.pose,
                   script=None if shots else actions,trace=True,shots=shots):
            raise RuntimeError(directory)
    checked.verify_replay(directory,checked.pose,[] if shots else actions)
    receipt = json.loads((directory/'run.json').read_text())
    assert receipt['ok'] and receipt['exe']==hashlib.sha256((runtime/'EditorDx12.exe').read_bytes()).hexdigest()
    log = (directory/'engine.log').read_text(encoding='utf-8-sig',errors='replace')
    presentation = [l.split('[DX12]')[-1].strip() for l in log.splitlines() if 'syncInterval=' in l]
    assert presentation and all('syncInterval=0 presentFlags=0x200' in l and 'frameLimiter=none' in l for l in presentation), presentation
    assert 'RTX 5070' in log and 'Loaded four editable' in log, directory
    if shots:
        image=directory/f'frame-{end}.png'
        assert image.exists()
        return dict(id=name,scene=scene,path='visuals/'+key+'.png'),image
    config = dict(id=name,scene=scene,mib=mib,tpp=tpp,repeat=repeat,budget=budget,camera_sha256=camera_sha256)
    summary,rows = reduce_run(directory,config,STILL,MOVE)
    assert len(rows)==end and all(r['published']==r['generated']<=budget for r in rows)
    assert all(r['visible_pixels']==r['exact_pixels']+r['fallback_pixels']+r['uncovered_pixels'] for r in rows)
    summary.update(present=presentation[-1],exe=receipt['exe'])
    print(key,summary['exact_frame'],summary['exact_ms'],summary['flight_exact'],flush=True)
    return summary,rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('ids',nargs='+')
    parser.add_argument('--shots',action='store_true')
    parser.add_argument('--pilot',action='store_true')
    args=parser.parse_args()
    global SOURCE
    root=args.root.resolve()
    SOURCE=root.parent/'frozen-runtime'
    if sorted(args.ids)!=['P14b','P7a']:
        raise ValueError('This qualification uses only P7a and P14b')
    scenes=['Mountain','MountainCaves']
    if args.shots:
        items=[]
        (HERE/'visuals').mkdir(exist_ok=True)
        for scene in scenes:
            for name in args.ids:
                entry,image=route(root,name,scene,512,1,1,True)
                shutil.copyfile(image,HERE/entry['path'])
                items.append(entry)
        (HERE/'visuals.json').write_text(json.dumps(items,indent=2))
        return
    if args.pilot:
        route(root,args.ids[0],scenes[0],256,.5,1)
        return
    rng=random.Random(5070)
    cases=[(scene,mib,tpp) for scene in scenes for mib in [256,512] for tpp in [.5,1]]
    rng.shuffle(cases)
    summaries=[]
    with gzip.open(root/'per-frame.csv.gz','wt',newline='') as stream:
        for scene,mib,tpp in cases:
            ids=args.ids[:]
            rng.shuffle(ids)
            for repeat,order in enumerate([ids],1):
                for name in order:
                    summary,rows=route(root,name,scene,mib,tpp,repeat)
                    config={k:summary[k] for k in ['id','scene','mib','tpp','repeat']}
                    if not summaries:
                        writer=csv.DictWriter(stream,[*config,*rows[0]])
                        writer.writeheader()
                    writer.writerows({**config,**r} for r in rows)
                    summaries.append(summary)
                    with (root/'editor.csv').open('w',newline='') as f:
                        table=csv.DictWriter(f,summaries[0].keys())
                        table.writeheader()
                        table.writerows(summaries)
    for file in ['editor.csv','per-frame.csv.gz']:
        shutil.copyfile(root/file,HERE/file)


if __name__=='__main__':
    main()
