"""Use the standard Mountain launcher without requesting a coating or a graph."""
import csv
import os
import subprocess
import time
import shutil
import sys
from pathlib import Path
from w17_vegetation import HOME,SLOT,read,write


def run():
    assert read(SLOT.with_suffix('.lease.json'))['state'].lower()=='benchmarking'
    out=SLOT/'reports'/f'stages-{time.time_ns()}'
    out.mkdir()
    print(out,flush=True)
    env={k:v for k,v in os.environ.items() if not k.startswith('ISOLITH_')}
    env.update(ISOLITH_BAKE_AUDIT='1',ISOLITH_MATERIAL_TRACE=str(out/'materials.csv'),
               ISOLITH_FIXED_REPLAY='1',ISOLITH_VSYNC='0')
    steps=[('default',0,True,True,True),('rock',4700,True,False,False),
           ('coating',5250,False,True,False),('vista',5800,False,False,True),
           ('combined',6350,True,True,True)]
    write(out/'actions.json',[dict(op='geology',atFrame=t,geologicalBase=g,surfaceMaterials=s,vegetation=v)
                             for _,t,g,s,v in steps[1:]])
    cmd=[str(HOME/'LaunchMountain.cmd'),'--no-splash','--headless-size','960','540','--headless-camera',
         '-99.4','35.9','14','--headless-pitch','.95','--headless-pivot','6',
         '--terrain-script',str(out/'actions.json'),'--exit-after-frame','6950']
    with (out/'console.log').open('wb') as log:
        subprocess.run(cmd,cwd=HOME,env=env,stdout=log,stderr=log,timeout=380,check=True)
    # EditorApp launches the DX12 child with a separate console.
    shutil.copyfile(HOME/'logs/engine.log',out/'engine.log')
    verify(out)


def verify(out):
    steps=[('default',0,True,True,True)]+[
        (name,op['atFrame'],op['geologicalBase'],op['surfaceMaterials'],op['vegetation'])
        for name,op in zip(('rock','coating','vista','combined'),read(out/'actions.json'),strict=True)]
    text=(out/'engine.log').read_text(errors='replace')
    assert 'Frame limit reached' in text and 'ok=false' not in text
    assert 'surfaceMaterials=true' in text and 'graph assets/materials/MountainLOD.isograph' in text
    with (out/'materials.csv').open() as f:
        rows=list(csv.DictReader(f))
    results={}
    for i,(name,t,g,s,v) in enumerate(steps):
        end=steps[i+1][1] if i+1<len(steps) else 6950
        window=[r for r in rows if t+2<int(r['frame'])<end]
        last=window[-1]
        data={k:sum(int(r[k]) for r in window) for k in ['generated','geological_pages','surface_pages','vista_pages']}
        data.update({k:int(last[k]) for k in ['graph_active','surface_mask_bytes','pending','uncovered_pixels']})
        print(name,data,flush=True)
        results[name]=data
        assert bool(data['graph_active'])==bool(data['surface_mask_bytes'])==s
        assert bool(data['surface_pages'])==s and bool(data['geological_pages'])==g
        assert bool(data['vista_pages'])==v
        assert not data['uncovered_pixels'] and not data['pending']
    write(out/'stages.json',results)


if __name__=='__main__':
    verify(Path(sys.argv[1])) if len(sys.argv)>1 else run()
