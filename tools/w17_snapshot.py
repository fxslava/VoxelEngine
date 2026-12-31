"""Author and verify a private FullMountain scene in two native processes."""
import csv
import hashlib
import os
import re
import shutil
import subprocess
import time
from w17_vegetation import HOME, SLOT, prepare, read, write

GRAPH='assets/materials/FullMountain.isograph'


def run(scene,table,tile,out,save=None):
    out.mkdir()
    cfg=dict(ASSET_MAP=table,PROFILE='integrated',PRESET=9,QUALITY=2,EV=0,CAMERA_LIGHT=0,VSYNC=0,
             GEO_DIRECT=1,GEO_EVAL=0,VG_ALLOCATOR=2,MESH_MIB=512,FIXED_REPLAY=1,FIELD_CASE='D',
             GRASS_MODE=3,GRASS_VOXEL=1,GRASS_REAL=1,GRASS_REFINEMENT=1,
             DISTRIBUTIONS=HOME/'assets/distributions',VEGETATION_TILE=tile,
             MATERIAL_TRACE=out/'materials.csv',FIELD_TRACE=out/'fields.csv',MASK_TRACE=1)
    cmd=[HOME/'EditorDx12.exe','--no-splash','--scene',scene,'--headless-size',960,540,
         '--headless-camera',-99.4,35.9,14,'--headless-pitch',.56,'--headless-pivot',6]
    if save:
        cfg.update(COATING=1,COATING_GRAPH=GRAPH,FULL_MOUNTAIN=HOME/'assets/materials/FullMountain.bin')
        cmd+=['--save-after',1250,'--save-scene',save,'--exit-after-frame',1260]
    else:
        # Edits in this process stay in its private scratch space.
        field='Surface / primary'
        write(out/'actions.json',[
            dict(op='fieldView',field=field,isolate=True,section=False,atFrame=975),
            dict(op='fieldView',field=field,visible=False,atFrame=1025),
            dict(op='fieldDab',field=field,center=[-99.4,32.4,20],radius=1.25,
                 value=[1,.5,1,.5],strength=1,atFrame=1080),
            dict(op='fieldUndo',atFrame=1100),dict(op='fieldRedo',atFrame=1120),
            dict(op='voxel',dabs=[dict(tool='subtract',center=[-99.4,31.6,20],
                                        radius=2.8,strength=1,hardness=1)],atFrame=1140),
            dict(op='undo',atFrame=1210),dict(op='redo',atFrame=1240)])
        cmd+=['--terrain-script',out/'actions.json','--exit-after-frame',1340]
    env={k:v for k,v in os.environ.items() if not k.startswith('ISOLITH_')}
    env.update(APPDATA=str(out),LOCALAPPDATA=str(out),TMP=str(out),TEMP=str(out))
    env.update({'ISOLITH_'+k:str(v) for k,v in cfg.items()})
    print(out,flush=True)
    with (out/'console.log').open('wb') as f:
        result=subprocess.run(list(map(str,cmd)),cwd=HOME,env=env,stdout=f,stderr=f,timeout=600)
    shutil.copyfile(HOME/'logs/engine.log',out/'engine.log')
    result.check_returncode()
    log=(out/'engine.log').read_text(encoding='utf8',errors='replace')
    if 'Frame limit reached' not in log or re.search(r'\[error\]|\[critical\]|ok=false',log):
        raise RuntimeError(f'Check {out}/engine.log')
    if not save:
        assert 'Mountain fixture' not in log and GRAPH in log and '[Graph] ready' in log
        assert all('[FieldScript] '+op in log for op in ['fieldDab','fieldUndo','fieldRedo'])
        assert all(' '+op+' ok=true' in log for op in ['voxel','undo','redo'])
        with (out/'fields.csv').open() as f:
            assert max(int(r['resident']) for r in csv.DictReader(f))>0
        with (out/'materials.csv').open() as f:
            assert any(int(r['graph_active']) and int(r['refreshed']) for r in csv.DictReader(f)
                       if 1080<=int(r['frame'])<1100)


def main():
    assert read(SLOT.with_suffix('.lease.json'))['state'].lower()=='benchmarking'
    report=SLOT/'reports'/f'snapshot-{time.time_ns()}'
    report.mkdir()
    folder=SLOT/'vegetation/FullMountain'
    scene,table,tile=prepare('FullMountain',folder)
    target=folder/'FullMountain.scene'
    if not target.exists():
        run(scene,table,tile,report/'author',target)
    doc=read(target)
    stack=doc['proceduralMaterials']
    assert len(stack['surfaces'])==2 and stack['surfaceGraph']==GRAPH
    assert not any(c['enabled'] for c in stack['colors'])
    fields=target.with_suffix('.layers')/doc['voxelSnapshot']['id']/'fields.vvf'
    with fields.open('rb') as f:
        assert f.read(4)==b'VVF3'
    before=hashlib.sha256(target.read_bytes()).hexdigest()
    run(target,table,tile,report/'reopen')
    assert hashlib.sha256(target.read_bytes()).hexdigest()==before
    data=dict(scene=str(target),sha256=before,archiveBytes=fields.stat().st_size)
    write(report/'verified.json',data)
    print(data)


if __name__=='__main__':
    main()
