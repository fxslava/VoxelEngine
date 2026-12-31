"""Run the real ImGui brush route under the slot benchmark lock."""
import csv
import os
import shutil
import subprocess
import time
from w17_vegetation import HOME,SLOT,read,write


def run(start=850):
    assert read(SLOT.with_suffix('.lease.json'))['state'].lower()=='benchmarking'
    out=SLOT/'reports'/f'lit-{time.time_ns()}'
    out.mkdir()
    layout=out/'workspace.ini'
    layout.write_text('[Isolith][Workspace]\nPanels=01110110000000000000\nTerrainLayers=0\n')
    env={k:v for k,v in os.environ.items() if not k.startswith('ISOLITH_')}
    env.update(APPDATA=str(out),LOCALAPPDATA=str(out),TMP=str(out),TEMP=str(out))
    cfg=dict(ASSET_MAP=HOME/'assets.tsv',PROFILE='integrated',CAMERA_LIGHT=0,VG_ALLOCATOR=2,
             GEO_DIRECT=1,GRASS_MODE=0,GEO_VEGETATION=0,VSYNC=0,FIXED_REPLAY=1,COATING=1,
             SECTION_INPUT_TRACE=out/'input.csv',SURFACE_PAINT_INPUT=1,SURFACE_PAINT_START=start,
             REPLAY_LAYOUT=layout,TRACE_INPUT=1,FIELDS_PANEL=1,MATERIAL_TRACE=out/'materials.csv',
             SURFACE_EXECUTION=7,BAKE_AUDIT=1,GEO_TEXELS=1)
    env.update({'ISOLITH_'+k:str(v) for k,v in cfg.items()})
    cmd=[HOME/'EditorDx12.exe','--no-splash','--scene','assets/scenes/Mountain.scene',
         '--initial-camera',-105.47,34.2,14,.5,7,'--exit-after-frame',start+240]
    print(out,flush=True)
    with (out/'console.log').open('wb') as f:
        result=subprocess.run(list(map(str,cmd)),cwd=HOME,env=env,stdout=f,stderr=f,timeout=360)
    shutil.copyfile(HOME/'logs/engine.log',out/'engine.log')
    result.check_returncode()
    return out


def verify(out):
    with (out/'input.csv').open() as f:
        frames={int(r['step']):r for r in csv.DictReader(f)}
    for n in (50,80,115,130,144,164,190,201,218,232):
        r=frames[n]
        print(n,*(r[k] for k in ('tool','target','assigned','view','visualization','display','operation','firstHash','secondHash')))
    for step in range(50,191):
        r=frames[step]
        assert (r['tool'],r['view'],r['visualization'],r['display'])==('1','0','0','0'),step
    for step,key in ((50,'second'),(164,'first')):
        r=frames[step]
        assert r['target']==r['assigned']==r[key]
        assert int(r['mask'])==1<<int(r['channel'])
    for key in ('radius','strength','falloff','spacing','operation'):
        assert frames[144][key]==frames[164][key],key
    assert frames[50]['operation']=='0' and frames[164]['operation']=='1'
    before,paint,erase,undo,redo,soil=[frames[i]['secondHash'] for i in (50,80,115,130,144,190)]
    assert paint!=before and paint!=erase and undo==paint and redo==erase==soil
    assert frames[50]['firstHash']==frames[164]['firstHash']!=frames[190]['firstHash']
    for step,expected in ((201,'113'),(218,'100'),(232,'013')):
        assert ''.join(frames[step][k] for k in ('tool','visualization','display'))==expected
    with (out/'materials.csv').open() as f:
        stats={int(r['frame']):r for r in csv.DictReader(f)}
    for a,b in ((55,70),(92,107),(170,187)):
        held=[stats[int(frames[i]['frame'])] for i in range(a,b+1) if frames[i]['left']=='1']
        assert held and all(int(r['graph_active']) for r in held),a
        for key in ('edit_regions','edit_jobs','visible_refreshed'):
            assert any(int(r[key]) for r in held),(a,key)
    return frames


if __name__=='__main__':
    verify(run())
