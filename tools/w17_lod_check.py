"""Check the LOD graph with a live editor and its retired GPU preview."""
import hashlib
import os
import subprocess
from graph_acceptance import Driver, MOUNTAIN
from w17_vegetation import HOME, SLOT, read, write


def probe(driver):
    state=driver.command('status')
    assert not state['dirty'] and not state['diagnostics'],state['diagnostics']
    for name,kind in [('Position','float3'),('Normal','float3'),('LOD','float'),
                      ('TexelSize','float'),('Coverage','float')]:
        assert state['registry']['Context.'+name]['outputs']=={'result':kind}
    for name in ['LOD.Fade','LOD.Scalar','LOD.Scales','LOD.MipFootprint','Material.Detail']:
        assert name in state['registry']
    driver.expected_view=['3','0']
    driver.command('view',geometry=3,channel=0)
    driver.frame('original')
    path='assets/materials/MountainLOD.isograph'
    opened=driver.command('open',path=path)
    assert opened['path']==path
    ref=driver.frame('preview',after='original',changed_key=True)
    previous='preview'
    for name,node,port,value in [
        ('fine','page','offset',-3.),('contrast','contrast','fine',1.36),
        ('normals','normalStrength','fine',.62),('height','layerContrast','fine',0.),
        ('scales','influences','fine',[.1,.8,.1]),('coarse','page','offset',3.)]:
        driver.command('set',id=node,port=port,value=value)
        driver.frame(name,after=previous,expected_key=ref['key'])
        previous=name
    driver.command('open',path=MOUNTAIN)
    driver.frame('control',after=previous,changed_key=True)
    driver.command('open',path=path)
    reopened=driver.frame('reopened',after='control',expected_key=ref['key'])
    assert ref['sha256']==reopened['sha256']


def main():
    assert read(SLOT.with_suffix('.lease.json'))['state'].lower()=='benchmarking'
    driver=Driver(HOME,27)
    out=driver.evidence
    print(out,flush=True)
    env={k:v for k,v in os.environ.items() if not k.startswith('ISOLITH_')}
    env.update(APPDATA=str(out),LOCALAPPDATA=str(out),TMP=str(out),TEMP=str(out))
    cfg=dict(ASSET_MAP=HOME/'assets.tsv',PROFILE='integrated',CAMERA_LIGHT=0,VG_ALLOCATOR=2,
             GEO_DIRECT=1,GRASS_MODE=0,VSYNC=0,FIXED_REPLAY=1,GRAPH_TEST=1,GRAPH_EDITOR=1)
    env.update({'ISOLITH_'+k:str(v) for k,v in cfg.items()})
    exe=HOME/'EditorDx12.exe'
    before=hashlib.sha256(exe.read_bytes()).hexdigest()
    cmd=[exe,'--no-splash','--scene','assets/scenes/Mountain.scene','--initial-camera',
         '-105.47','34.2','14','.5','7','--exit-after-frame','4800']
    with (out/'console.log').open('wb') as log:
        with subprocess.Popen(cmd,cwd=HOME,env=env,stdout=log,stderr=log) as process:
            probe(driver)
            assert process.wait(timeout=240)==0
    assert before==hashlib.sha256(exe.read_bytes()).hexdigest()
    driver.result.update(editor_sha256=before,passed=True,graph='assets/materials/MountainLOD.isograph')
    del driver.result['node']
    write(out/'result.json',driver.result)


if __name__=='__main__':
    main()
