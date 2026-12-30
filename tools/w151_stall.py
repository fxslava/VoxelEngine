"""Run only from a private follow-up integration tree under the adapter lock.
Source is the held 15.1 evaluation. Each case uses new writable output paths.
"""
import hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path

root=Path.cwd()
out=root.parent/'reports'
source=Path(os.environ.get('W151_SOURCE',str(root.parent.parent/'S03'))).resolve()
origin=source/'reports/demos/excavate'
base=json.loads((origin/'run.json').read_text())
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def run(name):
    phase,version,mode,action,*other=name.split('-')
    folder=out/name
    prefs=folder/'prefs'
    prefs.mkdir(parents=True)
    tree={'142':root.parent/'workers/legacy','15':source/'workers/control',
          '151':source/'integration' if phase=='pre' else root}[version]
    home=tree/'out/dev/src/editor'
    exe=home/'EditorDx12.exe'
    original=source/'demos/Understory.scene'
    assert sha(original)==base['source'] and sha(origin/'actions.json')==base['actions']
    # Keep the same directory depth for the immutable relative W6 field.
    work=root.parent/('replay-'+name)
    work.mkdir()
    scene=work/'Understory.scene'
    doc=json.loads(original.read_text())
    if action=='views':
        rows=doc['proceduralMaterials']['distributions']
        for row in rows:
            if 'blades' in other:row['enabled']=row['uri']=='builtin://Grass'
            if 'models' in other:row['enabled']=row['uri']!='builtin://Grass'
            if 'fixed' in other and row['name']=='ShortGrass': row['slope']=[0,55]
            if 'normals' in other:
                row['enabled']=row['uri']=='builtin://Grass'
                row.update(slope=[0,180],weight=1.)
        scene.write_text(json.dumps(doc))
    elif version=='15' or 'common' in other:
        for layer in doc['proceduralMaterials']['distributions']:
            # The old reader rejects an entire stack with slopes above 90 degrees.
            layer['slope']=[min(90.,v) for v in layer['slope']]
        scene.write_text(json.dumps(doc))
    else: shutil.copyfile(original,scene)
    shutil.copyfile(original.with_suffix('.w6.json'),scene.with_suffix('.w6.json'))
    bindings=[]
    for line in (home/'assets.tsv').read_text(encoding='utf-8-sig').splitlines():
        k,v=line.split('\t')
        bindings.append(str(home/k)+'\t'+v)
    for path in original.with_suffix('.layers').rglob('*'):
        if path.is_file(): bindings.append(str(work/path.relative_to(original.parent))+'\t'+str(path))
    assets=folder/'assets.tsv'
    assets.write_text('\n'.join(bindings)+'\n')
    env={k:v for k,v in os.environ.items() if not k.startswith('ISOLITH_')}
    env.update(base['settings'])
    env.update({k:str(prefs) for k in ('APPDATA','LOCALAPPDATA','TMP','TEMP')})
    env['ISOLITH_ASSET_MAP']=str(assets)
    if 'retail' in other:
        env.pop('ISOLITH_GRASS_TRACE',None)
        env.pop('ISOLITH_GRASS_PROFILE',None)
    else:
        env['ISOLITH_GRASS_TRACE']=str(folder/'grass.csv')
    if 'normals' in other:env['ISOLITH_GRASS_MODE']='2'
    if 'tiny' in other:env['ISOLITH_GRASS_BRUSH_CUBES']='2'
    if mode=='off':env['ISOLITH_GRASS_MODE']='0'
    if version=='151' and mode=='off':env['ISOLITH_GRASS_VOXEL']='0'
    if 'light' not in other:
        for k,v in dict(VG_TIMELINE='timeline',VG_TRACE='geometry',MATERIAL_TRACE='materials',
                        SECTION_TRACE='section',RESOURCE_TRACE='resources',PAGE_TRACE='events',
                        RASTER_TRACE='raster',PRESENT_TRACE='present').items():
            env['ISOLITH_'+k]=str(folder/(v+'.csv'))
        env.update(ISOLITH_TRACE_INPUT='1',ISOLITH_CONTACT_TIMING='1')
    if action=='cache':
        env.update(ISOLITH_GRASS_COLD_FRAME='300',ISOLITH_GRASS_AUDIT='1')
    if 'contact' in other:env.update(ISOLITH_CONTACT='nested')
    if 'proof' in other:env.update(ISOLITH_DECISIONS='1',ISOLITH_PIPELINE_STATS='1')
    cmd=[exe,'--no-splash','--scene',scene,'--headless-size',1920,1080,'--initial-camera',*base['command'][10:15]]
    frames=350
    if action=='views':
        poses=json.loads((source/'demos/poses.json').read_text())
        script=folder/'actions.json'
        act=[]
        for i,key in enumerate(['lower','wall','ceiling']):
            x,y,z,pitch,_=poses[key]
            act.extend([dict(op='teleport',eye=[x,y,z],pitch=pitch,atFrame=25+i*55),
                        dict(op='capture',label=key,atFrame=75+i*55)])
        script.write_text(json.dumps(act,indent=2))
        cmd+=['--terrain-script',script]
        frames=194
    elif action=='drag':
        cmd+=['--exercise-clay',0,1.9,'--exercise-stroke','cut','--sculpt-start',150 if 'settled' in other else 70]
        frames=520 if 'settled' in other else 440
        if 'long' in other:frames=1650
    elif action!='idle':
        act=json.loads((origin/'actions.json').read_text())
        if action=='single':act=act[1:2]
        if action=='cache':
            frames=465
            center=[-113.5,36.7,18.]
            def ball(tool,at,radius):
                return dict(op='voxel',layer=1510,order=100,atFrame=at,dabs=[
                    dict(tool=tool,center=center,radius=radius,hardness=.93,strength=1)])
            if 'add' in other:act=[ball('add',70,1.85)]
            elif 'erase' in other:act=[ball('add',70,1.85),ball('subtract',165,3.)]
            elif 'csg' in other:act=[dict(op='primitive',shape='Sphere',name='Cache island',
                                          center=center,radius=1.85,blend=0,order=101,atFrame=70)]
            else:act=act[1:2]
        if action=='full':frames=260
        if action=='repeat':act=[dict(act[j],atFrame=f) for j,f in [(1,70),(3,150),(1,220)]]
        script=folder/'actions.json'
        script.write_text(json.dumps(act,indent=2))
        cmd+=['--terrain-script',script]
    cmd+=['--exit-after-frame',frames,'--profile-dump',folder/'profile.csv']
    if 'capture' in other:cmd+=['--capture-dir',folder]
    if 'nsys' in other:
        cmd=[os.environ['W151_NSYS'],'profile','--trace=dx12','--sample=none','--cpuctxsw=none','--dx12-gpu-workload=batch','--output='+str(folder/'capture'),*cmd]
    cmd=list(map(str,cmd))
    r=dict(command=cmd,exe=sha(exe),commit=subprocess.check_output(['git','-C',tree,'rev-parse','HEAD'],text=True).strip(),
           settings={k:v for k,v in env.items() if k.startswith('ISOLITH_')},original=sha(original),scene=sha(scene),start=time.time())
    def write(): (folder/'run.json').write_text(json.dumps(r,indent=2))
    write()
    print(name,'started',time.ctime(),flush=True)
    with (folder/'console.log').open('wb') as f:
        result=subprocess.run(cmd,cwd=home,env=env,stdout=f,stderr=f,timeout=180)
    for file in ('engine.log','dx12-session.log','dx12-errors.log'):
        if (home/'logs'/file).exists():shutil.copyfile(home/'logs'/file,folder/file)
    log=(folder/'engine.log').read_text(errors='replace')
    r.update(exit=result.returncode,end=time.time())
    write()
    for line in log.splitlines():
        if 'voxel ok' in line or '[error]' in line or '[critical]' in line: print(line,flush=True)
    if result.returncode or '[error]' in log or '[critical]' in log or 'Frame limit reached' not in log or 'ok=false' in log or not (folder/'profile.csv.frames.csv').exists():
        raise RuntimeError('Failed replay '+name)
    print('OK',name,time.ctime(),flush=True)

if __name__=='__main__':
    failed=[]
    for case in sys.argv[1:]:
        try:run(case)
        except Exception as e:
            print(case,e,flush=True)
            failed.append(case)
    if failed:sys.exit(str(failed))
