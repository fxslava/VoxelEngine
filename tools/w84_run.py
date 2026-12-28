"""Run only inside w84_bench.ps1's adapter lock. No distribution or scene copy."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from cine_perf import parse_events
from w84_load import launch
from vg821_run import scenario

runtime = Path('out/dev/src/editor').resolve()
routes = ['Still','Flight','Turn','Return','Entrance','CaveFlight','Height','Build']


def settings(key):
    terrain, pose, n, flags, script = scenario(key)
    if key in ('Still','Turn'):
        pose, n = [0,544,-28,.55,30], 126
    if key in ('Settling','Convergence'):
        terrain,pose,_,flags,script=scenario('Empty')
        n=480 if key=='Settling' else 960
        script.extend(dict(op='capture',atFrame=i-1,label=str(i))
                          for i in (170,200,260,350,410,478,480,600,720,840,958) if i<n)
    if key == 'Room':
        # Reuse the repository's controlled ceiling cut, thin shutter and undo
        # replay against the shared revision 288 snapshot.
        from cine_validate import ROOM, chamber
        terrain,pose,n,script='MountainCaves',ROOM,686,chamber()
    if key == 'Media':
        pose,n=[0,544,-28,.55,30],247
        # Diagnostic deltas only. Freeze simulation time separately for visuals.
        script=[dict(op='lighting',atFrame=48+i*24,stage=stage)
                for i,stage in enumerate([1,2,3,4,6,4,3,2])]
    if key == 'Sun':
        pose,n=[0,544,-28,.55,30],118
        script=[dict(op='lighting',atFrame=62+i,azimuth=35+2*i,elevation=48-.7*i)
                for i in range(32)]
    if key == 'Entrance':
        terrain, pose, n = 'MountainCaves', [468,32,-349,.80,30], 126
    if key == 'CaveFlight':
        n, script = 148, script[:41]
    if key == 'Flight':
        n, script = 134, script[:41]
    if key == 'Return':
        terrain, pose, n, flags, script = scenario('Flight')
    if key in ('Build','BuildControl'):
        terrain, pose, n, flags, script = scenario('Clay')
        n=210
        flags=['--exercise-clay','0','10','--sculpt-start','55'] if key=='Build' else []
    if key in ('HeightControl','ClayControl'):
        terrain, pose, n, _, _ = scenario(key[:-7])
        flags, script = [], []
    return terrain, pose, n, flags, script


def run(folder, key, profile, trace, shots, options):
    terrain, pose, n, flags, script = settings(key)
    folder.mkdir(parents=True)
    env = {k:v for k,v in os.environ.items() if not k.startswith('ISOLITH_')}
    env.update(APPDATA=str(folder/'prefs'),LOCALAPPDATA=str(folder/'prefs'),
               ISOLITH_PROFILE='integrated',ISOLITH_MESH_MIB='512',
               ISOLITH_VG_ALLOCATOR='2',ISOLITH_VERTEX_BYTES='24',
               ISOLITH_ASSET_MAP=str(runtime/'assets.tsv'))
    # Start each control and isolated experiment at the original Wave 8.3 settings.
    env.update(ISOLITH_CULL='0', ISOLITH_CAPTURE_REUSE='0', ISOLITH_PROBE_LOOKUP='0',
               ISOLITH_NEAR_FIRST='0', ISOLITH_W6_COALESCE='0', ISOLITH_W6_FILTER='0')
    if profile == 'Cinematic':
        env.update(ISOLITH_PRESET='9', ISOLITH_QUALITY='2')
    if key=='Room':
        env['ISOLITH_PRESET']='7'
    elif terrain == 'MountainCaves':
        env['ISOLITH_CAMERA_LIGHT']='1'
    if key == 'Turn':
        env['ISOLITH_TURN_TEST']='1'
    if trace != 'off':
        env.update(ISOLITH_VG_TRACE=str(folder/'compute.csv'),ISOLITH_VG_TIMELINE=str(folder/'timeline.csv'))
    if trace == 'full':
        env.update(ISOLITH_MATERIAL_TRACE=str(folder/'materials.csv'),
                   ISOLITH_PIPELINE_STATS='1',ISOLITH_RESOURCE_TRACE=str(folder/'resources.tsv'),
                   ISOLITH_RASTER_TRACE=str(folder/'lod.csv'),ISOLITH_PAGE_TRACE=str(folder/'events.csv'),
                   ISOLITH_DECISIONS='1',ISOLITH_TRACE_INPUT='1')
    env.update({'ISOLITH_'+k:v for k,v in options})
    cmd = [runtime/'EditorApp.exe','--backend','dx12','--scene','assets/scenes/'+terrain+'.scene',
           '--no-splash','--profile-dump',folder/'profile.csv','--headless-size',1280,720,
           '--exit-after-frame',n,'--headless-camera',*pose[:3],'--headless-pitch',pose[3],'--headless-pivot',pose[4],*flags]
    if key=='Height':
        env['ISOLITH_FIXED_REPLAY']='1'
    if shots:
        # A terrain script owns editor actions until its last event. Let the
        # built-in screenshot hooks run without interrupting sculpt replay.
        if not script and not flags:
            script=[dict(op='capture',atFrame=i,label=str(i)) for i in (85,86,87)]
        cmd+=['--capture-dir',folder]
        env['ISOLITH_DEPTH_CAPTURE']='1'
        env['ISOLITH_FIXED_REPLAY']='1'
    if script:
        (folder/'actions.json').write_text(json.dumps(script,indent=2))
        cmd+=['--terrain-script',folder/'actions.json']
    cmd=list(map(str,cmd))
    doc=json.loads((runtime/'inputs.json').read_text())
    scene='assets/scenes/'+terrain+'.scene'
    if (runtime/scene).exists() or (runtime/scene).with_suffix('.w6.json').exists():
        raise ValueError('Local scene or recipe would override benchmark')
    revision=json.loads(Path(doc['assets'][scene]['source']).read_text())['voxelSnapshot']['terrainRevision']
    assert revision == (288 if terrain=='MountainCaves' else 1)
    meta=dict(command=cmd,scene=terrain,terrainRevision=revision,profile=profile,
              env={k:v for k,v in env.items() if k.startswith('ISOLITH_')},
              trace=trace,revision=subprocess.check_output(['git','rev-parse','HEAD']).decode().strip(),
              sha256=hashlib.sha256((runtime/'EditorDx12.exe').read_bytes()).hexdigest())
    print('Starting',folder,flush=True)
    start=time.monotonic()
    with (folder/'console.log').open('wb') as f:
        rc=launch(cmd,runtime,env,f,meta)
    meta.update(seconds=time.monotonic()-start,code=rc)
    (folder/'run.json').write_text(json.dumps(meta,indent=2))
    shutil.copyfile(runtime/'logs/engine.log',folder/'engine.log')
    log=(folder/'engine.log').read_text(encoding='utf-8-sig',errors='replace')
    if rc or 'Frame limit reached' not in log or 'DX12 Compute |' not in log or any(
            x in log for x in ('[critical]','[error]','ok=false','device removed')):
        raise RuntimeError(f'Check {folder} exit {rc}')
    if key=='Room' and shots:
        for action in script:
            if action['op']=='lighting' and action.get('label'):
                if '[ModelCapture] '+action['label']+' frame ' not in log:
                    raise ValueError(f"Missing chamber event {action['label']}")
    perf=parse_events(folder/'profile.csv.frames.csv',32)
    (folder/'times.json').write_text(json.dumps(perf,indent=2))
    if key in ('Build','Height') and ('[SculptPreview]' not in log or
        (key=='Build' and 'tool=clay' not in log)):
        raise ValueError(f'No sculpt preview in {folder}')
    if key in ('Height','Build') and log.count('[SculptPreview]')!=110:
        raise ValueError(f'Incomplete sculpt replay in {folder}')
    print(key,trace,round(meta['seconds'],1),'profiler tail',
          {k:round(perf[k]['median'],2) for k in ('CPU total','GPU frame')},flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('output',type=Path)
    ap.add_argument('mode',choices=['off','time','full'])
    ap.add_argument('profile',choices=['Integrated','Cinematic'])
    ap.add_argument('cases',nargs='+',choices=routes+['HeightControl','BuildControl','Clay','ClayControl','Empty','Sun','Media','Room','Settling','Convergence'])
    ap.add_argument('--shots',action='store_true')
    ap.add_argument('--set',dest='settings',nargs=2,action='append',default=[])
    a=ap.parse_args()
    errors=[]
    for case in a.cases:
        try:
            run(a.output.resolve()/case,case,a.profile,a.mode,a.shots,a.settings)
        except Exception as e:
            errors.append(str(e))
            print(case,repr(e),flush=True)
    if errors:
        raise RuntimeError(errors)
