"""Run from a resolved checkout inside isolith_slot.ps1 benchmark."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from cine_perf import parse_events

def run(runtime, out, scene, frames, pose, mode=0, script=None, save=None, shots=False,
        capacity=None, backend='dx12', trace=False, tolerance=1.0, no_feedback=False, section_input=False, size=(1280,720), save_frame=None, prefs=None):
    out.mkdir(parents=True)
    env = {k:v for k,v in os.environ.items() if not k.startswith('ISOLITH_')}
    prefs=prefs or out/'prefs'
    env.update(APPDATA=str(prefs), LOCALAPPDATA=str(prefs),
               ISOLITH_PRESET='9', ISOLITH_QUALITY='2', ISOLITH_CAMERA_LIGHT='1',
               ISOLITH_MASK_MODE=str(mode), ISOLITH_MASK_TOLERANCE=str(tolerance),
               ISOLITH_VSYNC=os.getenv('ISOLITH_VSYNC','0'), ISOLITH_FIXED_REPLAY='1')
    prefs.mkdir(exist_ok=True)
    env.update({k:v for k,v in os.environ.items() if k.startswith('ISOLITH_GEO_') or k in ('ISOLITH_DRED','ISOLITH_MATERIAL_COVERAGE','ISOLITH_MATERIAL_POLICY','ISOLITH_INDIRECTION_MIB')})
    if (runtime/'assets.tsv').exists():
        env['ISOLITH_ASSET_MAP']=str(runtime/'assets.tsv')
    if os.environ.get('ISOLITH_GRASS_MODE'):
        env.update({k:v for k,v in os.environ.items() if k.startswith('ISOLITH_GRASS_') or k=='ISOLITH_EV'})
        env.update(ISOLITH_GRASS_MODE=os.environ['ISOLITH_GRASS_MODE'],
                   ISOLITH_GRASS_REAL=os.getenv('ISOLITH_GRASS_REAL','0'),
                   ISOLITH_EV=os.getenv('ISOLITH_EV','0'))
        if trace:
            env['ISOLITH_GRASS_TRACE']=str(out/'grass.csv')
    if os.getenv('ISOLITH_GRASS_PIPELINE')=='1':
        env.update(ISOLITH_VG_TIMELINE=str(out/'timeline.csv'),ISOLITH_PIPELINE_STATS='1')
    for key in ('ISOLITH_SECTION_VISTA','ISOLITH_TURN_TEST','ISOLITH_COLORMAP_CAPACITY','ISOLITH_COLORMAP_SOFTWARE','ISOLITH_MATERIALS'):
        if os.getenv(key):
            env[key]=os.environ[key]
    for key in ('VIEW','MIB','POOL_MIB','CHUNK','WIDE','FEEDBACK_SHIFT','LOD','GAIN','SEED','FREEZE'):
        name='ISOLITH_MATERIAL_'+key
        if os.getenv(name):
            env[name]=os.environ[name]
    if os.getenv('ISOLITH_MATERIAL_DUMP')=='1':
        env['ISOLITH_MATERIAL_DUMP']=str(out/'material.bin')
    if trace:
        env['ISOLITH_MATERIAL_TRACE']=str(out/'materials.csv')
    if trace and os.getenv('ISOLITH_SECTION_TRACE'):
        env['ISOLITH_SECTION_TRACE']=str(out/'section.csv')
    if os.getenv('ISOLITH_MOUNTAIN_FIELDS'):
        env['ISOLITH_MOUNTAIN_FIELDS']=os.environ['ISOLITH_MOUNTAIN_FIELDS']
        if trace:
            env['ISOLITH_FIELD_TRACE']=str(out/'fields.csv')
    if capacity:
        env['ISOLITH_MASK_CAPACITY']=str(capacity)
    if trace:
        env['ISOLITH_COLORMAP_TRACE']=str(out/'colormap.csv')
        env['ISOLITH_MASK_TRACE']=str(out/'masks.csv')
    cmd=[runtime/'EditorApp.exe','--backend',backend,'--scene',scene,'--no-splash',
         '--profile-dump',out/'profile.csv','--headless-size',*size,'--exit-after-frame',frames,
         '--headless-camera',*pose[:3],'--headless-pitch',pose[3],'--headless-pivot',pose[4]]
    if section_input:
        env.update(ISOLITH_FIELDS_PANEL='1',ISOLITH_TRACE_INPUT='1',ISOLITH_SECTION_INPUT_TRACE=str(out/'input.csv'))
        if os.getenv('ISOLITH_COMPACT_WINDOW'):
            env['ISOLITH_COMPACT_WINDOW']='1'
        if section_input=='placer':
            env['ISOLITH_PLACER_INPUT']='1'
        if section_input=='brush':
            env['ISOLITH_BRUSH_INPUT']='1'
        if section_input in ('materials','reopen','stress'):
            # The normal launcher intentionally isolates inherited OS handles.
            # Run its DX12 child directly to collect validation stdout.
            if backend!='dx12':
                raise ValueError('Material replay requires DX12')
            cmd=[runtime/'EditorDx12.exe',*cmd[3:]]
            env['ISOLITH_REPLAY_LAYOUT']=str(prefs/'material.ini')
        if section_input=='stress':
            # This route drives draft gestures itself. The default section
            # replay would move the camera and clip the slope during edits.
            env.pop('ISOLITH_SECTION_INPUT_TRACE')
            env.update(ISOLITH_MATERIAL_EDITOR='1',ISOLITH_MATERIAL_STRESS=os.environ['ISOLITH_MATERIAL_STRESS'])
        if section_input=='reopen':
            env['ISOLITH_MATERIAL_RELOAD']='1'
        if section_input=='materials':
            env.update(ISOLITH_MATERIAL_EDITOR='1',ISOLITH_MATERIAL_DEMO='1')
        if section_input=='workspace':
            env['ISOLITH_WORKSPACE_INPUT']='1'
            if env.get('ISOLITH_GEO_FIELD_INPUT')=='1':
                # Give the first row an unobstructed target on startup. A new
                # dock can activate Sculpt Layers before the first frame.
                layout=prefs/'fields.ini'
                layout.write_text('[Isolith][Workspace]\nPanels=01110110000000000000\nTerrainLayers=0\n')
                env['ISOLITH_REPLAY_LAYOUT']=str(layout)
        if section_input=='box':
            env['ISOLITH_BOX_INPUT_TRACE']=env.pop('ISOLITH_SECTION_INPUT_TRACE')
        cmd=cmd[:cmd.index('--headless-size')]+['--exit-after-frame',frames,'--initial-camera',*pose]
    if no_feedback:
        cmd+=['--no-feedback']
    if shots:
        cmd+=['--capture-dir',out]
    if save:
        cmd+=['--save-after',save_frame or max(3,frames-4),'--save-scene',save]
    if script:
        (out/'actions.json').write_text(json.dumps(script,indent=2))
        cmd+=['--terrain-script',out/'actions.json']
    if os.getenv('ISOLITH_VALIDATE_DX12')=='1' and backend=='dx12':
        cmd+=['--debug-layer']
    cmd=list(map(str,cmd))
    receipt=dict(command=cmd,env={k:v for k,v in env.items() if k.startswith('ISOLITH_')},
                 exe=hashlib.sha256((runtime/('EditorDx12.exe' if backend=='dx12' else 'EditorCuda.exe')).read_bytes()).hexdigest())
    print('Running',out,flush=True)
    start=time.monotonic()
    with (out/'console.log').open('wb') as stream:
        rc=subprocess.run(cmd,cwd=runtime,env=env,stdout=stream,stderr=stream).returncode
    receipt.update(seconds=time.monotonic()-start,exitCode=rc)
    if (runtime/'logs/engine.log').is_file():
        shutil.copyfile(runtime/'logs/engine.log',out/'engine.log')
    log=(out/'engine.log').read_text(encoding='utf-8-sig',errors='replace') if (out/'engine.log').exists() else ''
    receipt['errors']=[s for s in log.splitlines() if any(err in s.lower() for err in
                        ('[error]', '[critical]', 'ok=false','failed to open','could not open','device removed'))]
    receipt['ok']=not rc and 'Frame limit reached' in log and not receipt['errors'] and (
        backend!='dx12' or 'DX12 Compute |' in log) and (not save or save.exists())
    if (out/'profile.csv.frames.csv').is_file():
        receipt['events']=parse_events(out/'profile.csv.frames.csv',min(50,frames//2))
    (out/'run.json').write_text(json.dumps(receipt,indent=2))
    print(receipt['ok'],rc,receipt['errors'][:2],receipt.get('events',{}).get('GPU frame'),flush=True)
    return receipt['ok']

def flight():
    return [dict(op='teleport',atFrame=start+i,eye=[-250+t*10,215,-290+t*4])
            for start,order in [(55,range(41)),(118,range(40,-1,-1)),(181,range(41))]
            for i,t in enumerate(order)]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--runtime',type=Path,default=Path('out/dev/src/editor'))
    parser.add_argument('--scene',default='Mountain')
    parser.add_argument('--backend',default='dx12')
    parser.add_argument('--mode',type=int,default=0)
    parser.add_argument('--frames',type=int,default=90)
    parser.add_argument('--pose',nargs=5,type=float,default=[-250,215,-290,.8,30])
    parser.add_argument('--tolerance',type=float,default=1.)
    parser.add_argument('--capacity',type=int)
    parser.add_argument('--script',type=Path)
    for flag in ('trace','shots','flight','roundtrip','no-feedback'):
        parser.add_argument('--'+flag,action='store_true')
    parser.add_argument('--raw-section',action='store_true',
                        help='Use unoccluded field sampling for the original Wave 11 pixel comparisons')
    a=parser.parse_args()
    runtime=a.runtime.resolve()
    ok=True
    for name in a.scene.split(','):
        scene=('tests/fixtures/wave4/'+name[8:] if name.startswith('fixture-') else 'assets/scenes/'+name)+'.scene'
        out=a.out.resolve()/name
        save=out/'saved.scene' if a.roundtrip else None
        script=flight() if a.flight else json.loads(a.script.read_text()) if a.script else None
        reopen_script=None
        if a.raw_section:
            reopen_script=[dict(op='fieldView',field='Mountain / formations',atFrame=13,
                                fieldOnly=True,isolate=True)]
            script=reopen_script+[{**action,'fieldOnly':True} if action['op']=='fieldView'
                                   and action.get('section',True) else action for action in (script or [])]
        passed=run(runtime,out,scene,a.frames,a.pose,a.mode,script,save,a.shots,a.capacity,a.backend,a.trace,a.tolerance,a.no_feedback)
        if save and save.exists():
            passed=run(runtime,out/'reopen',save,a.frames,a.pose,a.mode,script=reopen_script,shots=a.shots,backend=a.backend,no_feedback=a.no_feedback) and passed
        ok=ok and passed
    return 0 if ok else 1

if __name__=='__main__':
    raise SystemExit(main())

