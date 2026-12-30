"""Wave 14.2 comparison runs. Invoke under the lease benchmark lock from integration.
Use matching diagnostic instrumentation on each private checkout.
"""
from pathlib import Path
import csv, ctypes as C, datetime, json, os, re, shutil, subprocess, sys, time, hashlib
from ctypes import wintypes as W
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path('research/rtx5070/validation').resolve()))
import route

slot=Path.cwd().parent
reports=slot/'reports'
refs={'14':slot/'workers/baseline','141':slot/'workers/before','142':slot/'integration'}
ridge='Reddish Granite / ridge'
eye=[-105.47,32.24,17,.22,3]
pose=[0,69.94,-30,.30,6]
site=[-105.47,30.30,17.1]
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def validate_inputs():
    hashes=[]
    for rev,tree in refs.items():
        home=tree/'out/dev/src/editor'
        manifest=json.loads((home/'inputs.json').read_text())
        rows={k:x['oid'] for k,x in manifest['assets'].items()}
        for line in (home/'assets.tsv').read_text().splitlines():
            k,v=line.split('\t')
            if k.endswith(('.vvc','.vvm','.vvf','.scene')) and ('Mountain' in k):
                rows[k]=sha(Path(v))
        rows['seed']=sha(home/'Mountain.grass.f32')
        hashes.append(rows)
    assert hashes[0]==hashes[1]==hashes[2]
    (reports/'matching-inputs.json').write_text(json.dumps(hashes[0],indent=2))

def shot(n,label):
    return dict(op='capture',atFrame=n,label=label)

def edits():
    def view(t,f,visible=True,**kw):
        return dict(op='fieldView',field=f,atFrame=t,isolate=True,section=False,visible=visible,**kw)
    def dab(t,f,c,r,v,**kw):
        return dict(op='fieldDab',atFrame=t,field=f,center=c,radius=r,value=v,**kw)
    a='Signal'; b='Ochre'
    yield shot(81,'clean')
    yield view(84,ridge)
    yield shot(116,'linked')
    yield view(118,'Mountain / Talus')
    yield shot(150,'talus')
    yield view(153,ridge)
    yield dab(156,ridge,site,9,[1,0,0,0],falloff=0)
    yield shot(170,'mask')
    yield view(171,ridge,False)
    yield shot(231,'lit-mask')
    yield dab(232,a,site,5,[.95,0,0,0],role=0,format=0)
    yield view(233,a)
    yield shot(260,'scalar')
    yield dab(261,b,site,5,[.95,.05,.01,1],role=2,format=2)
    yield view(262,b)
    yield shot(291,'color')
    yield dab(293,b,site,5,[1,0,0,1],erase=True,falloff=0)
    yield shot(324,'erase')
    yield view(326,ridge,False)
    yield shot(350,'lit')
    yield dict(op='voxel',atFrame=356,layer=1410,order=100,dabs=[dict(tool='subtract',radius=3,hardness=.8,strength=1,center=[site[0]+i,site[1],site[2]+3]) for i in range(-2,3)])
    yield shot(357,'release')
    for i in range(18):
        yield dict(op='teleport',eye=eye[:3])
    yield shot(378,'settled')

def logcopy(runtime,out):
    for name in ('engine.log','dx12-errors.log','dx12-session.log'):
        src=runtime/'logs'/name
        if src.exists():shutil.copyfile(src,out/name)
    return (out/'engine.log').read_text(encoding='utf-8-sig',errors='replace') if (out/'engine.log').exists() else ''

def events(out,start):
    cmd="""Get-WinEvent -FilterHashtable @{LogName='System','Application'; StartTime=[datetime]::Parse('%s')} -ErrorAction SilentlyContinue | Where-Object {$_.ProviderName -match 'Display|DxgKrnl|igfx|Intel.*Graphics' -or ($_.ProviderName -match 'Windows Error Reporting|Application Error' -and $_.Message -match 'LiveKernelEvent|EditorDx12')} | Select-Object TimeCreated,Id,ProviderName,Message |ConvertTo-Json"""%start
    r=subprocess.run(['pwsh','-NoProfile','-Command',cmd],capture_output=True)
    (out/'graphics-events.json').write_bytes(r.stdout or b'[]')
    if r.stderr:(out/'event-query.txt').write_bytes(r.stderr)

def start_env(home,out):
    env={k:v for k,v in os.environ.items() if not k.startswith('ISOLITH_')}
    prefs=out/'prefs'
    prefs.mkdir(parents=True,exist_ok=True)
    for k in ('LOCALAPPDATA','APPDATA','TEMP','TMP'): env[k]=str(prefs)
    env.update(ISOLITH_DRED='1',ISOLITH_ASSET_MAP=str(home/'assets.tsv'))
    for key,name in [('MATERIAL','materials'),('FIELD','fields'),('GRASS','grass'),('SECTION','section'),('MASK','mask'),('COLORMAP','colormap')]:
        env['ISOLITH_'+key+'_TRACE']=str(out/(name+'.csv'))
    return env

def case(rev,kind):
    home=refs[rev]/'out/dev/src/editor'
    out=reports/rev/kind
    if (out/'ok.json').is_file(): return
    out.mkdir(parents=True)
    start=datetime.datetime.now().isoformat()
    print(start,rev,kind,flush=True)
    env=start_env(home,out)
    scene='MountainCaves' if kind=='caves' else 'Mountain'
    cmd=[home/'EditorDx12.exe','--no-splash','--scene','assets/scenes/'+scene+'.scene']
    if kind=='clayRelease':kind='clay'
    if kind=='clayPrior':
        kind='clay'
        env['ISOLITH_GEO_EDIT_COVERAGE']='0'
    if kind=='editPrior':
        kind='edit'
        env['ISOLITH_MATERIAL_EDIT_COVERAGE']='0'
    live=kind.startswith('window')
    if not live:
        simple=kind in ('audit','flight','sequence','edit','clay','isolated','fixed','fieldUI','box','section')
        env.update(ISOLITH_PROFILE='integrated',ISOLITH_CAMERA_LIGHT='1',ISOLITH_PRESET='9',
                   ISOLITH_QUALITY='2',ISOLITH_EV='0',ISOLITH_VSYNC='0',ISOLITH_FIXED_REPLAY='1',
                   ISOLITH_GEO_EVAL=str(int(simple)),ISOLITH_GEO_GENERATOR='P14b',
                   ISOLITH_GEO_STRATEGY='CoverageFirst',ISOLITH_GEO_BUDGET_US='600',
                   ISOLITH_MATERIAL_COVERAGE='1',ISOLITH_MATERIAL_POOL_MIB='512',
                   ISOLITH_MATERIAL_FEEDBACK_SHIFT='3',ISOLITH_GRASS_MODE='0',
                   ISOLITH_GRASS_REAL='1',ISOLITH_VG_ALLOCATOR='2',ISOLITH_MESH_MIB='512')
        if kind in ('grass','combined','lod','auto','launch','caves'):
            env['ISOLITH_GRASS_MODE']='4' if kind=='lod' else '3'
            if kind in ('auto','launch','caves'):
                del env['ISOLITH_GRASS_MODE'],env['ISOLITH_GRASS_REAL']
            if kind=='combined':env['ISOLITH_GEO_MATCH']='combined'
        if kind=='launch' and rev in ('14','142'):env['ISOLITH_GEO_EVAL']='1'
        script=[]
        frames=100
        cam=eye
        size=(1280,720)
        if kind in ('audit','flight','sequence','fullSequence','fullFlight','launch','fixed'):
            pts=np.array(route.corrected_eyes()[23:],dtype='<f4')
            cam=[*pts[0].tolist(),.65,6]
            if kind=='audit':
                frames=42
                script=[dict(op='cameraAudit',label='sweep',atFrame=16,radii=[5.]*len(pts),eyes=pts.tolist())]
            else:
                checks=json.loads((reports/rev/'audit/clearance.json').read_text())
                if not all(row['clear'] for row in checks) or len(checks)!=len(pts):raise RuntimeError('clearance')
                frames=391
                env['ISOLITH_GEO_DISTANCE']='1'
                pts.tofile(out/'flight.bin')
                env.update(ISOLITH_GEO_FLIGHT=str(out/'flight.bin'),ISOLITH_AUDIT_SEQUENCE='1')
                if kind=='fullSequence':env['ISOLITH_GEO_HEATMAP']='90,120,165,240,330,341,360,375,380'
                if kind=='fixed':env.update(ISOLITH_GEO_BUDGET_US='0',ISOLITH_GEO_BATCH='566')
        if kind=='caves':cam=[468,32,-349,.8,30]
        if kind=='edit':
            frames=393
            script=list(edits())
        if kind=='clay':
            scene='Canyon'
            cmd[3]='assets/scenes/Canyon.scene'
            cam=[0,544,-28,.55,30]
            size=(960,540)
            frames=225
            cmd+=['--exercise-clay',4,10,'--sculpt-start',55,'--clay-cut']
            env['ISOLITH_AUDIT_SEQUENCE']='1'
        if kind in ('fieldUI','box','section'):
            frames=145
            env.update(ISOLITH_FIELDS_PANEL='1',ISOLITH_TRACE_INPUT='1')
            env['ISOLITH_BOX_INPUT_TRACE' if kind=='box' else 'ISOLITH_SECTION_INPUT_TRACE']=str(out/'input.csv')
            if kind=='fieldUI':
                layout=out/'fields.ini'
                layout.write_text('[Isolith][Workspace]\nPanels=01110110000000000000\nTerrainLayers=0\n')
                env.update(ISOLITH_WORKSPACE_INPUT='1',ISOLITH_GEO_FIELD_INPUT='1',ISOLITH_REPLAY_LAYOUT=str(layout))
            cmd+=['--initial-camera',*pose]
        else:
            cmd+=['--headless-size',*size,'--headless-camera',*cam[:3],'--headless-pitch',cam[3],'--headless-pivot',cam[4]]
        if script:
            (out/'actions.json').write_text(json.dumps(script))
            cmd+=['--terrain-script',out/'actions.json']
        cmd+=['--exit-after-frame',frames,'--profile-dump',out/'profile.csv']
        if kind not in ('audit','flight','fullFlight','launch','fixed'): cmd+=['--capture-dir',out]
    else:
        env['ISOLITH_AUDIT_SHOTS']=str(out)
        if kind!='windowStock':
            env.update(ISOLITH_PROFILE='integrated',ISOLITH_CAMERA_LIGHT='1',ISOLITH_GEO_DIRECT='1',
                       ISOLITH_VG_ALLOCATOR='2',ISOLITH_MESH_MIB='512')
            if kind.startswith('windowManual') or kind=='windowFull' or (kind=='windowLaunch' and rev=='141'):env['ISOLITH_GEO_EVAL']='0'
            if kind=='windowSimple':env['ISOLITH_GEO_EVAL']='1'
            if rev=='141' and kind in ('windowFull','windowReopen','windowStream'):
                # Following the reported manual blackouts on interval zero with tearing,
                # exercise the second, non-tearing presentation configuration.
                env['ISOLITH_TEARING']='0'
            if kind=='windowStream':
                env.update(ISOLITH_GEO_EVAL='0', ISOLITH_QUALITY='2', ISOLITH_EV='0')
        if kind.startswith('windowManualTrace'):
            env.update(ISOLITH_PRESENT_TRACE=str(out/'present.csv'), ISOLITH_VSYNC='0', ISOLITH_TEARING='1')
            shutil.copyfile(reports/'141'/'windowSimple'/'editorLayoutDx12.ini',home/'editorLayoutDx12.ini')
        if kind.startswith('windowPresent'):
            from w142_dwm import sample
            vsync,tearing=kind[-2:]
            assert vsync in ('0','1') and tearing in ('0','1')
            env.update(ISOLITH_GEO_EVAL='0',ISOLITH_VSYNC=vsync,ISOLITH_TEARING=tearing,
                       ISOLITH_PRESENT_TRACE=str(out/'present.csv'), ISOLITH_PRESENT_FLIGHT='1',
                       ISOLITH_GEO_FLIGHT=str(out/'flight.bin'),ISOLITH_AUDIT_SEQUENCE='1')
            cmd+=['--profile-dump',out/'profile.csv']
            shutil.copyfile(reports/rev/'flight/flight.bin',out/'flight.bin')
            shutil.copyfile(reports/'141'/'windowSimple'/'editorLayoutDx12.ini',home/'editorLayoutDx12.ini')
        if kind=='windowReopen':
            env['ISOLITH_GEO_EVAL']='0'
            old=reports/rev/'windowFull/prefs'
            shutil.copytree(old,out/'prefs',dirs_exist_ok=True)
            ini=old.parent/'maximized.ini'
            if ini.exists():shutil.copyfile(ini,home/'editorLayoutDx12.ini')
    cmd=list(map(str,cmd))
    receipt=dict(command=cmd,start=start,settings={k:v for k,v in env.items() if k.startswith('ISOLITH_')},
                 exe=sha(home/'EditorDx12.exe'),map=sha(home/'assets.tsv'))
    (out/'run.json').write_text(json.dumps(receipt,indent=2))
    try:
        with (out/'stdout.log').open('wb') as stream:
            info=None
            if kind=='windowReopen':
                info=subprocess.STARTUPINFO()
                info.dwFlags|=subprocess.STARTF_USESHOWWINDOW
                info.wShowWindow=3
            p=subprocess.Popen(cmd,cwd=home,env=env,stdout=stream,stderr=stream,startupinfo=info)
            if kind.startswith('windowPresent'):
                sample(p,out)
                result=p.wait()
            elif kind.startswith('windowManual'):
                print('manual process',p.pid,flush=True)
                (out/'pid.txt').write_text(str(p.pid))
                if kind.startswith('windowManualTrace'):
                    from w142_dwm import sample
                    import threading
                    sampler=threading.Thread(target=sample,args=(p,out,None),daemon=True)
                    sampler.start()
                    observe(p,out)
                    sampler.join()
                else:
                    observe(p,out)
                result=p.wait()
            else:
                if live: interact(p,out,kind)
                result=p.wait(timeout=310)
    finally:
        log=logcopy(home,out)
        if live or 'device removed' in log.lower() or p.returncode:
            events(out,start)
    if live and (home/'editorLayoutDx12.ini').exists():
        shutil.copyfile(home/'editorLayoutDx12.ini',out/'editorLayoutDx12.ini')
    if result or re.search(r'\[critical\]|\[error\]|device removed|ok=false',log,re.I) or 'DRED breadcrumbs and page faults enabled' not in log:
        raise RuntimeError(f'Inspect {out}, rc {result}')
    if not live and 'Frame limit reached' not in log:raise RuntimeError('short run')
    if kind=='audit':
        rows=[json.loads(line.split('[CameraAudit] sweep ')[1]) for line in log.splitlines() if '[CameraAudit] sweep ' in line]
        (out/'clearance.json').write_text(json.dumps(rows,indent=2))
        if len(rows)!=61 or not all(r['clear'] and r['down_m']>=5 and r['max_corner']<=127 for r in rows):
            raise RuntimeError('Invalid flight')
    if (out/'flight.bin').exists():
        rows=list(csv.DictReader((out/'flight.bin.csv').open()))
        assert len(rows)>=278
        a=np.array([[float(r[k]) for k in ('t','x','y','z','yaw')] for r in rows],dtype='<f4')
        path=reports/'reference.npy'
        if not path.exists():np.save(path,a)
        if not np.array_equal(a,np.load(path)):raise RuntimeError('Motion mismatch')
    labels=dict(re.findall(r'\[ModelCapture\] (\S+) frame (\d+)',log))
    (out/'ok.json').write_text(json.dumps(labels))
    print('PASS',rev,kind,flush=True)

def observe(proc,out):
    user=C.windll.user32
    user.SetProcessDPIAware()
    prev=None
    with (out/'manual-window.csv').open('w',buffering=1) as log:
        print("local_time,client_width,client_height,maximized,minimized",file=log)
        @C.WINFUNCTYPE(W.BOOL,W.HWND,W.LPARAM)
        def item(hwnd,_):
            nonlocal prev
            pid=W.DWORD()
            user.GetWindowThreadProcessId(hwnd,C.byref(pid))
            if proc.pid==pid.value and user.IsWindowVisible(hwnd):
                r=W.RECT()
                user.GetClientRect(hwnd,C.byref(r))
                state=r.right,r.bottom,int(bool(user.IsZoomed(hwnd))),int(bool(user.IsIconic(hwnd)))
                if prev!=state:
                    prev=state
                    print(datetime.datetime.now().isoformat(),*state,sep=',',file=log)
                    print('manual editor',state,flush=True)
            return True
        while proc.poll() is None:
            user.EnumWindows(item,0)
            time.sleep(.25)

def interact(proc,out,kind):
    user=C.windll.user32
    user.SetProcessDPIAware()
    w=None
    def wait_for(f,seconds=75):
        end=time.monotonic()+seconds
        while time.monotonic()<end and proc.poll() is None:
            ok=f()
            if ok:return ok
            time.sleep(.1)
        raise RuntimeError(f'{kind} window timeout or exit {proc.poll()}')
    def find():
        wins=[]
        @C.WINFUNCTYPE(W.BOOL,W.HWND,W.LPARAM)
        def item(hwnd,_):
            pid=W.DWORD()
            user.GetWindowThreadProcessId(hwnd,C.byref(pid))
            if proc.pid==pid.value and user.IsWindowVisible(hwnd):
                r=W.RECT()
                user.GetClientRect(hwnd,C.byref(r))
                if r.right>650 and r.bottom>400:wins.append(hwnd)
            return True
        user.EnumWindows(item,0)
        return wins[0] if wins else None
    w=wait_for(find)
    def post(msg,a=0,b=0):
        if not user.PostMessageW(w,msg,a,b):raise RuntimeError('Win32 delivery failed')
    def snap(i):
        rect=W.RECT()
        user.GetClientRect(w,C.byref(rect))
        with (out/'placement.csv').open('a') as f:
            f.write(f'{i},{rect.right},{rect.bottom},{int(bool(user.IsZoomed(w)))}\n')
        p=out/f'window-{i}.png.ui.png'
        (out/'next').write_text(str(i))
        (out/'next').replace(out/'request')
        def ready():
            try:
                with Image.open(p) as im:im.load()
                return True
            except (OSError,ValueError):return False
        wait_for(ready)
        print('window',kind,i,rect.right,rect.bottom,'zoom',bool(user.IsZoomed(w)),flush=True)
    if kind=='windowReopen':
        wait_for(lambda:user.IsZoomed(w))
    snap(0)
    if kind!='windowStream':time.sleep(3)
    snap(1)
    if kind in ('windowFull','windowSimple','windowStream'):
        post(0x112,0xf030)
        wait_for(lambda:user.IsZoomed(w))
        time.sleep(1)
        snap(2)
        time.sleep(2)
        snap(3)
        if kind=='windowFull':
            # Let the normal ImGui settings timer write the maximized dock.
            layout=refs[out.parent.name]/'out/dev/src/editor/editorLayoutDx12.ini'
            if layout.exists():shutil.copyfile(layout,out/'maximized.ini')
        post(0x112,0xf120)
        wait_for(lambda:not user.IsZoomed(w))
        time.sleep(1)
        snap(4)
        if kind=='windowStream':
            post(0x112,0xf020)
            wait_for(lambda:user.IsIconic(w))
            time.sleep(.8)
            post(0x112,0xf120)
            wait_for(lambda:not user.IsIconic(w))
            time.sleep(1)
            snap(5)
    if kind=='windowReopen':
        snap(3)
    if kind=='windowChoose':
        # Deliver clicks only to the client of the editor we started.
        command=out/'click'
        for i in range(2,20):
            if proc.poll() is not None:break
            wait_for(lambda:command.exists(),180)
            words=command.read_text(encoding="utf-8-sig").strip()
            command.unlink()
            if words=='close':break
            if words!='shot':
                x,y=map(int,words.split())
                pos=(y<<16)|x
                pt=W.POINT(x,y)
                user.ClientToScreen(w,C.byref(pt))
                user.SetForegroundWindow(w)
                if user.GetForegroundWindow()==w:
                    user.SetCursorPos(pt.x,pt.y)
                post(0x200,0,pos)
                time.sleep(.2)
                post(0x201,1,pos)
                time.sleep(.18)
                post(0x202,0,pos)
                time.sleep(.75)
            snap(i)
    post(0x10)
    try:proc.wait(timeout=6)
    except subprocess.TimeoutExpired:
        snap(9)
        raise RuntimeError(f'Check exit modal on {w}')

if __name__=='__main__':
    validate_inputs()
    for test in sys.argv[1:]:
        revisions,kind=test.split(':')
        for rev in revisions.split(','):
            case(rev,kind)

