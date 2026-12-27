"""Run from an ISOLITH adapter lease, using independent extracted packages."""
from pathlib import Path
import argparse, hashlib, json, os, re, shutil, subprocess, time
from lighting_replay import box
from mountain_gate import sample

POSES = {
    'Canyon': [0,544,-28,.10,30],
    'MountainCaves': [465,0,-340,-.22,12],
    'MountainVirtual': [92,260,-530,.29,40],
    'SplineGallery': [101,200,-468,.52,165]
}
ROOM = [92,162,-275,.08,12]
SUN = dict(azimuth=68,elevation=7,sunIntensity=6,temperature=4800,skyIntensity=.33,exposure=0)
LOOKS = ['Neutral Modeling','Clear Mountain Day','Golden Hour','Misty Canyon Morning',
         'Dramatic Sunset','Overcast Mountains','Atmospheric Underground','Cave Exploration',
         'Cinematic Landscape']


def light(frame, title=None, **kw):
    d=dict(op='lighting',atFrame=frame-1,**kw)
    if title: d['label']=title
    return d


def move(frame, xyz):
    return dict(op='teleport',atFrame=frame-1,eye=xyz)


def run(package, backend, out, scene, actions, stop, pose=None, preset=None,
        size=(1280,720), profile=False, debug=False, extra=(), launcher=None, stress=False):
    out=out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    package=package.resolve()
    pose=pose or POSES[scene]
    env={k:v for k,v in os.environ.items() if not k.startswith('ISOLITH_')}
    env.update(LOCALAPPDATA=str(out/'prefs'),APPDATA=str(out/'prefs'),ISOLITH_ADAPTIVE='1')
    if preset: env['ISOLITH_PRESET']=str(preset)
    if stress: env['ISOLITH_CINE_RESIZE_TEST']='1'
    cmd=[package/'EditorApp.exe','--backend',backend,'--scene',f'assets/scenes/{scene}.scene',
         '--headless-camera',*pose[:3],'--headless-pitch',pose[3],'--headless-pivot',pose[4]]
    if launcher: cmd=[os.environ['COMSPEC'],'/d','/c',launcher+'.cmd']
    cmd+=['--headless-size',*size,'--exit-after-frame',stop,'--no-splash',*extra]
    if actions:
        (out/'edit.json').write_text(json.dumps(actions,indent=2))
        cmd+=['--terrain-script',out/'edit.json']
    if debug: cmd+=['--debug-layer']
    if profile: cmd+=['--profile-dump',out/'profile.csv']
    else: cmd+=['--capture-dir',out]
    cmd=list(map(str,cmd))
    start=time.monotonic()
    with (out/'console.txt').open('wb') as f:
        proc=subprocess.run(cmd,cwd=package,env=env,stdout=f,stderr=f,timeout=420,
                            creationflags=subprocess.CREATE_NO_WINDOW)
    shutil.copyfile(package/'logs/engine.log',out/'engine.log')
    log=(out/'engine.log').read_text(encoding='utf8',errors='replace')
    proof='DX12 Compute |' if backend=='dx12' else 'CUDA Manager resources destroyed'
    frames={s:int(f) for s,f in re.findall(r'\[ModelCapture\] (.*?) frame (\d+)',log)}
    binary=package/('EditorDx12.exe' if backend=='dx12' else 'EditorCuda.exe')
    record=dict(command=cmd,scene=scene,backend=backend,pose=pose,preset=preset,frames=frames,
                seconds=round(time.monotonic()-start,2),code=proc.returncode,
                sha256=hashlib.sha256(binary.read_bytes()).hexdigest())
    (out/'run.json').write_text(json.dumps(record,indent=2))
    print(out,record['seconds'],proc.returncode,len(frames),flush=True)
    if proc.returncode or proof not in log or 'Frame limit reached' not in log or '[error]' in log or 'ok=false' in log:
        raise RuntimeError(f'Editor failed in {out}')
    if stress and log.count('[CineResize]')!=3: raise RuntimeError('Missing resize')
    if debug and 'debug layer enabled' not in log: raise RuntimeError('No D3D12 validation')
    if profile:
        if not (out/'profile.csv.frames.csv').is_file(): raise RuntimeError('Missing timing data')
    else:
        for a in actions:
            if 'label' in a and a['op']=='lighting':
                if not (out/f"frame-{frames[a['label']]}.png").is_file(): raise RuntimeError(a)
    return frames


def performance(root, dest, revision, backend):
    package=root/('DX12' if backend=='dx12' else 'Portable')
    for test in ['540','1080','1440','travel','editing']:
        out=dest/revision/backend/test
        if (out/'run.json').exists() and (out/'profile.csv.frames.csv').exists() and json.loads((out/'run.json').read_text())['code']==0:
            continue
        scene='Canyon'
        pose=POSES[scene]
        height=int(test) if test.isdigit() else 1080
        data=[light(14,**SUN)]
        if test=='travel':
            data+=[move(80+i,[i*1.1,544-i*.25,-28+i*1.65]) for i in range(120)]
        if test=='editing':
            scene='MountainCaves'
            pose=ROOM
            data=[light(14,elevation=90),dict(box('Room',[92,162,-266],[18,10,24]),atFrame=35)]
            for i in range(6):
                data+=[dict(box('Window'+str(i),[92,207,-259],[8,90,8]),atFrame=80+i*20),
                       dict(op='sceneUndo',atFrame=90+i*20)]
        if revision=='cinematic': data[0]['cine']=dict(autoExposure=True)
        data+=[light(207)]
        run(package,backend,out,scene,data,210,pose, (7 if test=='editing' else 4) if revision=='cinematic' else None,
            (height*16//9,height),profile=True)


def chamber():
    roof=[92,170,-259]
    return [
        light(14,preset=7,elevation=90,sunIntensity=5,skyIntensity=.25,updateBudget=512,
              cine=dict(fogDensity=.011,fogFalloff=.0001,volumeSteps=32,volumeStrength=1.65,
                        anisotropy=.28,autoExposure=True,brightenSpeed=1.6,maxEV=2)),
        sample('native rock',roof,245,atFrame=30),
        box('Excavate chamber',[92,162,-266],[18,10,24]),
        sample('eye',[92,162,-275],0,1),sample('closed roof',roof,245),
        light(140,'Sealed',cameraMode=0),light(141,cameraMode=3),
        light(157,'Lamp warming'),light(225,'Cave light'),light(226,cameraMode=2),
        light(243,'Flashlight'),light(245,cameraMode=0),
        dict(box('Ceiling opening',[92,207,-259],[5,90,7]),atFrame=261),
        sample('open roof',roof,0,1),
        light(268,'New opening'),light(316,'Eye adapting'),light(385,'Sun shaft'),
        light(386,'Direct',view=3),light(387,'Bounce',view=6,exposure=3),
        light(388,'Shaft only',view=0,diagnostic=6,exposure=0),
        light(389,diagnostic=0),
        dict(box('Thin shutter',[92,182,-259],[7,.75,9],False),atFrame=390),
        light(397,'Shutter',view=3),dict(op='sceneUndo',atFrame=397),light(400,view=0),
        dict(op='sceneUndo',atFrame=401),sample('roof after undo',roof,245),
        light(406,'Ceiling restored'),light(540,'Restored indirect',view=6,exposure=3),
        light(541,view=0,exposure=0),light(640,'Settled'),
        light(641,cameraMode=1),light(660,'Fill light'),light(661,cameraMode=0),
        dict(op='sceneUndo',atFrame=666)
    ]


STAGES=['Integrated Wave 8','GTAO','Atmosphere','Valley mist','Volumetric sunlight','HDR bloom','Automatic exposure','Cinematic']
DIAGS=['Raw scene','Depth','Geometric normals','Ambient occlusion','Fog transmittance','Volumetric scattering',
       'Bloom','Histogram','Material normals','Direct sunlight','Indirect illumination','Shadow factor','Final']

def review(pkg,b,out,case):
    if case=='compare':
        run(pkg,b,out/'baseline','Canyon',[light(14,**SUN),light(230,STAGES[0])],235)
    if case=='checks':
        a=[light(14,quality=0),light(32,quality=1),light(56,quality=2),light(79,quality=3),
           move(91,[0,600,-300]),move(104,[0,544,-28]),light(122,quality=2)]
        a+=[light(124+i,azimuth=i*15,elevation=3+i,stage=i%8) for i in range(24)]
        a+=[light(149,preset=4,exposure=3),light(152,exposure=-2),light(155,exposure=0),
            light(163,cine=dict(localFog=True,localCenter=[0,544,-28],windSpeed=3,thresholdFree=True)),
            light(174,cine=dict(localFog=False,windSpeed=0)),light(208,'Resting'),light(225,'Stable')]
        run(pkg,b,out/'stress','Canyon',a,232,preset=4,size=(960,540),debug=True,stress=True)
        for title,scene in [('CinematicCanyon','Canyon'),('MistyCanyon','Canyon'),
                            ('CinematicMountain','MountainVirtual'),('CinematicCaves','MountainCaves'),
                            ('CinematicSplines','SplineGallery'),('NeutralModeling','Canyon')]:
            run(pkg,b,out/title,scene,[],145,size=(960,540),launcher='Launch'+title)
        return
    if case!='tour': return
    data=[light(14,preset=4,stage=1)]
    for i in range(1,8):
        if i>1: data.append(light(240+(i-2)*80,stage=i))
        data.append(light(230+(i-1)*80,STAGES[i]))
    data += [light(730+i*3,title,view=0,diagnostic=i+1) for i,title in enumerate(DIAGS[:8])]
    data += [light(758+i*3,title,view=view,diagnostic=0,exposure=3 if view==6 else 0)
             for i,(title,view) in enumerate(zip(DIAGS[8:],[2,3,6,4,0]))]
    data += [light(780,preset=5),light(880,LOOKS[4])]
    run(pkg,b,out/'stages','Canyon',data,885,preset=4)
    for name,scene,presets in [('mountain','MountainVirtual',[2,3,6,9]),
                               ('splines','SplineGallery',[1,9]),
                               ('entrance','MountainCaves',[7,8])]:
        a=[]
        for i,k in enumerate(presets):
            a+=[light(15 if not i else 282+(i-1)*155,preset=k),light(275+i*155,LOOKS[k-1])]
        if name=='splines':
            a+=[light(448,'Contact',diagnostic=4),light(451,'Relief',diagnostic=3),
                light(452,preset=3,azimuth=254,elevation=28),light(580,'Grazing light')]
        run(pkg,b,out/name,scene,a,a[-1]['atFrame']+8,preset=presets[0])
    run(pkg,b,out/'room','MountainCaves',chamber(),686,ROOM,7)
    a=[light(14,preset=4),light(180,'Dawn')]
    for j in range(80):
        t=(j+1)/80
        a.append(move(182+j,[365+27*t,559-92*t*t,-570+218*t]))
    a.append(light(266,'Into the mist'))
    a+=[light(322,'Below the rim'),move(323,[401,452,-288]),light(460,'Valley floor')]
    run(pkg,b,out/'descent','Canyon',a,465,[365,559,-570,.105,30],4)
    a=[light(14,preset=8,cameraMode=0),light(190,'Entrance'),move(191,[-304.6875,-42.1875,-171.875]),
       light(210,'Into shadow'),light(345,'Underground'),light(346,cameraMode=3),
       light(360,'Adjusting'),light(450,'Exploring'),move(451,[465,0,-340]),
       light(463,'Emerging'),light(610,'Daylight'),
       light(611,cameraMode=0,sunIntensity=.12,skyIntensity=.014),
       light(615,'Dim entrance'),light(770,'Adapted'),
       light(771,sunIntensity=5,skyIntensity=.38),light(775,'Bright entrance'),
       light(895,'Recovered')]
    run(pkg,b,out/'travel','MountainCaves',a,900,preset=8)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('packages',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('case',choices=['baseline','cinematic','room','compare','tour','checks','scout'])
    parser.add_argument('--backends',nargs='+',default=['dx12','cuda'])
    args=parser.parse_args()
    for b in args.backends:
        pkg=args.packages/('DX12' if b=='dx12' else 'Portable')
        out=args.output/b
        if args.case in ('baseline','cinematic'):
            performance(args.packages,args.output,args.case,b)
        elif args.case=='room':
            run(pkg,b,out/'room','MountainCaves',chamber(),686,ROOM,7)
        elif args.case=='scout':
            a=[]
            for i,pos in enumerate([[-150,539,-230],[-180,523,-120],[-120,496,-70],
                                    [-195,476,-75],[-180,460,55],[-155,434,155]]):
                a.extend([move(20+i*80,pos),light(97+i*80,'Pose '+str(i))])
            run(pkg,b,out/'valley','Canyon',a,505,[0,550,-250,.15,30],4,(960,540))
            run(pkg,b,out/'peak','MountainVirtual',[light(240,'Peak')],250,preset=9,size=(960,540))
        else:
            review(pkg,b,out,args.case)


if __name__=='__main__': main()
