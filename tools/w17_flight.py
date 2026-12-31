"""Native Mountain overview and six-second descent. Launch under the slot benchmark lock."""
import argparse
import csv
import hashlib
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

import imageio_ffmpeg
from PIL import Image
from w151_metrics import SCOPES, dist, timings
from w17_vegetation import HOME, SLOT, prepare, read, sky, write

SCOPES.update({'Deferred composition':'composition','Lighting_Pass':'lighting','Material_Residency':'material'})
START, FPS, SAMPLES = 2750, 30, 180
OVERVIEW = (0., 2130., -320., 1.45)
GROUND = (-99.4, 35.9, 14., .56)
LABELS = {'O':'original-replace', 'S':'scans', 'V':'scans-vista'}


def poses():
    # Fit all eight corners of Mountain (+/-1 km in XZ, -50..250 m in Y)
    # inside the 60 degree vertical frustum. Maximum forward depth is 2324 m.
    for i in range(SAMPLES):
        t = i/(SAMPLES-1)
        s = t*t*(3-2*t)
        distance = math.expm1(5.7*(1-s))/math.expm1(5.7)
        pitch = max(0., min(1., (t-.34)/.66))
        weights = [distance]*3 + [1-pitch*pitch*(3-2*pitch)]
        yield [b+(a-b)*w for a,b,w in zip(OVERVIEW,GROUND,weights)]


def actions(case):
    # TerrainScript executes one action per tick. Hold each pose for two
    # fixed ticks so capture consumes the second and never skips a pose.
    yield sky(1,14)
    for i,p in enumerate(poses()):
        f = START+2*i
        yield dict(op='teleport',eye=p[:3],pitch=p[3],yaw=0,atFrame=f)
        if case!='T':
            yield dict(op='capture',label=f'pose{i:03}',atFrame=f+1)
        if case in 'OS':
            break


def encode(images, target):
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [ffmpeg,'-v','error','-n','-f','image2pipe','-framerate',str(FPS),'-c:v','png',
           '-i','pipe:0','-an','-c:v','libx264','-threads','4','-crf','15','-pix_fmt','yuv420p',
           '-movflags','+faststart',str(target)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for image in images:
            proc.stdin.write(image.read_bytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('Flight encode failed')
    check = subprocess.check_output([ffmpeg,'-v','error','-xerror','-progress','pipe:1',
                                     '-i',str(target),'-f','null','-'],text=True)
    if f'frame={SAMPLES}' not in check.splitlines():
        raise RuntimeError('Incomplete flight decode')


def summarize(case,out,width):
    log = (out/'engine.log').read_text(encoding='utf8',errors='replace')
    if 'Frame limit reached' not in log or re.search(r'\[error\]|\[critical\]|ok=false',log):
        raise RuntimeError(f'Check {out}/engine.log')
    expected = list(actions(case))
    moves = re.findall(r'teleport ok=true frame (\d+) eye (\S+) (\S+) (\S+)',log)
    route = [(a['atFrame'],*a['eye']) for a in expected if a['op']=='teleport']
    if len(moves)!=len(route) or any(abs(float(x)-y)>.001 for a,b in zip(moves,route) for x,y in zip(a,b)):
        raise RuntimeError('Camera path differs from requested poses')
    shots = re.findall(r'\[ModelCapture\] (\S+) frame (\d+)',log)
    if shots!=[(a['label'],str(a['atFrame']+1)) for a in expected if a['op']=='capture']:
        raise RuntimeError('Unexpected capture timing')
    images = [out/f'frame-{n}.png' for _,n in shots]
    for image in images:
        with Image.open(image) as png:
            if png.size!=(width,width*9//16):
                raise RuntimeError(f'Unexpected dimensions in {image}')
            png.verify()
    with (out/'materials.csv').open() as f:
        rows = list(csv.DictReader(f))
    end = START + len(route)*2
    flight = [r for r in rows if START<int(r['frame'])<=end]
    if len(flight)!=end-START or any(bool(int(r['graph_active']))!=(case!='O') for r in flight):
        raise RuntimeError(f'Incomplete material trace or wrong graph state in {out}')
    result = dict(case=case,poses=len(route),size=[width,width*9//16],
                  adapter=re.search(r'\[DX12\] (.+?) vendor=',(out/'console.log').read_text(errors='replace'))[1])
    if case in 'VT':
        with (out/'grass.csv').open() as f:
            grass = [r for r in csv.DictReader(f) if START<int(r['frame'])<=end]
        result['peak_draws'] = {k:max(int(r[k]) for r in grass) for k in ('draw0','mesh0','billboards')}
        if not any(result['peak_draws'].values()):
            raise RuntimeError('No vegetation draws recorded')
    if case=='V':
        keys = ('generated','geological_pages','surface_pages','geology_skipped','sheet_pages',
                'vista_pages','vista_sheet_pages','surface_evaluations')
        for name,subset in [('warmup', [r for r in rows if int(r['frame'])<=START]), ('flight', flight)]:
            result[name] = {k:sum(int(r[k]) for r in subset) for k in keys}
        if len({hashlib.sha256(p.read_bytes()).digest() for p in images})<SAMPLES*.95:
            raise RuntimeError('Repeated native frames in flight')
        result.update(video='flight.mp4',fps=FPS,seconds=SAMPLES/FPS)
        encode(images,out.parent/result['video'])
    if case=='T':
        profiles = timings(out)
        frames = [profiles[i] for i in range(START,end)]
        if any('gpu' not in r or 'cpu' not in r for r in frames):
            raise RuntimeError('Flight CPU/GPU samples incomplete')
        result.update(frame_range=[START,end-1],statistics=['median','p95','p99','maximum'])
        result['ms'] = {k:dist([r[k] for r in frames if k in r]) for k in
                        ('cpu','gpu','scene','composition','lighting','material','vegetation') if any(k in r for r in frames)}
    else:
        result['aerial'] = LABELS[case]+'.png'
        shutil.copyfile(images[0],out.parent/result['aerial'])
    write(out/'metrics.json',result)
    print(result,flush=True)
    return result


def run(case,report,width):
    out = report/case
    scene,table,tile = prepare('FullMountain',out)
    doc = read(scene)
    color = doc['proceduralMaterials']['colors'][0]
    color.update(enabled=case=='O')
    if case=='O':
        # Reference only. Keep the full original pigment visible at sparse
        # aerial LOD taps on either side of the exterior.
        color.update(blend=3,chroma=1,luminance=1,reach=64.,falloff=.05)
    vista = case in 'VT'
    doc['virtualMaterial']['vegetation'] = vista
    write(scene,doc)
    cfg = dict(PROFILE='integrated',PRESET=9,QUALITY=2,EV=0,VSYNC=0,CAMERA_LIGHT=0,ASSET_MAP=table,
               GEO_DIRECT=1,GEO_EVAL=0,VG_ALLOCATOR=2,MESH_MIB=512,FIXED_REPLAY=1,REVIEW_FOV=60,
               GRASS_MODE=3 if vista else 0,GRASS_VOXEL=1,GRASS_REAL=1,GRASS_REFINEMENT=1,
               DISTRIBUTIONS=HOME/'assets/distributions',VEGETATION_TILE=tile,MATERIAL_TRACE=out/'materials.csv')
    if case!='O':
        cfg.update(COATING=1,SPATIAL_PAIRS=1,COATING_GRAPH='assets/materials/FullMountain.isograph',
                   MASK_TRACE=1,FIELD_CASE="D",FULL_MOUNTAIN=HOME/'assets/materials/FullMountain.bin',SURFACE_EXECUTION=1)
    if vista:
        cfg.update(GRASS_PROFILE=1,GRASS_TRACE=out/'grass.csv')
    if case=='V':
        cfg.update(BAKE_AUDIT=1)
    if case=='T':
        args = ['--profile-dump',out/'profile.csv']
    else:
        cfg.update(REVIEW_EXPORT=1,SCRIPT_CAPTURE_ONLY=1)
        args = ['--capture-dir',out]
    sequence = list(actions(case))
    write(out/'actions.json',sequence)
    cmd = list(map(str,[HOME/'EditorDx12.exe','--no-splash','--scene',scene,'--headless-size',width,width*9//16,
                        '--headless-camera',*OVERVIEW[:3],'--headless-pitch',OVERVIEW[3],'--headless-pivot',6,
                        '--exit-after-frame',sequence[-1]['atFrame']+24,'--terrain-script',out/'actions.json',*args]))
    env = {k:v for k,v in os.environ.items() if not k.startswith('ISOLITH_')}
    env.update(APPDATA=str(out),LOCALAPPDATA=str(out),TMP=str(out),TEMP=str(out))
    settings = {'ISOLITH_'+k:str(v) for k,v in cfg.items()}
    env.update(settings)
    write(out/'run.json',dict(command=cmd,settings=settings,exe=hashlib.sha256(Path(cmd[0]).read_bytes()).hexdigest()))
    print(out,flush=True)
    with (out/'console.log').open('wb') as f:
        process = subprocess.run(cmd,cwd=HOME,env=env,stdout=f,stderr=f,timeout=1200)
    shutil.copyfile(HOME/'logs/engine.log',out/'engine.log')
    process.check_returncode()
    return summarize(case,out,width)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cases',nargs='?',default='OSVT',help='O original, S scans, V Vista movie, T timing')
    parser.add_argument('--width',type=int,default=1440,help='16:9 image width in multiples of 32')
    args = parser.parse_args()
    if not args.cases or len(set(args.cases))!=len(args.cases) or not set(args.cases)<=set('OSVT'):
        parser.error('Choose distinct case letters from OSVT')
    if args.width<320 or args.width%32:
        parser.error('Width must be a multiple of 32 and at least 320')
    if read(SLOT.with_suffix('.lease.json'))['state'].lower()!='benchmarking':
        raise RuntimeError('Run under the slot benchmark lock')
    report = SLOT/'reports'/f'flight-{time.time_ns()}'
    report.mkdir(parents=True)
    index = dict(warmup=START,fov=60,overview=OVERVIEW,ground=GROUND,cases={})
    for case in args.cases:
        index['cases'][case] = run(case,report,args.width)
        write(report/'flight.json',index)
    if set(args.cases)>=set('OSV'):
        shutil.copyfile(Path(__file__).with_name('w17_aerial.html'),report/'Mountain.html')
