"""Run the paired edit replay from integration under the slot adapter lock."""
import argparse
import csv
import json
import os
from pathlib import Path
import re
from w9_run import run
from w13_pages import RIDGE, EYE, SITE


def actions():
    x,y,z = SITE
    for i in range(10):
        yield dict(op='fieldDab', atFrame=100+i, field=RIDGE, radius=10,
                   center=[x+(i-5)*1.5,y,z], value=[1,0,0,0])
    yield dict(op='fieldDab', atFrame=110, field=RIDGE, radius=12, center=SITE, value=[0,0,0,0])
    for n in range(4):
        yield dict(op='voxel', layer=1410, order=100, atFrame=222+n,
                   dabs=[dict(tool='subtract', radius=5, hardness=.8, strength=1,
                              center=[x+n*3+i-6,y,z]) for i in range(3)])
    # This marker is emitted only after the last asynchronous sculpt has finished.
    yield dict(op='teleport', atFrame=226, eye=EYE[:3])
    yield dict(op='primitive', shape='Sphere', name='Edit coverage', atFrame=264,
               radius=10, center=[x-7,y,z], smooth=1.5, blend=0, order=1000)
    for n in range(12):
        yield dict(op='move', name='Edit coverage', atFrame=265+n, translate=[1.25,0,0])


def report(out):
    def rows(name, key):
        with (out/name).open(encoding='utf-8-sig') as source:
            return {int(r[key]):r for r in csv.DictReader(source)}

    log = (out/'engine.log').read_text(encoding='utf-8-sig',errors='replace')
    receipt = json.loads((out/'run.json').read_text())
    if not receipt['ok'] or 'DRED breadcrumbs and page faults enabled' not in log:
        raise RuntimeError(f'DX12 run failed in {out}')
    sculpt = re.findall(r'\[TerrainScript\] \d+ teleport ok=true frame (\d+)',log)
    csg = re.findall(r'\[ModelScript\] \d+ (?:primitive|move) Edit coverage frame (\d+)',log)
    if len(csg)!=13 or not sculpt or log.count('voxel ok=true')!=4:
        raise RuntimeError('Incomplete edit replay')
    materials=rows('materials.csv','frame')
    geo=rows('section.csv','tick')
    if any(int(r['invalid_ids']) for r in geo.values()):
        raise RuntimeError('Invalid geometry feedback')
    for f,r in materials.items():
        if int(r['feedback_overflow']) or int(r['edit_jobs'])>int(r['edit_grant']):
            raise RuntimeError(f'Feedback or edit budget violation at frame {f}')
    if not all(int(materials[i]['invalidated']) for i in range(101,112)):
        raise RuntimeError('Missing field updates')

    # All rows are one-based. elapsed_us is the material telemetry retirement
    # clock and includes normal frame-ring latency. Report intervals only.
    def delay(start,stop,ok):
        for i in range(start,stop-1):
            if all(ok(f) for f in (i,i+1,i+2)):
                return dict(frames=i-start,ms=(int(materials[i]['elapsed_us'])-
                                                int(materials[start]['elapsed_us']))/1000)
        return None

    def geometry(begin,last,end):
        return dict(start=begin,last=last,
                    valid=delay(last,end,lambda i: not (int(geo[i]['uncovered']) or int(geo[i]['dirty_draws']))),
                    detail=delay(last,end,lambda i: not (int(geo[i]['uncovered']) or int(geo[i]['dirty_draws'])
                                                        or int(geo[i]['dirty_wanted']))),
                    dirty_draw_frames=sum(int(geo[i]['dirty_draws'])>0 for i in range(begin,end)),
                    mixed_lod_frames=sum(int(geo[i]['refresh_lods']).bit_count()>1 for i in range(begin,end)),
                    coverage_grants=sum(int(geo[i]['coverage_grants']) for i in range(begin,end)))
    def covered(i):
        return int(materials[i]['visible_pixels'])>0 and not int(materials[i]['uncovered_pixels'])
    field=dict(valid=delay(111,221,covered),
               detail=delay(111,221,lambda i:covered(i) and not int(materials[i]['visible_dirty'])),
               complete=delay(111,221,lambda i:covered(i) and not int(materials[i]['dirty_remaining'])),
               peak_holes=max(int(materials[i]['uncovered_pixels']) for i in range(101,221)),
               fallback_pixel_frames=sum(int(materials[i]['fallback_pixels']) for i in range(101,221)))
    return dict(exe=receipt['exe'],gpu_frame_ms=receipt.get('events',{}).get('GPU frame'),field=field,
                sculpt=geometry(223,int(sculpt[0])+1,int(csg[0])),
                csg=geometry(int(csg[0])+1,int(csg[-1])+1,min(max(geo),max(materials))))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--verify-only',action='store_true')
    parser.add_argument('--shots',action='store_true',help='Include captures and their readback overhead')
    args=parser.parse_args()
    base=args.out.resolve()
    pair={}
    for enabled,name in enumerate(('control','coverage')):
        folder=base/name
        if not args.verify_only:
            os.environ.update(ISOLITH_DRED='1',ISOLITH_MATERIAL_COVERAGE='1',ISOLITH_SECTION_TRACE='1',
                              ISOLITH_GEO_AUDIT='1',ISOLITH_GEO_EDIT_COVERAGE=str(enabled))
            if not run(Path('out/dev/src/editor').resolve(),folder,'assets/scenes/Mountain.scene',
                       314,EYE,script=list(actions()),trace=True,shots=args.shots,size=(960,540)):
                raise SystemExit(1)
        pair[name]=report(folder)
        print(name,pair[name],flush=True)
    if pair['control']['exe']!=pair['coverage']['exe']:
        raise RuntimeError('Build changed between runs')
    (base/'coverage.json').write_text(json.dumps(pair,indent=2))
