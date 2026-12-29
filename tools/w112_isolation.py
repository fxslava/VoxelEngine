"""Replay box clipping under the adapter lock, or audit a completed replay offline."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess

from w9_run import run
from w111_run import CAVE, COLOR, CAVE_FIELD, shot, view
from w111_check_stream import check, rows
from w111_metrics import measure

MOUNTAIN = [-105.47, 39, 3, .32, 16]


def box(at, lo, hi, inverse=False):
    return dict(op='isolation', atFrame=at, min=lo, max=hi, inverted=inverse)


def fly(start, eye, through):
    # Pass both faces, then return around the side. A step at the midpoint
    # is reserved for an inside shot without delaying subsequent commands.
    path = []
    for i in range(25):
        t = i/12
        if t <= 1:
            point = [a+(b-a)*t for a,b in zip(eye, through)]
        else:
            point = [a+(b-a)*(2-t) for a,b in zip(eye, through)]
            point[0] += 22*(1-abs(t-1.5)*2)
        path.append(dict(op='teleport', atFrame=start+i+int(i>8), eye=point))
        if i == 8:
            path.append(shot(start+9, 'within isolation'))
    return path


def route(cave):
    if cave:
        lo, hi = [454, -3, -326], [482, 24, -315]
        actions = [
            dict(op='fieldDab', atFrame=13, field=CAVE_FIELD, role=2, format=6,
                 radius=4, path=[[x, 6, -326] for x in range(454,483,4)], value=[.08,.58,.38,1]),
            view(15, -326, CAVE_FIELD, section=False), box(18, lo, hi),
            shot(44, 'cave mouth'),
        ]
        # Traverse a page boundary while the opposite face stays put.
        actions += [box(48+i, [454,-3,-341+i*.5], hi) for i in range(31)]
        actions += [shot(82, 'after face sweep'),
                    box(85, [454,-3,-350], [482,24,-326], True),
                    shot(108, 'exterior'), box(110, lo, hi)]
        actions += fly(112, CAVE[:3], [468, 2, -309])
        end = 140
    else:
        lo, hi = [-114, 22, 19.53], [-97, 40, 26]
        center = [-104,36,19.53]
        actions = [
            box(18, lo, hi), shot(42, 'geological contacts'),
            dict(op='voxel', atFrame=46, dabs=[dict(tool='add', center=center, radius=3, strength=1)]),
            shot(92, 'separate solid'),
            dict(op='voxel', atFrame=95, dabs=[dict(tool='subtract', center=center, radius=1.5, strength=1)]),
            shot(142, 'enclosed void'),
            dict(op='fieldDab', atFrame=144, field=COLOR, radius=3.5, spacing=.1, falloff=.65,
                 strength=.9, value=[.49,.08,.82,1], path=[[-112,26,19.53],[-98,27,19.53]]),
            shot(155, 'field stroke'), dict(op='fieldUndo', atFrame=158),
            view(160, -106, axis=0), shot(173, 'section and isolation'),
            view(175, section=False),
            box(177, [-114,22,3], [-97,40,19.53], True),
            shot(197, 'exterior'), box(199, lo, hi)
        ]
        actions += fly(201, MOUNTAIN[:3], [-106, 28, 31])
        end = 230
    actions += [dict(op='isolation', atFrame=end, enabled=False), shot(end+42, 'recovered')]
    return actions, end+48


def audit(folder):
    result = check(folder)
    errors = result['failures']
    log = (folder/'engine.log').read_text(encoding='utf-8-sig',errors='replace')
    actions = json.loads((folder/'actions.json').read_text())
    frames = {}
    caps = set()
    for r in rows(folder/'timeline.csv'):
        if r['name']=='Geometry tick':
            frames[int(r['value'])] = int(r['frame'])
        if r['name']=='Section cap' and r['lane']=='GPU Graphics (D3D12)':
            caps.add(int(r['frame']))
    series = {frames[int(r['tick'])]:r for r in rows(folder/'section.csv')}
    # Map actual execution frames so asynchronous terrain completion cannot
    # accidentally validate the wrong box or hide a missing command.
    recorded = [(int(f),json.loads(a)) for f,a in re.findall(
        r'\[IsolationScript\] frame (\d+) (\{.*\})',log)]
    if [a for _,a in recorded] != [a for a in actions if a['op']=='isolation']:
        errors.append('box command sequence')
    path = [(int(f), [float(x) for x in xyz.split()]) for f,xyz in re.findall(
        r'teleport ok=true frame (\d+) eye ([\d.eE+ -]+)',log)]
    expected = [a['eye'] for a in actions if a['op']=='teleport']
    if (len(path)!=len(expected) or any(len(p)!=3 or any(abs(x-y)>.001 for x,y in zip(p,q))
                                      for (_,p),q in zip(path,expected))):
        errors.append('camera path mismatch')
    # Check that the input camera really crosses both Z faces in order,
    # including at least one sample within all six retained half-spaces.
    def position(f,p):
        row = series.get(f)
        if not row or int(row['box_sign'])!=1 or len(p)!=3:
            return 'missing'
        if p[2]<float(row['lo_z']):
            return 'before'
        if p[2]>float(row['hi_z']):
            return 'beyond'
        inside = all(float(row['lo_'+axis])<=v<=float(row['hi_'+axis]) for axis,v in zip('xy',p))
        return 'inside' if inside else 'beside'

    track = [position(f,p) for f,p in path]
    result['camera_path'] = track
    if not re.search('before.*inside.*beyond.*beside.*before',' '.join(track)) or 'missing' in track:
        errors.append('camera did not cross and return around the box')
    for f,a in recorded:
        expected = 0 if not a.get('enabled',True) else -1 if a.get('inverted') else 1
        row = series.get(f)
        if not row or int(row['box_sign'])!=expected:
            errors.append(f'box mode at frame {f}')
            continue
        for key,prefix in [('min','lo'),('max','hi')]:
            if key in a and any(abs(float(row[prefix+'_'+axis])-v)>.001 for axis,v in zip('xyz',a[key])):
                errors.append(f'box {key} at frame {f}')
    shots = {title:int(f) for title,f in re.findall(r'\[ModelCapture\] (.*?) frame (\d+)',log)}
    if set(shots)!={a['label'] for a in actions if a['op']=='capture'}:
        errors.append('incomplete captures')
    for title,f in shots.items():
        if not (folder/f'frame-{f}.png').is_file():
            errors.append(f'missing image for {title}')
    result['captures'] = shots
    for sign,label in [(1,'inside'),(-1,'outside')]:
        active = [f for f,r in series.items() if int(r['box_sign'])==sign]
        if not active or not caps.intersection(active):
            errors.append(f'no {label} cap pass')
            continue
        # Record one-frame replacement effects separately. Five consecutive
        # uncovered frames during clipping indicate failed recovery.
        uncovered = {f for f in active if int(series[f]['uncovered'])}
        if any(all(f+i in uncovered for i in range(5)) for f in uncovered):
            errors.append(f'sustained missing {label} coverage')
        if sign>0 and not any(int(series[f]['rejected_roots']) for f in active):
            errors.append('no box root culling')
        result[label] = dict(frames=len(active),cap_frames=len(caps.intersection(active)),
            uncovered_frames=sorted(uncovered),
            peak_resident=max(int(series[f]['resident']) for f in active),
            feedback_ids=sum(int(series[f]['feedback_ids']) for f in active))
    if recorded:
        stop = recorded[-1][0]
        tail = [f for f in series if f>=stop]
        if not tail or any(int(series[f]['box_sign']) for f in tail):
            errors.append('isolation did not turn off')
        bad = [f for f in tail if int(series[f]['uncovered']) or not int(series[f]['visible'])]
        result['recovery_frames'] = max(bad,default=stop-1)-stop+1
        if len(tail)-result['recovery_frames'] < 10 or not any(int(series[f]['feedback_ids']) for f in tail):
            errors.append('coverage or feedback failed to recover')
        result['timing_with_captures'] = measure(folder,32,stop)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--audit',action='store_true')
    parser.add_argument('--scene',choices=['Mountain','MountainCaves'])
    parser.add_argument('--grass',action='store_true')
    args = parser.parse_args()
    root = args.out.resolve()
    runtime = Path('out/dev/src/editor').resolve()
    if not args.audit:
        rev = subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
        if json.loads((runtime/'inputs.json').read_text())['commit']!=rev:
            raise ValueError('Resolve the asset map at HEAD before replay')
        os.environ.update(ISOLITH_GRASS_PIPELINE='1',ISOLITH_GRASS_MODE='3' if args.grass else '0',
                          ISOLITH_EV='0',ISOLITH_VSYNC='0',ISOLITH_SECTION_TRACE='1',
                          ISOLITH_MOUNTAIN_FIELDS='surface',ISOLITH_SECTION_VISTA='1')
    report = {}
    for scene in ([args.scene] if args.scene else ['Mountain','MountainCaves']):
        folder = root/scene
        if not args.audit:
            cave = scene=='MountainCaves'
            actions,frames = route(cave)
            if not run(runtime,folder,f'assets/scenes/{scene}.scene',frames,CAVE if cave else MOUNTAIN,
                       script=actions,shots=True,trace=True):
                raise SystemExit(f'Editor failed in {folder}')
            (folder/'revision.txt').write_text(rev+'\n')
        report[scene] = audit(folder)
        print(scene, {k:v for k,v in report[scene].items() if k!='timing_with_captures'},flush=True)
    (root/'isolation.json').write_text(json.dumps(report,indent=2))
    if any(v['failures'] for v in report.values()):
        raise SystemExit('Isolation checks failed')


if __name__=='__main__':
    main()
