"""Run under the adapter lock. Exercise actual box controls in both editors."""
import argparse
import csv
import json
import os
from pathlib import Path
from w9_run import run

FACES = ('x0', 'x1', 'y0', 'y1', 'z0', 'z1')
CAMERA = ('eye_x', 'eye_y', 'eye_z', 'yaw', 'pitch')
POSES = {'Mountain': [-105.47, 34, 8, .55, 17.8], 'MountainCaves': [468, 23, -345, .68, 24]}


def check(directory):
    with (directory/'input.csv').open() as f:
        rows = {int(r['frame']): {k:float(v) for k,v in r.items()} for r in csv.DictReader(f)}
    report = {}
    assert rows[24]['enabled'] and not rows[124]['enabled'], 'toolbar'
    assert rows[94]['inverted'] and not rows[109]['inverted'], 'retained side'
    for face, key in enumerate(FACES):
        start = 28+10*face
        base = rows[start-1]
        previous = base[key]
        for frame in range(start, start+6):
            row = rows[frame]
            assert row['captured'] and row['face']==face and row['left'], (key,frame,row)
            assert all(row[k]==base[k] for k in FACES+CAMERA if k!=key), (key,frame,'anchor')
            assert (row[key]-previous)*(1 if face%2 else -1)>=0, (key,frame,'direction')
            previous = row[key]
        assert previous!=base[key] and rows[start+6]['face']==-1, (key,'capture')
        report[key] = [base[key],previous]
    assert all(not r['stroke'] and r['revision']==rows[24]['revision']
               for n,r in rows.items() if 24<=n<=124), 'editing leak'
    assert rows[116]['yaw']!=rows[105]['yaw'], 'camera did not move'
    assert all(rows[85][k]==rows[116][k] for k in FACES), 'world coordinates changed'
    print(directory,report,flush=True)
    (directory/'faces.json').write_text(json.dumps(report,indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--scene',choices=POSES)
    parser.add_argument('--check-only',action='store_true')
    args = parser.parse_args()
    runtime = Path('out/dev/src/editor').resolve()
    for scene,pose in POSES.items():
        if args.scene and scene!=args.scene:
            continue
        out = args.out.resolve()/scene
        if not args.check_only:
            os.environ.update(ISOLITH_GRASS_PIPELINE='1',ISOLITH_GRASS_MODE='0',ISOLITH_VSYNC='0',
                              ISOLITH_EV='0',ISOLITH_SECTION_TRACE='1',ISOLITH_MOUNTAIN_FIELDS='surface')
            if not run(runtime,out,f'assets/scenes/{scene}.scene',130,pose,shots=True,trace=True,section_input='box'):
                raise SystemExit(f'{scene} failed, see {out}')
        check(out)


if __name__=='__main__':
    main()
