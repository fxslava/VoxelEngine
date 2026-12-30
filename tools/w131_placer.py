"""Run from integration inside the slot benchmark lock. Requires private EditorDx12."""
import argparse
import csv
import json
import os
from pathlib import Path
import re
from w9_run import run


def check(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def verify(out, mesh):
    log = (out / 'engine.log').read_text(encoding='utf-8-sig', errors='replace')
    with (out / 'input.csv').open() as stream:
        rows = {int(row['frame']): row for row in csv.DictReader(stream)}
    for frame, mode in [(45, 3), (98, 3), (132, 0), (156, 1)]:
        check(int(rows[frame]['mode']) == mode, f'Wrong editor mode at frame {frame}')
    if mesh:
        check(log.count('[Placer] commit file://assets/DamagedHelmet.gltf') == 2, 'Mesh placement')
        check('[glTF] Imported material' in log, 'Mapped material import')
    else:
        check(log.count('[Placer] commit technical://Box') == 2, 'Box placement')
    angles = [float(a) for a in re.findall(r'\[Placer\] commit .*? angle=([^ ]+)', log)]
    check(len(angles) == 2 and angles[0] == 0 and abs(angles[1]) > .25, 'Stamp and rotate commits')
    check(log.count('[Placer] pinned') == 2, 'Second pin never acquired before Escape')
    history = [int(n) for n in re.findall(r'\[Placer\] frame=\d+ history=(\d+)', log)]
    check(len(history) == 3 and history[0] == history[1]+1 == history[2], 'Undo and redo')
    print(f'PASS placed {angles}, history {history}')


def reopen(folder, mesh, pose):
    saved = folder/'placed.scene'
    after = folder/'roundtrip.scene'
    check(run(Path('out/dev/src/editor').resolve(),folder/'reopen',saved,110,
              pose, shots=True, save=after), 'Failed to reopen placements')

    def placements(scene):
        doc=json.loads(scene.read_text(encoding="utf-8-sig"))
        return {entity["uuid"]:entity for entity in doc["entities"]
                if ("DamagedHelmet.gltf" in str(entity) if mesh else "voxelPrimitive" in entity)}
    objects=placements(saved)
    if mesh:
        check(all(o['material'].get('emissiveUri')=='file://assets/Default_emissive.jpg'
                  for o in objects.values()), 'Missing helmet emission texture')
    check(len(objects)==2 and objects==placements(after), 'Placement transforms failed to round-trip')
    (folder/'placements.json').write_text(json.dumps(objects,indent=2))
    print("PASS two saved and reopened placement transforms")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--verify-only', action='store_true')
    parser.add_argument('--save', action='store_true')
    parser.add_argument('--reopen', action='store_true')
    parser.add_argument('--wide', action='store_true', help='Frame both placements from above the slope')
    parser.add_argument('--mesh', action='store_true')
    args = parser.parse_args()
    path = args.out.resolve()
    pose = [0, 83, -35, 1.01, 16] if args.wide else [0, 69.94, -30, .30, 6]
    os.environ.pop('ISOLITH_GEO_PLACER_MESH', None)
    if args.mesh:
        os.environ['ISOLITH_GEO_PLACER_MESH'] = '1'
    if not args.verify_only:
        check(run(Path('out/dev/src/editor').resolve(), path, 'assets/scenes/Mountain.scene',
                  165, pose, section_input='placer', shots=True,
                  save=path/'placed.scene' if args.save or args.reopen else None), 'Editor failed')
    verify(path, args.mesh)
    if args.reopen and not args.verify_only:
        reopen(path,args.mesh,pose)
