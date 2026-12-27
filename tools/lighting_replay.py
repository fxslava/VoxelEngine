"""Capture real packaged ISOLITH editors under the repository adapter lock."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

from mountain_gate import sample


def light(frame=13, label=None, view=0, **changes):
    cmd = dict(op='lighting', atFrame=frame-1, view=view, **changes)
    if label:
        cmd['label'] = label
    return cmd


def box(name, center, size, subtract=True):
    return dict(op='primitive', shape='Box', name=name, center=center,
                extents=size, blend=int(subtract))


def chamber():
    # Coordinates on the original repaired MountainCaves rev 288. Room footprint
    # spans x[83,101], z[-278,-254], y[157,167]. No write to the terrain store.
    roof = [92, 170, -259]
    return [
        light(elevation=90, colorOverride=True, sunIntensity=4, skyIntensity=0,
              fixture=[0, -1, 0, -158], toneMap=2, temporal=.8, updateBudget=512),
        sample('native rock', roof, 245, atFrame=30),
        box('Excavate chamber', [92, 162, -266], [18, 10, 24]),
        sample('eye', [92, 162, -275], 0, 1),
        sample('closed roof', roof, 245),
        sample('floor', [92, 155, -259], 245),
        light(136, 'Closed material', 1),
        light(137, 'Closed direct', 3),
        light(138, 'Closed shadow', 4),
        light(139, 'Closed indirect', 6),
        light(140, 'Closed'),
        box('Ceiling opening', [92, 207, -259], [8, 90, 8]),
        light(142, 'First bounce', 6),
        light(143, 'Second bounce', 6),
        sample('open roof', roof, 0, 1),
        light(145, 'Opening'),
        light(146, 'Early bounce', 6),
        light(153, 'Bounce 12', 6),
        light(165, 'Bounce 24', 6),
        light(189, 'Bounce 48', 6),
        light(221, 'Bounce 80', 6),
        light(248, 'Bounce 107', 6),
        light(260, 'Red bounce', 6),
        light(261, 'Open direct', 3),
        light(262, 'Open shadow', 4),
        light(263, 'Open'),
        *[light(264+i, title, 7+i) for i, title in enumerate(
            ('Probes', 'Level', 'Validity', 'Irradiance', 'Visibility', 'Age'))],
        light(270, view=3),
        # At minimum y181 >= 19 m above eye and max z separation 20 m.
        # The top viewing ray rises only tan(pi/8-.08)*20 = 6.47 m.
        box('Overhead block', [92, 182, -259], [4, 2, 8], False),
        sample('offscreen caster', [92, 182, -259], 225),
        light(314, 'Blocked direct', 3),
        light(315, 'Blocked shadow', 4),
        dict(op='sceneUndo'),
        sample('caster removed', [92, 182, -259], 0, 1),
        light(333, 'Reopened direct', 3),
        light(334, fixture=[0, 1, 0, 1000000]),
        light(448, 'Neutral bounce', 6),
        light(449, 'Neutral direct', 3),
        light(450, 'Neutral'),
        # Same white receiver around a corner beyond x101. No direct
        # path up to the sun. The lit patch on the floor remains visible.
        box('Side recess', [106, 162, -258], [14, 10, 8]),
        dict(op='teleport', eye=[104, 162, -261]),
        light(518, 'Recess direct', 3),
        light(519, 'Recess bounce', 6),
        dict(op='teleport', eye=[92, 162, -275]),
        dict(op='sceneUndo'),
        light(522, fixture=[0, -1, 0, -158]),
        light(594, 'Return'),
        dict(op='sceneUndo'),
        light(596, 'Restore bounce 1', 6),
        light(597, 'Restore bounce 2', 6),
        sample('roof after undo', roof, 245),
        light(600, 'Restoring'),
        light(609, 'Restore bounce 14', 6),
        light(630, 'Restore bounce 35', 6),
        light(684, 'Restored indirect', 6),
        light(685, 'Restored direct', 3),
        light(686, 'Restored shadow', 4),
        light(687, 'Restored'),
        light(755, 'Restore bounce 160', 6),
        light(835, 'Restore bounce 240', 6),
        light(836, 'Settled')
    ]


def landscape(canyon):
    # Teleports run on the camera route before the corresponding render.
    frames = [light(), light(135, 'Day'), light(136, 'Material', 1),
              light(137, 'Normals', 2), light(138, 'Sun only', 3),
              light(139, 'Shadow', 4), light(140, 'Cascades', 5),
              light(141, 'Indirect', 6), light(142, 'Level', 8),
              light(143, 'Validity', 9), light(144, 'Age', 12),
              light(145, 'Unshadowed', 3, shadows=False),
              light(146, shadows=True)]
    frames.extend([light(147,'Indirect +4 EV',6,exposure=4),light(148,exposure=0)])
    for i in range(24):
        frames.append(light(149+i, azimuth=i*15, elevation=14+i))
    frames += [light(173, 'Low sun', azimuth=270, elevation=19, temperature=3200),
               light(224, 'Settled low sun'), light(225, azimuth=35, elevation=48, temperature=5700)]
    if canyon:
        for i in range(32):
            frames.append(dict(op='teleport', eye=[i*6, 544, -28 + i*7]))
        frames += [light(267, 'Travel level', 8), light(304, 'Travel'),
                   dict(op='teleport', eye=[0, 544, -28]), light(409, 'Return'),
                   light(410, shadows=False, gi=False),
                   light(478, 'Sun and sky'),
                   light(479, shadows=True, gi=True),
                   light(600, 'All restored')]
    else:
        frames += [dict(op='teleport', eye=[-304.6875, -42.1875, -171.875]),
                   light(320, 'Underground streaming material', 1),
                   light(321, 'Underground streaming direct', 3),
                   light(322, 'Underground streaming bounce', 6),
                   light(323, 'Underground streaming'),
                   light(520, 'Underground material', 1),
                   light(521, 'Underground direct', 3),
                   light(522, 'Underground bounce', 6),
                   light(523, 'Underground')]
    if not canyon:
        # Keep the original day capture to expose streaming artifacts and
        # wait another 160 frames before the matched isolation comparisons.
        for cmd in frames[1:]:
            if 'atFrame' in cmd:
                cmd['atFrame'] += 160
        frames.insert(1, light(135, 'Streaming'))
    return frames


CASES = {
    'chamber': ('MountainCaves', [92, 162, -275, .08, 12], chamber),
    'canyon': ('Canyon', [0, 544, -28, .55, 30], lambda: landscape(True)),
    'entrance': ('MountainCaves', [465, 0, -340, -.22, 12], lambda: landscape(False))
}


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def run(package, backend, name, out, width, height):
    scene, pose, make = CASES[name]
    script = make()
    out.mkdir(parents=True)
    (out/'edit.json').write_text(json.dumps(script, indent=2))
    stop = script[-1]['atFrame']+6
    args = [package/'EditorApp.exe', '--backend', backend, '--scene', f'assets/scenes/{scene}.scene',
            '--headless-size', width, height, '--headless-camera', *pose[:3],
            '--headless-pitch', pose[3], '--headless-pivot', pose[4], '--no-splash',
            '--capture-dir', out, '--terrain-script', out/'edit.json',
            '--exit-after-frame', stop, '--profile-dump', out/'profile.csv']
    cmd = list(map(str, args))
    env = {k:v for k,v in os.environ.items() if not k.startswith('ISOLITH_')}
    env.update(LOCALAPPDATA=str(out/'profile'), ISOLITH_ADAPTIVE='1')
    before = time.monotonic()
    with (out/'backend.txt').open('wb') as err:
        proc = subprocess.run(cmd, cwd=package, env=env, stderr=err, stdout=err,
                              timeout=480, creationflags=subprocess.CREATE_NO_WINDOW)
    shutil.copyfile(package/'logs'/'engine.log', out/'engine.log')
    log = (out/'engine.log').read_text(encoding='utf-8', errors='replace')
    proof = 'DX12 Compute |' if backend=='dx12' else 'CUDA Manager resources destroyed'
    if proc.returncode or proof not in log or 'Frame limit reached' not in log:
        raise RuntimeError(f'{backend} replay failed. See {out}')
    frames = dict((s, int(f)) for s,f in re.findall(r'\[ModelCapture\] (.*?) frame (\d+)',log))
    for action in script:
        if action['op']=='lighting' and 'label' in action:
            f = frames[action['label']]
            if not (out/f'frame-{f}.png').is_file():
                raise RuntimeError(f'Missing capture {f}')
    binary = package/('EditorDx12.exe' if backend=='dx12' else 'EditorCuda.exe')
    record = dict(command=cmd, adaptive=1, backend=backend, seconds=time.monotonic()-before,
                  scene=scene, pose=pose, sha256=sha(binary), frames=frames)
    (out/'run.json').write_text(json.dumps(record,indent=2))
    print(backend, name, len(frames), round(record['seconds'],1),'seconds', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', type=Path, help='Portable and DX12 package parent')
    parser.add_argument('output', type=Path)
    parser.add_argument('--backends', nargs='+', choices=['dx12','cuda'], default=['dx12','cuda'])
    parser.add_argument('--cases', nargs='+', choices=list(CASES), default=list(CASES))
    parser.add_argument('--size', nargs=2, type=int, default=[960,540])
    args = parser.parse_args()
    for backend in args.backends:
        out = args.output.resolve()/backend
        src = args.stage.resolve()/('DX12' if backend=='dx12' else 'Portable')
        package = out/'package'
        shutil.copytree(src, package)
        for case in args.cases:
            run(package, backend, case, out/case, *args.size)


if __name__ == '__main__':
    main()

