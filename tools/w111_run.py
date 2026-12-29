"""Wave 11.1 native Release replays. Invoke under the assigned adapter lease."""
import argparse
import json
import os
from pathlib import Path
import subprocess

from w9_run import run

MOUNTAIN = [-105.47, 34, 8, .55, 12]
CAVE = [468, 32, -349, .80, 30]
COLOR = 'Mountain / formations'
CAVE_FIELD = 'Cave / contact'


def view(frame, plane=19.53, field=COLOR, **changes):
    return dict(op='fieldView', atFrame=frame, field=field, plane=plane, **changes)


def shot(frame, name):
    return dict(op='capture', atFrame=frame, label=name)


def sweep(caves):
    field = CAVE_FIELD if caves else COLOR
    start, step = (-341, .5) if caves else (13, .25)
    actions = []
    if caves:
        actions += [dict(op='fieldDab', atFrame=15, field=field, role=2, format=6, radius=4,
                         path=[[x, 6, -326] for x in range(454, 483, 4)], value=[.08, .58, .38, 1]),
                    view(18, -326, field)]
    actions += [view(55+i, start+i*step, field) for i in range(72)]
    return actions + [view(128, field=field, section=False, visible=False)]


def stroke():
    return [
        shot(37, 'original'),
        dict(op='fieldDab', atFrame=40, field=COLOR, section=True, radius=2.4,
             spacing=.22, falloff=.75, strength=.85, value=[.49, .08, .82, 1],
             path=[[-112, 26, 19.53], [-108, 27, 19.53], [-103, 26, 19.53], [-99, 27, 19.53]]),
        shot(52, 'center'),
        view(54, 18.33), shot(63, 'near'), view(65, 20.73), shot(74, 'far'),
        view(76), dict(op='fieldUndo', atFrame=78), shot(84, 'undo'),
        dict(op='fieldRedo', atFrame=87), shot(94, 'redo'),
        view(96, gpuPages=128), shot(106, 'evicted'), view(108, gpuPages=8192),
        shot(122, 'restored'), view(125, fieldOnly=True, isolate=True), shot(134, 'raw'),
        view(136, section=False), shot(147, 'intact'),
        dict(op='voxel', atFrame=150, dabs=[dict(tool='subtract', center=[-105.47, 30.3, 17.1],
                                                 radius=5.5, strength=1)]),
        shot(208, 'excavated'), view(211), shot(232, 'cut after sculpt')
    ]


def fly():
    # Keep Z constant while the camera crosses it twice. Also inspect both retained signs.
    actions = [view(15), shot(31, 'before flight')]
    for i in range(41):
        t = min(i, 40-i)
        actions.append(dict(op='teleport', atFrame=40+i+int(i>20),
                            eye=[-105.47+.22*t, 34+.08*t, 8+.75*t]))
        if i==20:
            actions.append(shot(61, 'behind camera'))
    actions += [shot(94, 'returned'), view(96, -102.47, axis=0), shot(109, 'X'),
                view(111, -108.47, axis=0, keepPositive=False), shot(124, 'reverse X'),
                view(126, 28, axis=1, keepPositive=False), shot(142, 'horizontal cut'),
                view(145, section=False, visible=False)]
    return actions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('cases', nargs='+', choices=['normal', 'normalCave', 'stationary', 'sweep', 'unculled',
                        'reverse', 'eviction', 'island', 'caves', 'stroke', 'fly', 'frontal', 'oblique', 'reopen'])
    parser.add_argument('--timings-only', action='store_true',
                        help='Omit PNG and UI readback for uninterrupted motion measurements')
    args = parser.parse_args()
    runtime = Path('out/dev/src/editor').resolve()
    rev = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    if json.loads((runtime/'inputs.json').read_text())['commit'] != rev:
        raise ValueError('Resolve asset bindings at this revision first')
    os.environ.update(ISOLITH_GRASS_PIPELINE='1', ISOLITH_GRASS_MODE='0', ISOLITH_VSYNC='0',
                      ISOLITH_EV='0', ISOLITH_SECTION_TRACE='1')
    for case in args.cases:
        out = args.out.resolve()/case
        caves = case in ('caves', 'normalCave')
        scene = 'assets/scenes/' + ('MountainCaves' if caves else 'Mountain') + '.scene'
        pose = CAVE if caves else MOUNTAIN
        script = save = None
        mode = 'section'
        count = 125
        inputs = case in ('frontal', 'oblique')
        if inputs:
            mode = 'surface'
            count = 130
            if case == 'frontal':
                pose = [-105.47, 26, 8, 0, 12]
        elif case.startswith('normal'):
            mode = ''
        elif case in ('sweep', 'caves', 'unculled'):
            script, count = sweep(caves), 175
        elif case == 'island':
            # Temporary disconnected overhang above the mountain and a closed internal void.
            pose = [-105.47, 39, 3, .32, 16]
            script = [shot(36,'unchanged'),
                      dict(op='voxel',atFrame=40,dabs=[dict(tool='add',center=[-104,36,19.53],
                                                           radius=3.0,strength=1)]),
                      shot(96,'separate solid'),
                      dict(op='voxel',atFrame=100,dabs=[dict(tool='subtract',center=[-104,36,19.53],
                                                             radius=1.5,strength=1)]),
                      shot(158,'enclosed void'),view(161,section=False,visible=False)]
            count = 195
        elif case == 'fly':
            script, count = fly(), 195
        elif case == 'reverse':
            offsets = (15.25, 15.5, 15.75, 16, 15.75, 15.5)
            script = [view(105+i, offsets[i % len(offsets)]) for i in range(60)]
            count = 200
        elif case == 'eviction':
            script = [view(35, gpuPages=128), view(55, 20.73), view(75, 18.33),
                      view(95, gpuPages=8192)]
        elif case == 'stroke':
            script, count, save = stroke(), 245, out/'saved.scene'
        elif case == 'reopen':
            scene = out.parent/'stroke/saved.scene'
            if not scene.is_file():
                raise FileNotFoundError(scene)
        os.environ['ISOLITH_SECTION_VISTA'] = '0' if case == 'unculled' else '1'
        os.environ['ISOLITH_MOUNTAIN_FIELDS'] = mode
        if not run(runtime, out, scene, count, pose, script=script, save=save, shots=not args.timings_only,
                   trace=True, section_input=inputs):
            raise SystemExit(f'{case} failed, see {out}')
        (out/'revision.txt').write_text(rev+'\n')


if __name__ == '__main__':
    main()
