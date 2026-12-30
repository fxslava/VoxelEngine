"""Replay both production scenes from integration under the slot adapter lock."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess


CASES = {
    # Release camera above the slope, then a short downward capsule sweep.
    'Mountain': ((0, 69.94, -30, .30, 6), (0, -2, 0)),
    # The Wave 7 passage with the roof about five metres above eye level.
    'MountainCaves': ((-367.1875, -34.375, -93.75, 0, 8), (0, 10, 0)),
}


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def execute(runtime, folder, name, cold):
    pose, sweep = CASES[name]
    folder.mkdir(parents=True)
    prefs = folder/'prefs'
    prefs.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith('ISOLITH_')}
    env.update(APPDATA=str(prefs), LOCALAPPDATA=str(prefs),
               ISOLITH_ASSET_MAP=str(runtime/'assets.tsv'), ISOLITH_VSYNC='0',
               ISOLITH_CONTACT='nested', ISOLITH_CONTACT_BODY='local', ISOLITH_DRED='1',
               ISOLITH_CONTACT_SWEEP=','.join(map(str, sweep)),
               ISOLITH_MATERIAL_TRACE=str(folder/'materials.csv'))
    target = folder.parent/'saved.scene'
    scene = target if cold else f'assets/scenes/{name}.scene'
    frames = 184
    command = [runtime/'EditorApp.exe', '--backend', 'dx12', '--no-splash', '--scene', scene,
               '--headless-size', 800, 450, '--headless-camera', *pose[:3],
               '--headless-pitch', pose[3], '--headless-pivot', pose[4],
               '--capture-dir', folder, '--exit-after-frame', frames]
    if not cold:
        command += ['--save-after', frames-4, '--save-scene', target]
        if name == 'Mountain':
            # First block on the original slope. Then open the same path by
            # cutting through the surface with the normal voxel authoring tool.
            actions = [
                dict(op='capture', label='before cut', atFrame=60),
                dict(op='voxel', layer=1301, order=100, atFrame=70, dabs=[
                    dict(tool='subtract', center=[0, 68.16, -30], radius=3.25,
                         strength=1, hardness=1)]),
                dict(op='capture', label='after cut', atFrame=160)]
            script = folder/'actions.json'
            script.write_text(json.dumps(actions, indent=2))
            command += ['--terrain-script', script]
    command = list(map(str, command))
    receipt = dict(command=command, settings={k: v for k, v in env.items() if k.startswith('ISOLITH_')},
                   exe=hashlib.sha256((runtime/'EditorDx12.exe').read_bytes()).hexdigest())
    print('Running', folder, flush=True)
    with (folder/'console.log').open('wb') as stream:
        result = subprocess.run(command, cwd=runtime, env=env, stdout=stream, stderr=stream)
    receipt['exitCode'] = result.returncode
    (folder/'run.json').write_text(json.dumps(receipt, indent=2))
    shutil.copyfile(runtime/'logs/engine.log', folder/'engine.log')
    check(result.returncode == 0, f'Editor exited with code {result.returncode} in {folder}')


def verify(folder, name, cold):
    log = (folder/'engine.log').read_text(encoding='utf-8-sig', errors='replace')
    check('Frame limit reached' in log and 'DX12 Compute |' in log, 'Incomplete DX12 run')
    check(not re.search(r'\[(?:critical|error)\]|ok=false|Capsule requires', log), 'Runtime failure')
    check('[Contact] Jolt initialized' in log and '[Contact] sphere start=' in log, 'No dynamic sphere')
    check('generator=P14b GPU=true policy=2 budget_us=600 slots=419328' in log and 'phases=64' in log,
          'Expected production material configuration')
    check((folder/'frame-184.png').is_file(), 'Missing final capture')
    with (folder/'materials.csv').open() as counters:
        check(any(int(row.split(',')[2]) > 0 for row in counters if row[0].isdigit()),
              'No active GPU material pages')
    rows = [dict(re.findall(r'(\w+)=(\S+)', line)) for line in log.splitlines()
            if '[Contact] frame=' in line]
    check(rows and int(rows[-1]['frame']) >= 160, 'Missing contact observations')
    last = rows[-1]
    check(int(last['failures']) == 0 and int(last['meshes']) > 0, 'Collision page failure')
    check(last['cameraReady'] == 'true', 'Capsule still waiting for local coverage')
    check(int(last['contactSteps']) > 0, 'Dynamic sphere did not contact terrain')
    pose, sweep = CASES[name]
    check(float(last['bodyY']) < pose[1]-.2, 'No falling rigid body')
    position = tuple(map(float, last['pos'].split(',')))
    if name == 'Mountain':
        if not cold:
            check('voxel ok=true' in log and int(last['replacements']) > 0, 'No collider replacement')
            check(any(int(row['frame']) < 70 and int(row['blocks']) > 0 for row in rows),
                  'Capsule did not hit original slope')
        check(math.dist(position, tuple(a+b for a, b in zip(pose, sweep))) < .02,
              'Capsule did not reach edited opening')
    else:
        check(int(last['blocks']) > 0 and 1 < position[1]-pose[1] < 9,
              'Capsule missed the cave roof')
    return last


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--runtime', type=Path, default=Path('out/dev/src/editor'))
    parser.add_argument('--scene', choices=CASES)
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    root = args.out.resolve()
    runtime = args.runtime.resolve()
    if not args.verify_only:
        check((runtime/'assets.tsv').is_file(), 'Resolve the development asset map first')
        check(not root.exists(), 'Choose a new private report directory')
    results = {}
    failures = []
    for name in ([args.scene] if args.scene else CASES):
        for cold in (False, True):
            label = name + ('/reopened' if cold else '/stock')
            folder = root/label
            try:
                if cold:
                    doc = json.loads((folder.parent/'saved.scene').read_text(encoding='utf-8-sig'))
                    files = doc['voxelSnapshot']['files']
                    check('terrain.vta' in files and ('fields.vvf' in files or not doc.get('volumetricFields')),
                          'Incomplete snapshot')
                    if name == 'Mountain':
                        check('0123456789abcdef.voxel' in files, 'Lost frozen source')
                if not args.verify_only:
                    execute(runtime, folder, name, cold)
                results[label] = verify(folder, name, cold)
                print(label, 'passed', results[label], flush=True)
            except (OSError, RuntimeError, KeyError, ValueError) as error:
                failures.append(f'{label} {error}')
                print(failures[-1], flush=True)
    (root/'physics.json').write_text(json.dumps(dict(results=results, failures=failures), indent=2))
    check(not failures, '\n'.join(failures))


if __name__ == '__main__':
    main()

