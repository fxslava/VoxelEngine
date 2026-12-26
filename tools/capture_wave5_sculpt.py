"""Capture four unchanged ISOLITH swapchain images. Pass a Canyon.scene with its .layers sibling."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import subprocess


def capture(root, packages, scene, out, backend, mode):
    dx = backend == 'dx12'
    work = root if not packages else packages / ('DX12' if dx else 'Portable')
    app = (work / 'out' / ('w4-dx' if dx else 'w4-cu') / 'src/editor/EditorApp.exe'
           if not packages else work / 'EditorApp.exe')
    folder = out / f'{backend}-{mode}'
    recovery = folder / 'session'
    recovery.mkdir(parents=True)
    cmd = list(map(str, [
        app, '--backend', backend, '--scene', scene,
        '--headless-size', 960, 540, '--headless-camera', 0, 556, -48,
        '--headless-pitch', 0.55, '--headless-pivot', 54,
        '--show-sculpt-voxel' if mode == 'voxel' else '--show-sculpt',
        '--capture-dir', folder, '--exit-after-frame', 85,
    ]))
    (folder / 'args.json').write_text(json.dumps(cmd, indent=2))
    with (folder / 'launcher.log').open('wb') as log:
        subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT, cwd=work,
                       timeout=240, creationflags=subprocess.CREATE_NO_WINDOW,
                       env=dict(os.environ, LOCALAPPDATA=str(recovery)))
    selection = (folder / 'launcher.log').read_text(errors='replace')
    if ('DX12 Compute' if dx else 'CUDA') not in selection or 'retrying' in selection:
        raise RuntimeError(f'Unexpected backend selection in {folder}')
    image = folder / 'frame-85.png.ui.png'
    if not image.is_file() or image.stat().st_size == 0:
        raise RuntimeError(f'Missing editor capture {image}')
    print(image, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('scene', type=Path)
    parser.add_argument('out', type=Path, help='Fresh output directory')
    parser.add_argument('--packages', type=Path, help='Parent of Portable/ and DX12/')
    args = parser.parse_args()
    for backend in ('cuda', 'dx12'):
        for mode in ('height', 'voxel'):
            capture(Path(__file__).resolve().parents[1], args.packages and args.packages.resolve(),
                    args.scene.resolve(strict=True), args.out.resolve(), backend, mode)
