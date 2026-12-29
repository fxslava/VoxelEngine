"""Stage the Wave 11.2 evaluation pair. Run smoke only inside the slot publisher."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import zipfile

from distribution import check, command, git, read, repo, sha, write
from w9_map import mapped

RUNTIME = repo / 'out/dev/src/editor'
MIGRATED = repo / 'out/w11'
POSES = {'Mountain': '-105.47 34 8 .55 12', 'MountainCaves': '468 32 -349 .80 30'}
PREFIX = 'ISOLITH-11.2-DX12-'
FRAMES = 48


def release_files():
    cache = (repo / 'out/dev/CMakeCache.txt').read_text(encoding='utf8').splitlines()
    for setting in ('CMAKE_BUILD_TYPE:STRING=Release', 'VOXEL_ENABLE_CUDA:STRING=OFF',
                    f'CMAKE_HOME_DIRECTORY:INTERNAL={repo.as_posix()}'):
        check(setting in cache, f'Expected {setting}')
    compiler = next(line for line in cache if line.startswith('CMAKE_CXX_COMPILER:FILEPATH='))
    match = re.match(r'^CMAKE_CXX_COMPILER:FILEPATH=(.+/VC)/Tools/MSVC/[^/]+/bin/', compiler)
    check(match, 'Expected a native MSVC build')
    vc = Path(match[1])
    version = (vc / 'Auxiliary/Build/Microsoft.VCRedistVersion.default.txt').read_text().strip()
    crt = [p for p in (vc / 'Redist/MSVC' / version / 'x64').glob('Microsoft.VC*.CRT')
           if re.fullmatch(r'Microsoft\.VC\d+\.CRT', p.name)]
    check(len(crt) == 1, 'Expected one x64 Visual C++ runtime')
    sources = {p.name: p for p in crt[0].glob('*.dll')}
    check({'msvcp140.dll', 'vcruntime140.dll'} <= sources.keys(), 'Incomplete runtime')
    for key in ('EditorApp.exe', 'EditorDx12.exe', 'D3D12/D3D12Core.dll', 'D3D12/d3d12SDKLayers.dll',
                'dxcompiler.dll', 'dxil.dll', 'WinPixEventRuntime.dll', 'Mountain.grass.f32'):
        sources[key] = RUNTIME / key
    check(sources['Mountain.grass.f32'].stat().st_size == 4097 * 4097 * 4, 'Invalid height seed')
    for file in (repo / 'src/shaders').glob('*.hlsl*'):
        if file.suffix in ('.hlsl', '.hlsli'):
            key = 'shaders/' + file.name
            sources[key] = RUNTIME / key
            check(sha(file) == sha(sources[key]), f'Stale runtime shader {key}')
    sources['JoltPhysics-LICENSE.txt'] = repo / 'tools/JoltPhysics-LICENSE.txt'
    sources['docs/w111-section-streaming.md'] = repo / 'docs/w111-section-streaming.md'
    for doc in (repo / 'docs').glob('w112*.md'):
        sources['docs/' + doc.name] = doc
    return sources


def scene_files(scene, inputs, bindings):
    key = f'assets/scenes/{scene}.scene'
    entry = read(MIGRATED / 'migration/migration.json')['scenes'][key]
    # Match the Wave 9 editor package. The original source PNGs and heightmap
    # feed the offline converter. The editor uses the converted layers and seed.
    sidecars = [s for s in entry['sidecars'] if s.startswith('assets/scenes/')]
    keys = [key, *sidecars, 'assets/scenes/' + entry['dataset'],
            'assets/scenes/' + entry['colormap'], 'assets/branding/ISOLITH.ico',
            'assets/branding/ISOLITH.png', 'assets/materials/NewMaterial.mat']
    keys += [name for name in inputs if name.startswith(('assets/Default_', 'assets/DamagedHelmet.'))]
    sources = {}
    for name in keys:
        source = inputs[name]
        check(name.startswith('assets/') and '..' not in Path(name).parts, name)
        check(source.is_file() and source == bindings[name] and not (RUNTIME / name).exists(),
              f'Wrong binding or unexpected local override for {name}')
        sources[name] = source
    return sources


def launcher(scene):
    lines = ['@echo off', 'setlocal', 'cd /d "%~dp0" || exit /b 1',
             'for /f "tokens=1 delims==" %%v in (\'set ISOLITH_ 2^>nul\') do set "%%v="',
             'if not exist private mkdir private', 'if not exist private exit /b 1']
    lines += [f'set "{key}=%CD%\\private"' for key in ('TMP', 'TEMP', 'APPDATA', 'LOCALAPPDATA')]
    values = dict(PRESET=9, QUALITY=2, CAMERA_LIGHT=1, EV=0, VSYNC=0)
    if scene == 'Mountain':
        values['MOUNTAIN_FIELDS'] = 'section'
    lines += [f'set "ISOLITH_{key}={value}"' for key, value in values.items()]
    lines += ['if defined W112_SMOKE set "ISOLITH_SECTION_TRACE=%CD%\\checks\\section.csv"',
              'if defined W112_SMOKE set "ISOLITH_FIELD_TRACE=%CD%\\checks\\fields.csv"',
              f'EditorApp.exe --scene assets/scenes/{scene}.scene --initial-camera {POSES[scene]} %* --backend dx12',
              'exit /b %errorlevel%', '']
    return '\r\n'.join(lines).encode('ascii')


def package(stage):
    revision = git('rev-parse', 'HEAD')
    check(not git('status', '--porcelain'), 'Dirty integration')
    check(repo.parent in stage.parents and repo not in stage.parents, 'Use a fresh stage next to integration')
    current = read(RUNTIME / 'inputs.json')
    migration = read(MIGRATED / 'inputs.json')
    check(revision == current['commit'] == migration['commit'], 'Re-resolve and remap at HEAD')
    check(all(current['assets'][key] == value for key, value in migration['assets'].items()), 'Stale asset list')
    inputs = mapped(MIGRATED, MIGRATED / 'migration')
    bindings = {k: Path(v) for k, v in (line.split('\t', 1) for line in
                (RUNTIME / 'assets.tsv').read_text(encoding='utf8').splitlines())}
    common = release_files()
    stage.mkdir(exist_ok=False)
    for scene in POSES:
        name = PREFIX + scene
        cmd = f'Launch{scene}.cmd'
        sources = common | scene_files(scene, inputs, bindings)
        hashes = {}
        archive = stage / f'{name}.zip'
        with zipfile.ZipFile(archive, 'x', allowZip64=True) as z:
            for key, path in sorted(sources.items()):
                # Stream the immutable layers directly. Never materialize a staging scene tree.
                digest = hashlib.sha256()
                metadata = zipfile.ZipInfo.from_file(path, key)
                with path.open('rb') as src, z.open(metadata, 'w') as dst:
                    while chunk := src.read(4 << 20):
                        digest.update(chunk)
                        dst.write(chunk)
                hashes[key] = digest.hexdigest()
                oid = current['assets'].get(key, {}).get('oid', '')
                if len(oid) == 64:
                    check(hashes[key] == oid, f'LFS content changed for {key}')
            data = launcher(scene)
            z.writestr(cmd, data)
            hashes[cmd] = hashlib.sha256(data).hexdigest()
            build = dict(commit=revision, configuration='Release', cuda='OFF', backend='dx12',
                         scene=scene, launcher=cmd, sha256=hashes)
            z.writestr('config/build.json', json.dumps(build, indent=2))
        checksum = sha(archive)
        write(stage / 'Reports' / f'{scene}.json', dict(archive=archive.name, archiveSHA256=checksum, build=build))
        command(stage / cmd, [
            f'if not exist "{name}\\{cmd}" (',
            '  powershell.exe -NoProfile -NonInteractive -Command "$ErrorActionPreference=\'Stop\'; '
            f"$zip=(Resolve-Path '{name}.zip').Path; if((Get-FileHash -LiteralPath $zip).Hash -ne '{checksum}')"
            "{throw 'Archive checksum mismatch'}; Add-Type -AssemblyName System.IO.Compression.FileSystem; "
            f"[IO.Compression.ZipFile]::ExtractToDirectory($zip,(Join-Path $PWD '{name}'))\" || exit /b 1",
            ')', f'call "{name}\\{cmd}" %*'])
        print(archive, archive.stat().st_size, checksum, flush=True)
    (stage / 'README.md').write_text("""# ISOLITH 11.2 portable DX12 evaluation

Use Windows x64 with a Direct3D 12 adapter. Run one launcher at a time.
The outer launcher verifies and extracts its adjacent ZIP on first use.
Alternatively, extract either ZIP to a writable folder and run the matching launcher inside.

* **LaunchMountain.cmd** opens the manually painted formation study at the authored cut.
  Select Paint Brushes and Cross-section placement to edit along the cut.
* **LaunchMountainCaves.cmd** opens the cave approach. Enable Cross Section and try Z at
  -326 m, keeping the positive side. Use Isolation Box to inspect a bounded region.

Each edition includes its own editor, shaders, data and documentation. Save As creates
a standalone copy. Keep the saved scene, layers and sidecars together. The original
archives stay intact. Preferences and recovery data remain beside each extracted editor.
Open docs/w112-workspace.md inside either edition for controls.
Release build details and file checksums are in Reports.
""", encoding='utf8')


def inspect_smoke(root, scene):
    folder = root / 'checks'
    log = (root / 'logs/engine.log').read_text(encoding='utf-8-sig', errors='replace')
    check(not re.search(r'\[(critical|error)\]|device removed|ok=false|failed to open|could not open', log, re.I),
          f'Editor errors in {root}')
    markers = ['DX12 Compute | Intel(R) UHD Graphics 630', 'profile=integrated', f'{scene}.scene',
               'Mountain.w6f', '[Materials] Decoded atlas 65536 KiB',
               f'Frame limit reached ({FRAMES})', 'DX12 editor finished with status 0']
    if scene == 'MountainCaves':
        markers.append('generation 288 ')
    for marker in markers:
        check(marker in log, f'Missing {marker} in {root}')
    content = re.search(r'\[Editor\] Content root: (.+)', log)
    check(content and Path(content[1]).resolve() == root, f'Wrong content root in {root}')
    draws = re.search(rf'GPU {FRAMES} \| pages \d+ vertices \d+ drawn ([1-9]\d*) in [1-9]\d* draws overflow 0', log)
    check(draws, f'Missing final terrain draw in {root}')
    summary = dict(frames=FRAMES, drawnVertices=int(draws[1]), logSHA256=sha(root / 'logs/engine.log'))
    for suffix in ('png', 'png.ui.png'):
        image = folder / f'frame-{FRAMES}.{suffix}'
        with image.open('rb') as f:
            header = f.read(24)
            check(header[:8] == b'\x89PNG\r\n\x1a\n' and header[12:16] == b'IHDR', image)
            width, height = struct.unpack('>II', header[16:24])
            f.seek(-12, 2)
            check(f.read()[4:8] == b'IEND' and f.tell() > 8192 and width >= 320 and height >= 180, image)
        summary[image.name] = dict(width=width, height=height, sha256=sha(image))
    with (folder / 'section.csv').open() as f:
        rows = list(csv.DictReader(f))
    check(rows and int(rows[-1]['visible']) > 0 and not any(int(r['invalid_ids']) for r in rows),
          f'Missing coverage or invalid page IDs in {root}')
    summary.update(invalidPageIDs=0, visible=int(rows[-1]['visible']))
    if scene == 'Mountain':
        with (folder / 'fields.csv').open() as f:
            fields = list(csv.DictReader(f))
        check(int(rows[-1]['axis']) == 2 and abs(float(rows[-1]['plane']) - 19.53) < .001, 'Missing study cut')
        check(fields and int(fields[-1]['resident']) > 0 and int(fields[-1]['uploads']) > 0,
              'Missing field uploads')
        summary['fieldPages'] = int(fields[-1]['resident'])
    return summary


def smoke(root, zip_name):
    build = read(root / 'config/build.json')
    scene = build['scene']
    check(scene in POSES and zip_name == PREFIX + scene + '.zip', zip_name)
    check(build['commit'] == git('rev-parse', 'HEAD') and build['launcher'] == f'Launch{scene}.cmd', build['commit'])
    for key, digest in build['sha256'].items():
        check(sha(root / key) == digest, f'Extracted checksum mismatch for {key}')
    for exe in ('EditorApp.exe', 'EditorDx12.exe'):
        check(sha(RUNTIME / exe) == build['sha256'][exe], f'Editor changed after packaging {exe}')
    folder = root / 'checks'
    folder.mkdir()
    with (folder / 'console.log').open('wb') as console:
        result = subprocess.run([os.environ['COMSPEC'], '/d', '/c', build['launcher'], '--no-splash',
                                 '--exit-after-frame', str(FRAMES), '--capture-dir', 'checks'],
                                cwd=root, env=dict(os.environ, W112_SMOKE='1'), stdout=console,
                                stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
    check(result.returncode == 0, f'Editor failed in {root} with exit {result.returncode}')
    check('[Backend] DX12 Compute (forced)' in (folder / 'console.log').read_text(errors='replace'), 'Wrong backend')
    receipt = dict(commit=build['commit'], scene=scene, verifiedFiles=len(build['sha256']), **inspect_smoke(root, scene))
    write(folder / 'smoke.json', receipt)
    print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    actions.add_parser('build').add_argument('stage', type=Path)
    verify = actions.add_parser('smoke')
    verify.add_argument('extraction', type=Path)
    verify.add_argument('zip_name')
    args = parser.parse_args()
    if args.action == 'build':
        package(args.stage.resolve())
    else:
        smoke(args.extraction.resolve(), args.zip_name)
