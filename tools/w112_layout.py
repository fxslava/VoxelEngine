"""Check real editor ini persistence under the adapter lock using a private runtime."""
import argparse
import json
import re
import shutil
from pathlib import Path

from w111_run import MOUNTAIN, run


def window(ini, name):
    return ini.split(f'[Window][{name}]\n')[1].split('\n\n')[0]


def dock(ini, name):
    match = re.search(r'DockId=(0x\w+)', window(ini, name))
    if not match:
        raise RuntimeError(f'{name} has no saved dock')
    return match[1]


def preferences(ini):
    payload = ini.split('[Isolith][Workspace]\n')[1].split('\n\n')[0]
    return {k: json.loads(v) if k != 'Panels' else v for k, v in
            (line.split('=', 1) for line in payload.splitlines())}


def verify(condition, message):
    if not condition:
        raise RuntimeError(message)


def check(root):
    source = Path('out/dev/src/editor').resolve()
    runtime = root / 'runtime'
    runtime.mkdir(parents=True)
    for name in ['EditorApp.exe', 'EditorDx12.exe', 'Mountain.grass.f32', 'dxcompiler.dll',
                 'dxil.dll', 'WinPixEventRuntime.dll', 'assets.tsv']:
        shutil.copyfile(source / name, runtime / name)
    for name in ('D3D12', 'shaders'):
        shutil.copytree(source / name, runtime / name)
    config = runtime / 'editorLayoutDx12.ini'

    def launch(case, ini=None):
        out = root / case
        if ini is not None:
            config.write_text(ini)
        verify(run(runtime, out, 'assets/scenes/Mountain.scene', 45, MOUNTAIN, shots=True), case)
        shutil.copyfile(config, out / config.name)
        return config.read_text()

    first = launch('default')
    group = dock(first, 'Paint Brushes')
    verify(dock(first, 'Sculpt Brushes') == group, 'Default group')
    prefs = preferences(first)
    prefs['Panels'] = '1011000' + prefs['Panels'][7:]  # hide fields, labels and Details
    sculpt, paint = prefs['Sculpt'], prefs['Paint']
    sculpt.update(volumeTool=2, voxel=True)
    sculpt['tools'][-7].update(preset=2, radius=8.75, spacing=.375)
    paint.update(preset=0, depth=7.5)
    paint['bank'][0][:3] = [2, 1, 2.75]
    paint['bank'][1][2] = .625
    custom = first
    for key, value in prefs.items():
        line = value if key == 'Panels' else json.dumps(value, separators=(',', ':'))
        custom = re.sub('(?m)^' + key + '=.*$', key + '=' + line, custom)
    floating = custom.replace(window(custom, 'Paint Brushes'), 'Pos=400,140\nSize=360,430\nCollapsed=0')
    saved = launch('floating', floating)
    verify('Pos=400,140' in window(saved, 'Paint Brushes') and 'DockId' not in window(saved, 'Paint Brushes'),
           'Floating position')
    verify(preferences(saved) == prefs, 'Modified workspace preferences')
    restored = launch('docked', custom)
    verify(dock(restored, 'Paint Brushes') == group and preferences(restored) == prefs, 'Docked settings')
    legacy = first.split('[Isolith][Workspace]')[0].replace('[Window][Sculpt Brushes]', '[Window][Sculpt]')
    for name in ['Paint Brushes', 'Sculpt Layers', 'Voxel Fields', 'Inspection']:
        if f'[Window][{name}]' in legacy:
            legacy = legacy.replace(f'[Window][{name}]\n' + window(legacy, name) + '\n\n', '')
    upgraded = launch('legacy', legacy)
    verify(dock(upgraded, 'Paint Brushes') == dock(upgraded, 'Sculpt Brushes') == group and
           dock(upgraded, 'Voxel Fields') == dock(first, 'World Outliner') and
           dock(upgraded, 'Viewport') == dock(first, 'Viewport'), 'Legacy layout')
    print('PASS default, floating, redocked, legacy, visibility, labels and both preset banks')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    check(parser.parse_args().out.resolve())
