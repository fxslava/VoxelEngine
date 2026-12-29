"""Resolve only the Mountain demo pair, keeping all other verified assets intact."""
import json
from pathlib import Path
import subprocess
import sys
import w9_map


def prepare():
    runtime = Path('out/dev/src/editor').resolve()
    inputs = json.loads((runtime / 'inputs.json').read_text())
    if inputs['commit'] != subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip():
        raise ValueError('Run isolith_dev.py at the current commit first')
    selected = {'assets/scenes/Mountain.scene', 'assets/scenes/MountainCaves.scene'}
    subset = {k: v for k, v in inputs['assets'].items() if not k.endswith('.scene') or k in selected}
    root = Path('out/w11').resolve()
    root.mkdir(exist_ok=True)
    source = dict(commit=inputs['commit'], assets=subset)
    (root / 'inputs.json').write_text(json.dumps(source, indent=2))
    migration = root / 'migration'
    if not (migration / 'migration.json').is_file():
        import voxel_masks
        voxel_masks.convert(source, migration, reference=True)
    files = {k: Path(v['source']) for k, v in inputs['assets'].items()}
    files.update(w9_map.mapped(root, migration))
    for key, path in files.items():
        if not path.is_file() or (runtime / key).exists():
            raise ValueError(key)
    seed = runtime / 'Mountain.grass.f32'
    if not seed.exists():
        subprocess.run([sys.executable, '-B', 'tools/w10_surface.py'], check=True)
    if seed.stat().st_size != 4097 * 4097 * 4:
        raise ValueError('Invalid height seed')
    tmp = root / 'map.tsv'
    tmp.write_text(''.join(f'{k}\t{v}\n' for k, v in files.items()), encoding='utf8')
    tmp.replace(runtime / 'assets.tsv')
    print('Bound verified Mountain data and height seed', migration)


if __name__ == '__main__':
    prepare()
