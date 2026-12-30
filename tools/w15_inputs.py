"""After isolith_dev.py, verify the accepted Mountain migration and seed."""
from pathlib import Path
import hashlib, json, sys

primary = Path('C:/VoxelEngine/out')
release = json.loads((primary/'reports/release.json').read_text())
hashes = json.loads((primary/'reports/runtime-hashes.json').read_text())
assert release['commit'] == 'd607406fbf477b97f6e9bcd9b010bec4fd5cb425'
src = primary/'dev/src/editor'
migration = primary/'w11/migration'
report = json.loads((migration/'migration.json').read_text())
assert report['commit'] == release['commit']
def digest(file):
    with file.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()
for tree in sys.argv[1:] or ['.']:
    runtime = Path(tree)/'out/dev/src/editor'
    inputs = json.loads((runtime/'inputs.json').read_text())['assets']
    # This migration consumed a subset of the current scenes. Preserve every
    # other resolver entry and check all inputs and outputs used for Mountain.
    assert all(inputs[k]['oid']==v for k,v in report['inputOids'].items())
    assert digest(src/'assets.tsv') == release['map'].lower()
    files = dict(line.split('\t') for line in (src/'assets.tsv').read_text().splitlines())
    for name,item in inputs.items():
        if name in report['scenes']:
            assert Path(files[name]) == migration/name
            assert digest(migration/name) == report['scenes'][name]['outputSha256']
        else:
            assert Path(files[name]) == Path(item['source'])
    for k,item in report['scenes'].items():
        assert digest(Path(files[k])) == item['outputSha256']
        for field in [item['dataset'],item.get('colormap')]:
            if field:
                path = Path(files[Path(k).with_name(field).as_posix()])
                assert digest(path) == report['datasets'][path.stem if field.startswith('Mountain') else k]['sha256']
    seed = 'Mountain.grass.f32'
    assert digest(src/seed) == hashes[seed]
    (runtime/seed).write_bytes((src/seed).read_bytes())
    (runtime/'assets.tsv').write_bytes((src/'assets.tsv').read_bytes())
    print('Verified Mountain, MountainCaves, mask, colormap and seed', runtime)
