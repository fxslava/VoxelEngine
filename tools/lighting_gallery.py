"""Produce a relocatable offline gallery from packaged editor captures."""
from pathlib import Path
import json
import shutil
import sys
from lighting_metrics import summarize


root, dest = map(Path, sys.argv[1:3])
dest.mkdir(parents=True, exist_ok=True)
metrics, items = {}, {}
for path in sorted(root.glob('*/*/run.json')):
    folder = path.parent
    key = folder.relative_to(root).as_posix()
    target = dest/key
    target.mkdir(parents=True, exist_ok=True)
    data = json.loads(path.read_text())
    metrics[key] = summarize(folder)
    items[key] = data['frames']
    for frame in items[key].values():
        file = f'frame-{frame}.png'
        shutil.copyfile(folder/file,target/file)
    for file in ['backend.txt','engine.log','edit.json','run.json','profile.csv']:
        if (folder/file).exists():
            shutil.copyfile(folder/file,target/file)

if not metrics:
    raise SystemExit('No recorded cases')
(dest/'metrics.json').write_text(json.dumps(metrics,indent=2,allow_nan=False))
page = Path(__file__).with_suffix('.html').read_text(encoding='utf-8')
page = page.replace('/*RECORDS*/',json.dumps([items,metrics],allow_nan=False))
(dest/'index.html').write_text(page,encoding='utf-8')

