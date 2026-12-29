"""Reduce stationary owner and overlap diagnostics. No editor or GPU required."""
import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from pixels import Pixels, reduce_pixels, render

RUNS = [f'{scene}-{config}' for scene in ('Mountain', 'MountainCaves') for config in
        ('512-depth', '256-normal', '256-fixed', '512-fixed', '512-depth-P14b')]


def reduce(folder):
    receipt = json.loads((folder / 'run.json').read_text())
    assert receipt['ok'] and receipt['exitCode'] == 0
    env = receipt['env']
    scene, pool, mode, *names = folder.name.split('-')
    assert env['ISOLITH_GEO_OWNERS'] == '1'
    assert env['ISOLITH_MATERIAL_POOL_MIB'] == pool
    assert (env.get('ISOLITH_GEO_DEPTH') == '1') == (mode == 'depth')
    assert (env.get('ISOLITH_GEO_FREEZE_JITTER') == '1') == (mode == 'fixed')
    args = receipt['command']
    assert Path(args[0]).parent.name == (names or ['P7a'])[0]
    assert args[args.index('--scene')+1] == f'assets/scenes/{scene}.scene'
    assert args[args.index('--headless-camera')+1:] == ['0','69.94','-30','--headless-pitch','0.3','--headless-pivot','6']
    trace = Pixels(folder)
    assert trace.shape == (720, 1280, 2 if mode == 'depth' else 1)
    rows = reduce_pixels(folder)
    assert len(rows) == 224
    for row in rows:
        words = trace[row['frame']][:, :, 0]
        bins = np.bincount((words & 0x30b).ravel(), minlength=780)
        for mask, label in ((1,'native_vista'),(9,'ancestor_vista'),(2,'detail')):
            for state, quality in enumerate(('exact','fallback','uncovered'),1):
                row[f'{label}_{quality}'] = int(bins[mask+256*state])
            assert row[label] == sum(row[f'{label}_{s}'] for s in ('exact','fallback','uncovered'))
        row['min_gap_ulp'] = None
        if row['overlap']:
            gap = words >> 10
            row['min_gap_ulp'] = int(gap[gap > 0].min()) - 1
            assert row['vista_won'] + row['detail_won'] == row['overlap']
    out = io.StringIO()
    writer = csv.DictWriter(out, rows[0], lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    target = HERE / (folder.name + '.csv.gz')
    target.write_bytes(gzip.compress(out.getvalue().encode(), mtime=0))
    print(folder.name, 'frames', len(rows), 'visible', sum(r['visible'] for r in rows),
          'switches', sum(r['prev_switch'] for r in rows[-32:]),
          'phase switches', sum(r['phase_switch'] for r in rows[-32:]), flush=True)
    if mode == 'depth' and not names:
        for i in [8, 224]:
            render(folder, i, HERE / f'{scene}-{i}.png')


def summary():
    totals = []
    for name in RUNS:
        with gzip.open(HERE / (name+'.csv.gz'), 'rt') as f:
            rows = list(csv.DictReader(f))
        for label, window in [('all',rows), ('last32',rows[-32:])]:
            result = dict(run=name, window=label, frames=len(window))
            for key in window[0]:
                if key in ['frame','width','height'] or key.endswith('_sha256'):
                    continue
                values = [int(row[key]) for row in window if row[key] != '']
                result[key] = (min(values) if key == 'min_gap_ulp' else sum(values)) if values else None
            result['raster_states'] = len(set(row['raster_sha256'] for row in window))
            result['depth_states'] = len(set(row['depth_sha256'] for row in window) - {''}) or None
            totals.append(result)
    with (HERE/'summary.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f, totals[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(totals)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ownership', type=Path)
    parser.add_argument('--ready', action='store_true', help='Only process completed new runs')
    args = parser.parse_args()
    for name in RUNS:
        folder = args.ownership / name
        if args.ready and ((HERE / (name+'.csv.gz')).exists() or not (folder / 'run.json').is_file()):
            continue
        reduce(folder)
    if all((HERE / (name+'.csv.gz')).is_file() for name in RUNS):
        summary()
