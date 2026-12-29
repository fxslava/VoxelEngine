"""Reduce the matched Mountain feedback runs. All material frames are one-based."""
import argparse
import csv
from collections import defaultdict
import gzip
import json
from pathlib import Path
import shutil

import numpy as np
from hierarchy import heatmap
from w12_residency import frame_ms

OUT = Path(__file__).resolve().parent/'feedback'
SCOPES = dict(feedback_ms='Material feedback', compact_ms='Material compaction',
              plan_ms='Material GPU planning', publication_ms='Material index publication',
              bake_ms='Material decode', detail_ms='Geology gradients and AO',
              coverage_ms='Material pixel coverage')
TIMED = [('cold', 1, 224), ('flight', 249, 260), ('extended', 261, 308)]
VISUAL = [('stop', 53, 65), ('turn', 67, 86), ('teleport', 87, 88), ('edit', 146, 219)]


def tabular(filename, rows):
    opener = gzip.open if filename.suffix == '.gz' else open
    with opener(filename, 'wt', newline='') as stream:
        writer = csv.DictWriter(stream, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def profile(folder, gpu_path, last):
    """Sum repeated scopes within a frame. Unissued optional work costs zero."""
    top = []
    cpu, wait, scopes = {}, {}, defaultdict(lambda: defaultdict(float))
    with (folder/'profile.csv.frames.csv').open() as stream:
        for e in csv.DictReader(stream):
            i, name, lane = int(e['frame'])+1, e['scope'], e['lane']
            duration = float(e['duration_ms'])
            if lane == 'CPU' and name == 'Frame':
                cpu[i] = duration
            elif lane == 'Render' and name == 'Graphics ring wait':
                wait[i] = duration
            elif lane == 'GPU Graphics (D3D12)':
                if e['depth'] == '0':
                    top.append(e)
                if name in SCOPES.values():
                    scopes[i][name] += duration
    spans = frame_ms(top)
    required = set(range(1, last+1))
    if not required <= spans.keys() or not required <= cpu.keys():
        raise ValueError(f'Incomplete frame timings in {folder}')
    if wait and not required <= wait.keys():
        raise ValueError(f'Incomplete graphics wait timings in {folder}')
    result, start = {}, 0.
    ends = {}
    for e in top:
        i = int(e['frame'])+1
        ends[i] = max(ends.get(i, 0), float(e['end_ms']))
    for i in sorted(cpu):
        timing = dict(cpu_ms=cpu[i], wait_ms=wait.get(i), gpu_ms=spans.get(i),
                      gpu_end_ms=start+ends[i] if i in spans else None)
        for key, name in SCOPES.items():
            applicable = gpu_path or key not in ('compact_ms', 'plan_ms')
            if i <= last and applicable and key in ('feedback_ms', 'compact_ms', 'plan_ms', 'coverage_ms'):
                if name not in scopes[i]:
                    raise ValueError(f'{folder} frame {i} missing {name}')
            timing[key] = scopes[i].get(name, 0.) if applicable and i in spans else None
        result[i] = timing
        start += cpu[i]
    return result


def ratio(a, b):
    return a/b if b else None


def coverage(bands):
    def total(k):
        return sum(b[k] for b in bands)
    n = total('visible')
    fine, coarse, holes = total('fine_only'), total('coarse'), total('uncovered')
    return dict(visible=n, exact=ratio(total('exact'), n), fallback=ratio(fine+coarse, n),
                uncovered=ratio(holes, n), deficit=ratio(total('deficit_q8'), 256*(n-holes)),
                within_two=ratio(total('coarse_le2'), coarse), fine_only=ratio(fine, n))


def sustained(bands, count):
    """First nonempty exact observation after the last miss of the cold window."""
    result = None
    for i in range(0, len(bands), 6):
        group = bands[i:i+count]
        if any(b['visible'] != b['exact'] for b in group):
            result = None
        elif result is None and any(b['visible'] for b in group):
            result = group[0]['frame']
    return result


def aggregate(config, data, bands, samples, phases, windows, distance):
    for phase, lo, hi in phases:
        window = data[lo-1:hi]
        block = bands[(lo-1)*6:hi*6]
        def avg(k):
            values = [r[k] for r in window]
            return None if None in values else sum(values)/len(values)
        row = dict(**config, phase=phase, frames=len(window), samples=samples,
                   feedback_ms=avg('feedback_ms'), compact_ms=avg('compact_ms'),
                   plan_ms=avg('plan_ms'), plan_cpu_ms=avg('cpu_plan_us')/1000,
                   publication_ms=avg('publication_ms'), bake_ms=avg('bake_ms'),
                   detail_ms=avg('detail_ms'), readback_bytes=avg('readback_bytes'),
                   raw_bytes=avg('raw_bytes'), requests=avg('request_keys'), hits=avg('exact_hits'),
                   generated=avg('generated'), retained=avg('retained_pending'), evictions=avg('evicted'))
        cov = coverage(block)
        row.update({k: cov[k] for k in ('exact', 'fallback', 'uncovered', 'deficit')})
        row['near_exact'] = coverage([r for r in block if r['band'] < 2])['exact']
        for target, count in [('global', 6), ('near', 2)]:
            f = sustained(block, count) if phase == 'cold' else None
            row[target+'_frame'] = f
            row[target+'_ms'] = data[f-1]['gpu_end_ms'] if f else None
        for lane in ('gpu', 'cpu'):
            values = [r[lane+'_ms'] for r in window]
            for q in (50, 95, 99):
                row[f'{lane}_p{q}'] = float(np.percentile(values, q))
        windows.append(dict(**row, wait_ms=avg('wait_ms')))
        for band in range(6):
            distance.append(dict(**config, phase=phase, band=band, **coverage(block[band::6])))


def analyze(base, root, case, windows, distance, raw, per_band, receipts):
    from feedback_run import path, events, verify, FRAMES
    from validation import route
    name, mode, reduction, visual = case
    folder = path(root, *case)
    receipt = verify(folder, visual, name, mode, reduction)
    actions, end = events(visual)
    cmd = receipt['command']
    camera = route.require_validated(base, 'Mountain', route.pose, actions, end,
                                     runtime=Path(cmd[0]).parent)
    ix = cmd.index('--headless-size')+1
    w, h = map(int, cmd[ix:ix+2])
    samples = ((w+reduction-1)//reduction)*((h+reduction-1)//reduction)
    config = dict(scene='Mountain', id=name, path=mode, reduction=reduction)
    evidence = dict(**config, visual=visual, width=w, height=h, camera_sha256=camera,
                    settings=receipt['env'], exe=receipt['exe'])
    files = ['run.json', 'actions.json', 'engine.log', 'materials.csv',
             'profile.csv.frames.csv', 'materials.csv.bands.csv']
    with (folder/'materials.csv').open() as stream:
        data = sorted(({k: float(v) if k == 'gpu_us' else int(v) for k, v in row.items()}
                       for row in csv.DictReader(stream)), key=lambda r: r['frame'])
    bands = heatmap.check(folder)
    phases = VISUAL if visual else TIMED
    if len(data) != end or end < phases[-1][2]:
        raise ValueError(f'Wrong replay length in {folder}')
    timings = profile(folder, mode == 'gpu', phases[-1][2])
    for i, row in enumerate(data, 1):
        if row['feedback_overflow'] or not (row['published'] == row['generated'] <= row['budget'] == 4096):
            raise ValueError(f'Overflow or budget mismatch in {folder} frame {i}')
        row.update(samples=samples, raw_bytes=4194304 if mode == 'original' else 0)
        row.update(timings.get(i, dict.fromkeys(timings[1])))
        raw.append(dict(**config, visual=visual, **row))
    per_band.extend(dict(**config, visual=visual, **b) for b in bands)
    if visual:
        for i in FRAMES:
            prefix = f'{name}-{mode}{reduction}-{i}'
            files += [f'frame-{i}.png', f'materials.csv.frame-{i}.bin']
            shutil.copyfile(folder/f'frame-{i}.png', OUT/(prefix+'-view.png'))
            heatmap.render(folder, i, OUT/(prefix+'-heat.png'), bands)
    receipts.append(dict(**evidence, hashes={s: route.sha(folder/s) for s in files}))
    aggregate(config, data, bands, samples, phases, windows, distance)
    print(folder, 'checked', flush=True)


def main():
    from feedback_run import cases
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base', type=Path)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    windows, distance, raw, bands, receipts = [], [], [], [], []
    OUT.mkdir(exist_ok=True)
    for case in cases():
        analyze(args.base, args.root, case, windows, distance, raw, bands, receipts)
    if len({r['exe'] for r in receipts}) != 1 or len(windows) != 70 or len(distance) != 420:
        raise ValueError('Incomplete paired captures or mismatched executables')
    for visual in (False, True):
        group = [r for r in receipts if r['visual'] == visual]
        paths = {(r['id'], r['path'], r['reduction']) for r in group}
        comparisons = {(r['width'], r['height'], r['camera_sha256'], r['hashes']['actions.json']) for r in group}
        if len(paths) != 10 or len(comparisons) != 1:
            raise ValueError('Unmatched camera, resolution or actions')
    for name, rows in [('windows.csv', windows), ('distance.csv', distance),
                       ('frames.csv.gz', raw), ('bands.csv.gz', bands)]:
        tabular(OUT/name, rows)
    (OUT/'receipts.json.gz').write_bytes(gzip.compress(json.dumps(receipts).encode(), mtime=0))


if __name__ == '__main__':
    main()
