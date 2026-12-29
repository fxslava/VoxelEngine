"""Audit adaptive policy traces and compare matched Mountain camera windows.

All frame numbers are one-based material frames. Convergence times are
cumulative GPU frame-end timestamps relative to the preceding window boundary.
"""
import argparse
import csv
import gzip
import json
import math
from pathlib import Path
import shutil

import numpy as np
from feedback import motion
from feedback_reduce import coverage, profile, tabular
from hierarchy import heatmap

OUT = Path(__file__).resolve().parent/'adaptive'
POLICIES = ('Legacy', 'ProximityFirst', 'CoverageFirst', 'MotionAdaptive')
TIMED = [('cold', 1, 160), ('near', 161, 184), ('flight', 185, 196),
         ('return_flight', 197, 208), ('approach', 209, 232), ('stop', 233, 372)]
VISUAL = [('turn', 67, 86), ('edit', 146, 219)]
MAIN = (13, 45, 63, 76, 87, 125, 224)
ADJACENT = (45, 63, 76, 125, 224)


def transition(folder, frame, bands):
    """Screen-space changes at fixed coordinates, without motion reprojection."""
    s0, _, q0, r0 = heatmap.decode(folder, frame-1, bands)
    s1, _, q1, r1 = heatmap.decode(folder, frame, bands)
    v0, v1 = s0 > 0, s1 > 0
    both = v0 & v1
    covered = both & (s0 != 4) & (s1 != 4)
    def rate(test):
        return float(test[both].mean()) if both.any() else None
    def delta(a, b):
        return float(np.abs(a-b)[covered].mean())/256 if covered.any() else None
    return dict(frame=frame, previous=frame-1, both_visible=int(both.sum()),
                entered=int((v1 & ~v0).sum()), exited=int((v0 & ~v1).sum()),
                state_change=rate(s0 != s1), coverage_change=rate((s0 == 4) != (s1 == 4)),
                mean_abs_resolved_delta=delta(r0, r1),
                mean_abs_deficit_delta=delta(np.maximum(r0-q0, 0), np.maximum(r1-q1, 0)))


def convergence(data, bands, lo, hi, count, percent):
    """A frame with no visible pixels cannot start or break a sustained interval."""
    previous = data[lo-2]['gpu_end_ms'] if lo > 1 else 0
    first = sustained = None
    for i in range(lo, hi+1):
        block = bands[(i-1)*6:(i-1)*6+count]
        n = sum(b['visible'] for b in block)
        if not n:
            continue
        if sum(b['exact'] for b in block)*100 >= percent*n:
            first = first or i
            sustained = sustained or i
        else:
            sustained = None
    def elapsed(f):
        return data[f-1]['gpu_end_ms']-previous if f else None
    return dict(first_frame=first, first_ms=elapsed(first), sustained_frame=sustained,
                sustained_ms=elapsed(sustained), frames_to_sustained=sustained-lo+1 if sustained else None)


def aggregate(config, data, bands, phases, windows, distance, thresholds):
    for phase, lo, hi in phases:
        window = data[lo-1:hi]
        block = bands[(lo-1)*6:hi*6]
        def avg(k):
            values = [r[k] for r in window]
            return None if None in values else sum(values)/len(values)
        def percentile(k, q):
            return float(np.percentile([r[k] for r in window], q))
        def by_target(section):
            result = motion.aggregate(section)
            result['at_target'] = result.pop('target_met')
            return result
        row = dict(**config, phase=phase, frames=len(window), feedback_ms=avg('feedback_ms'),
                   compact_ms=avg('compact_ms'), plan_ms=avg('plan_ms'),
                   plan_cpu_ms=avg('cpu_plan_us')/1000, publication_ms=avg('publication_ms'),
                   bake_ms=avg('bake_ms'), detail_ms=avg('detail_ms'), wait_ms=avg('wait_ms'),
                   generated=avg('generated'), evictions=avg('evicted'))
        cov = coverage(block)
        row.update({k: cov[k] for k in ('exact', 'fallback', 'uncovered', 'deficit')})
        row['near_exact'] = coverage([r for r in block if r['band'] < 2])['exact']
        for lane in ('gpu', 'cpu'):
            for q in (50, 95, 99):
                row[f'{lane}_p{q}'] = percentile(lane+'_ms', q)
        target = by_target(block)
        row['bias'] = avg('bias')
        row.update({k: target[k] for k in ('target_deficit', 'at_target', 'requested_lod',
                                           'target_lod', 'resolved_lod')})
        row.update(generation_us=avg('generation_us'), generation_p95=percentile('generation_us', 95),
                   generation_p99=percentile('generation_us', 99),
                   overruns=sum(r['generation_us'] > config['budget'] for r in window),
                   max_us=max(r['generation_us'] for r in window),
                   active_frames=sum(r['pages'] > 0 for r in window))
        for region, count in [('global', 6), ('near', 2)]:
            row[region+'_frame'] = row[region+'_ms'] = None
            if phase in ('cold', 'stop'):
                for pct in (95, 99, 100):
                    result = convergence(data, bands, lo, hi, count, pct)
                    thresholds.append(dict(**config, phase=phase, region=region, percent=pct, **result))
                    if pct == 100:
                        row[region+'_frame'] = result['sustained_frame']
                        row[region+'_ms'] = result['sustained_ms']
        windows.append(row)
        for band in range(6):
            section = block[band::6]
            distance.append(dict(**config, phase=phase, band=band, **coverage(section), **by_target(section)))


def load(folder, config, end, phases):
    def read(name, integers):
        with (folder/name).open() as stream:
            return sorted(({k: int(v) if integers(k) else float(v) for k, v in row.items()}
                           for row in csv.DictReader(stream)), key=lambda r: r['frame'])
    data = read('materials.csv', lambda k: k != 'gpu_us')
    policies = read('materials.csv.policy.csv', lambda k: k in ('frame', 'policy', 'budget_us', 'capacity', 'pages'))
    if len(data) != end or len(policies) != end or end < phases[-1][2]:
        raise ValueError(f'Wrong replay length in {folder}')
    timings = profile(folder, True, phases[-1][2])
    bands = motion.check(folder)
    for i, (row, p) in enumerate(zip(data, policies), 1):
        if (row['frame'] != i or p['frame'] != i or p['budget_us'] != config['budget']
                or p['policy'] != POLICIES.index(config['policy'])
                or not all(math.isfinite(v) for v in p.values()) or not 0 <= p['bias'] <= 4
                or min(p['bake_us'], p['detail_us']) < 0 or row['feedback_overflow']
                or not row['generated'] == row['published'] == p['pages'] <= p['capacity']):
            raise ValueError(f'Policy, publication or timing mismatch in {folder} frame {i}')
        # A zero relaxation must reproduce the unbiased Q8 measurements.
        if p['bias'] == 0:
            for b in bands[6*(i-1):6*i]:
                if (b['target_q8'] != b['requested_q8'] or b['covered_target_q8'] != b['covered_requested_q8']
                        or b['target_deficit_q8'] != b['deficit_q8']):
                    raise ValueError(f'Zero-bias disagreement in {folder} frame {i}')
        row['page_budget'] = row.pop('budget')
        row['policy_code'] = p.pop('policy')
        row.update(p)
        row['generation_us'] = p['bake_us']+p['detail_us']
        row.update(timings.get(i, dict.fromkeys(timings[1])))
    return data, bands


def analyze(base, root, case, tables, receipts):
    from adaptive_run import events, path, verify
    from validation import route
    name, policy, budget, visual = case
    folder = path(root, *case)
    receipt = verify(folder, visual, name, policy, budget)
    actions, end = events(visual)
    cmd = receipt['command']
    camera = route.require_validated(base, 'Mountain', route.pose, actions, end, runtime=Path(cmd[0]).parent)
    ix = cmd.index('--headless-size')+1
    w, h = map(int, cmd[ix:ix+2])
    config = dict(id=name, policy=policy, budget=budget)
    phases = VISUAL if visual else TIMED
    data, bands = load(folder, config, end, phases)
    aggregate(config, data, bands, phases, tables['windows'], tables['distance'], tables['thresholds'])
    tables['frames'].extend(dict(**config, visual=visual, **row) for row in data)
    tables['bands'].extend(dict(**config, visual=visual, **row) for row in bands)
    files = ['run.json', 'actions.json', 'engine.log', 'materials.csv', 'profile.csv.frames.csv',
             'materials.csv.bands.csv', 'materials.csv.motion.csv', 'materials.csv.policy.csv']
    if visual:
        for i in MAIN:
            prefix = f'{name}-{policy}-{budget}-{i}'
            files += [f'frame-{i}.png', f'materials.csv.frame-{i}.bin']
            shutil.copyfile(folder/f'frame-{i}.png', OUT/(prefix+'-view.png'))
            heatmap.render(folder, i, OUT/(prefix+'-heat.png'), bands)
        for i in ADJACENT:
            files.append(f'materials.csv.frame-{i-1}.bin')
            tables['transitions'].append(dict(**config, **transition(folder, i, bands)))
    receipts.append(dict(**config, visual=visual, width=w, height=h, camera_sha256=camera,
                         settings=receipt['env'], exe=receipt['exe'],
                         hashes={s: route.sha(folder/s) for s in files}))
    print(folder, 'checked', flush=True)


def main():
    from adaptive_run import cases
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base', type=Path)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    tables = {k: [] for k in ('windows', 'distance', 'thresholds', 'frames', 'bands', 'transitions')}
    receipts = []
    OUT.mkdir(exist_ok=True)
    for case in cases():
        repeat = args.root.with_name(args.root.name+'-repeat')
        location = repeat if case == ('P14b','MotionAdaptive',2000,True) and repeat.exists() else args.root
        analyze(args.base, location, case, tables, receipts)
    if len({r['exe'] for r in receipts}) != 1:
        raise ValueError('Missing captures or mismatched executables')
    for visual in (False, True):
        group = [r for r in receipts if r['visual'] == visual]
        paths = {(r['id'], r['policy'], r['budget']) for r in group}
        comparisons = {(r['width'], r['height'], r['camera_sha256'], r['hashes']['actions.json']) for r in group}
        if group and (len(paths) != len(group) or len(comparisons) != 1):
            raise ValueError('Unmatched camera, resolution or actions')
    for name, rows in tables.items():
        if rows:
            tabular(OUT/(name+'.csv'+('.gz' if name in ('frames', 'bands') else '')), rows)
    (OUT/'receipts.json.gz').write_bytes(gzip.compress(json.dumps(receipts).encode(), mtime=0))


if __name__ == '__main__':
    main()
