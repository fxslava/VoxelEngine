"""Read-only check of three independent GPU ownership audit captures.

Run python -B feedback/audit_runs.py <reports/rtx5070> to verify the CSV.
Pass --write to regenerate the summary from the same raw traces.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

CASES = (
    ('certifiedGPU/timed/P7a-gpu8', 8, 313, 'Legacy'),
    ('certifiedGPU/gallery/P7a-gpu1', 1, 224, 'Legacy'),
    ('adaptivePilot/timed/P7a-MotionAdaptive-600', 8, 377, 'MotionAdaptive'),
)


def check(valid, message):
    if not valid:
        raise ValueError(message)


def summarize(base, case, side, count, strategy):
    folder = base / case
    receipt = json.loads((folder / 'run.json').read_text(encoding='utf-8-sig'))
    check(receipt['ok'] and receipt['exitCode'] == 0 and not receipt['errors'], case)
    expected = dict(GEO_AUDIT=1, GEO_GPU=1, GEO_REDUCTION=side, GEO_AGGREGATE=1,
                    MATERIAL_POOL_MIB=512, GEO_TEXELS=1, GEO_REFINEMENT=5, VSYNC=0)
    if strategy == 'MotionAdaptive':
        expected.update(GEO_BUDGET_US=600, GEO_STRATEGY=strategy)
    env = receipt['env']
    for name, value in expected.items():
        check(env.get('ISOLITH_' + name) == str(value), (case, name))
    check(env.get('ISOLITH_GEO_STRATEGY', 'Legacy') == strategy, case)
    log = (folder / 'engine.log').read_text(encoding='utf-8-sig', errors='replace')
    for s in ('RTX 5070', 'frameLimiter=none', 'syncInterval=0 presentFlags=0x200',
              f'[MaterialGPU] reduction={side} aggregate=true rawReadback=0 indirect=true'):
        check(s in log, (case, s))
    with (folder / 'materials.csv').open() as f:
        rows = sorted(csv.DictReader(f), key=lambda r: int(r['frame']))
    check(len(rows) == count, case)
    for frame, raw in enumerate(rows, 1):
        r = {k: int(v) for k, v in raw.items() if k != 'gpu_us'}
        check(r['frame'] == frame and r['feedback_overflow'] == 0, (case, frame, 'error flags'))
        check(r['generated'] == r['published'] == r['admitted'] <= r['budget'] <= 16384,
              (case, frame, 'grant'))
        check(r['hits'] + r['misses'] == r['requested'] and
              r['published'] + r['pending'] == r['misses'], (case, frame, 'demand'))
        check(r['detail_pages'] <= r['active'] == r['index_patches'] <= r['pool_slots'] == 419328,
              (case, frame, 'owners'))
        check(r['visible_pixels'] == r['exact_pixels'] + r['fallback_pixels'] + r['uncovered_pixels'],
              (case, frame, 'coverage'))
    shaders = folder.with_name(folder.name + '-runtime') / 'shaders'
    planner = (shaders / 'geoPlan.hlsl').read_bytes()
    publication = (shaders / 'geoPublish.hlsl').read_bytes()
    check((b'firstbithigh(age)' in planner) == (strategy == 'MotionAdaptive'), (case, 'age bands'))
    check(b'void CheckMap(' in publication, (case, 'audit shader'))
    def digest(name):
        return hashlib.sha256((folder / name).read_bytes()).hexdigest()
    def total(name):
        return sum(int(r[name]) for r in rows)
    return dict(capture=case, strategy=strategy, reduction=side, audit=1, frames=count,
                error_flags=total('feedback_overflow'), dropped_retained=total('capacity_deficit'),
                published=total('published'), evicted=total('evicted'),
                max_live=max(int(r['active']) for r in rows),
                sum_live_slot_checks=total('active'), exe_sha256=receipt['exe'],
                planner_sha256=hashlib.sha256(planner).hexdigest(),
                publication_sha256=hashlib.sha256(publication).hexdigest(),
                run_sha256=digest('run.json'), material_sha256=digest('materials.csv'),
                log_sha256=digest('engine.log'))


if __name__ == '__main__':
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('base', type=Path)
    args.add_argument('--write', action='store_true')
    opt = args.parse_args()
    rows = [summarize(opt.base, *case) for case in CASES]
    out = io.StringIO()
    writer = csv.DictWriter(out, list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    summary = Path(__file__).with_suffix('.csv')
    if opt.write:
        summary.write_text(out.getvalue(), encoding='utf-8')
    check(summary.read_text(encoding='utf-8') == out.getvalue(), 'summary mismatch')
    print(sum(r['frames'] for r in rows), 'audit frames checked')
